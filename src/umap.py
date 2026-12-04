"""UMAP tự cài đặt (McInnes, Healy & Melville, 2018), chỉ dùng numpy, scipy, scikit-learn và PyTorch.

Thư viện ``umap-learn`` không nằm trong danh sách được phép của đề, nên module này cài lại thuật toán gốc:

1. Đồ thị kNN mờ trong không gian gốc:
   - với mỗi điểm i, rho_i = khoảng cách tới láng giềng gần nhất (khác 0);
   - sigma_i tìm bằng tìm kiếm nhị phân sao cho  sum_j exp(-(d_ij - rho_i) / sigma_i) = log2(k);
   - trọng số có hướng  w_{j|i} = exp(-max(0, d_ij - rho_i) / sigma_i).
2. Đối xứng hóa bằng phép hợp mờ: w_ij = w_{j|i} + w_{i|j} - w_{j|i} * w_{i|j}.
3. Trong không gian thấp chiều, độ tương tự là  q_ij = 1 / (1 + a * ||y_i - y_j||^(2b)), với a, b fit theo
   ``min_dist`` và ``spread``.
4. Khởi tạo bằng phổ của Laplacian chuẩn hóa (hoặc PCA nếu đồ thị không liên thông), rồi tối thiểu hóa
   cross-entropy giữa w và q bằng SGD: cạnh (i, j) được lấy mẫu với tần suất tỉ lệ w_ij (lực hút), kèm
   ``negative_sample_rate`` điểm ngẫu nhiên cho mỗi lần lấy mẫu (lực đẩy).

Khác bản gốc (đây là một biến thể của bước tối ưu, không tương đương hoàn toàn):
- cập nhật theo lô: trong một epoch, gradient của mọi cạnh đến lượt được tính từ CÙNG một trạng thái tọa độ rồi
  cộng dồn (vector hóa bằng PyTorch); bản gốc cập nhật tọa độ ngay sau từng cạnh, nên cạnh sau thấy vị trí mới;
- số mẫu âm cố định ``negative_sample_rate`` cho mỗi lần lấy mẫu cạnh; bản gốc tính số mẫu âm theo lịch riêng
  của từng cạnh.
Đồ thị mờ, đường cong a, b và hàm mất mát giữ nguyên như bản gốc.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from scipy import optimize, sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

SMOOTH_K_TOLERANCE = 1e-5
MIN_K_DIST_SCALE = 1e-3


def find_ab_params(spread: float = 1.0, min_dist: float = 0.1) -> tuple[float, float]:
    """Fit a, b để 1 / (1 + a x^(2b)) xấp xỉ đường cong 1 (x < min_dist), exp(-(x - min_dist) / spread) (x >= min_dist)."""
    x = np.linspace(0, spread * 3, 300)
    y = np.where(x < min_dist, 1.0, np.exp(-(x - min_dist) / spread))
    (a, b), _ = optimize.curve_fit(lambda x, a, b: 1.0 / (1.0 + a * x ** (2 * b)), x, y)
    return float(a), float(b)


def knn_graph(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """k láng giềng gần nhất (không tính chính điểm đó), khoảng cách Euclid, sắp tăng dần."""
    dist, idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    n = len(X)
    is_self = idx == np.arange(n)[:, None]
    # Khi có điểm trùng, chính điểm đó có thể không đứng đầu; nếu không tìm thấy thì bỏ láng giềng cuối.
    no_self = ~is_self.any(axis=1)
    is_self[no_self, -1] = True
    keep = ~is_self
    return dist[keep].reshape(n, k), idx[keep].reshape(n, k)


def smooth_knn_dist(dist: np.ndarray, n_iter: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Tìm rho_i và sigma_i cho mọi điểm cùng lúc (tìm kiếm nhị phân vector hóa)."""
    n, k = dist.shape
    target = np.log2(k)
    positive = np.where(dist > 0, dist, np.inf)
    rho = positive.min(axis=1)
    rho[~np.isfinite(rho)] = 0.0                      # mọi láng giềng trùng hẳn với điểm i
    lo, hi, mid = np.zeros(n), np.full(n, np.inf), np.ones(n)
    for _ in range(n_iter):
        psum = np.exp(-np.maximum(dist - rho[:, None], 0) / mid[:, None]).sum(axis=1)
        too_big = psum > target                       # tổng quá lớn -> sigma quá lớn -> giảm
        hi = np.where(too_big, mid, hi)
        lo = np.where(too_big, lo, mid)
        mid = np.where(too_big, (lo + hi) / 2, np.where(np.isinf(hi), mid * 2, (lo + hi) / 2))
        if np.all(np.abs(psum - target) < SMOOTH_K_TOLERANCE):
            break
    # Chặn dưới sigma như bản gốc, để điểm nằm trong vùng rất dày không có sigma ~ 0.
    mean_all = dist.mean()
    floor = np.where(rho > 0, MIN_K_DIST_SCALE * dist.mean(axis=1), MIN_K_DIST_SCALE * mean_all)
    return np.maximum(mid, floor), rho


def fuzzy_simplicial_set(X: np.ndarray, k: int) -> sparse.csr_matrix:
    """Đồ thị mờ đối xứng W (n x n, thưa)."""
    dist, idx = knn_graph(X, k)
    sigma, rho = smooth_knn_dist(dist)
    w = np.exp(-np.maximum(dist - rho[:, None], 0) / sigma[:, None])
    n = len(X)
    P = sparse.csr_matrix((w.ravel(), (np.repeat(np.arange(n), k), idx.ravel())), shape=(n, n))
    P.eliminate_zeros()
    Pt = P.T.tocsr()
    return (P + Pt - P.multiply(Pt)).tocsr()


def spectral_init(W: sparse.csr_matrix, dim: int, seed: int) -> np.ndarray | None:
    """Vector riêng của Laplacian chuẩn hóa; None nếu đồ thị không liên thông (khi đó dùng PCA)."""
    n_comp, _ = connected_components(W, directed=False)
    if n_comp > 1:
        return None
    deg = np.asarray(W.sum(axis=1)).ravel()
    d_inv_sqrt = sparse.diags(1.0 / np.sqrt(deg))
    # Vector riêng nhỏ nhất của L = I - D^-1/2 W D^-1/2  <=>  lớn nhất của D^-1/2 W D^-1/2.
    M = d_inv_sqrt @ W @ d_inv_sqrt
    rng = np.random.default_rng(seed)
    vals, vecs = eigsh(M, k=dim + 1, which='LA', v0=rng.uniform(size=W.shape[0]), tol=1e-4, maxiter=W.shape[0] * 5)
    order = np.argsort(vals)[::-1]
    return vecs[:, order[1:dim + 1]]                   # bỏ vector riêng tầm thường (trị riêng 1)


class UMAP:
    """UMAP tự cài. API giống scikit-learn: ``UMAP(...).fit_transform(X)``."""

    def __init__(self, n_neighbors: int = 15, n_components: int = 2, min_dist: float = 0.1, spread: float = 1.0,
                 n_epochs: int | None = None, negative_sample_rate: int = 5, init: str = 'spectral',
                 random_state: int = 0):
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.min_dist = min_dist
        self.spread = spread
        self.n_epochs = n_epochs
        self.negative_sample_rate = negative_sample_rate
        self.init = init
        self.random_state = random_state

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        n = len(X)
        timings = {}
        t0 = time.perf_counter()
        W = fuzzy_simplicial_set(X, self.n_neighbors)
        timings['graph'] = time.perf_counter() - t0
        self.graph_ = W
        self.a_, self.b_ = find_ab_params(self.spread, self.min_dist)
        n_epochs = self.n_epochs or (500 if n <= 10_000 else 200)

        t0 = time.perf_counter()
        Y0 = spectral_init(W, self.n_components, self.random_state) if self.init == 'spectral' else None
        self.init_used_ = 'spectral' if Y0 is not None else 'pca'
        if Y0 is None:
            Y0 = PCA(n_components=self.n_components, random_state=self.random_state).fit_transform(X)
        # Đưa về khoảng [-10, 10] và thêm nhiễu nhỏ như bản gốc.
        Y0 = 10 * Y0 / np.abs(Y0).max()
        rng = np.random.default_rng(self.random_state)
        Y0 = Y0 + rng.normal(scale=1e-4, size=Y0.shape)
        timings['init'] = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.embedding_ = self._optimize(W, Y0, n_epochs)
        timings['optimize'] = time.perf_counter() - t0
        self.timings_ = timings
        return self.embedding_

    def _optimize(self, W: sparse.csr_matrix, Y0: np.ndarray, n_epochs: int) -> np.ndarray:
        coo = W.tocoo()
        keep = coo.data >= coo.data.max() / n_epochs     # cạnh quá yếu không bao giờ được lấy mẫu -> bỏ
        head = torch.as_tensor(coo.row[keep], dtype=torch.long)
        tail = torch.as_tensor(coo.col[keep], dtype=torch.long)
        w = torch.as_tensor(coo.data[keep], dtype=torch.float32)
        epochs_per_sample = w.max() / w                  # cạnh mạnh nhất: mỗi epoch một lần
        next_sample = epochs_per_sample.clone()
        a, b = self.a_, self.b_
        Y = torch.as_tensor(Y0, dtype=torch.float32).clone()
        n = Y.shape[0]
        gen = torch.Generator().manual_seed(self.random_state)
        for epoch in range(n_epochs):
            alpha = 1.0 - epoch / n_epochs                # tốc độ học giảm tuyến tính về 0
            active = next_sample <= epoch + 1
            h, t = head[active], tail[active]
            next_sample[active] += epochs_per_sample[active]
            if len(h) == 0:
                continue
            # Lực hút trên cạnh (i, j): gradient của -w log q_ij.
            diff = Y[h] - Y[t]
            d2 = (diff * diff).sum(dim=1, keepdim=True)
            coef = torch.where(d2 > 0, -2 * a * b * d2.clamp_min(1e-12) ** (b - 1) / (a * d2.clamp_min(1e-12) ** b + 1),
                               torch.zeros_like(d2))
            grad = (coef * diff).clamp(-4, 4) * alpha
            Y.index_add_(0, h, grad)
            Y.index_add_(0, t, -grad)
            # Lực đẩy: với mỗi cạnh, lấy negative_sample_rate điểm ngẫu nhiên làm "không phải láng giềng".
            hn = h.repeat_interleave(self.negative_sample_rate)
            neg = torch.randint(0, n, (len(hn),), generator=gen)
            diff = Y[hn] - Y[neg]
            d2 = (diff * diff).sum(dim=1, keepdim=True)
            coef = 2 * b / ((0.001 + d2) * (a * d2.clamp_min(1e-12) ** b + 1))
            grad = torch.where(d2 > 0, (coef * diff).clamp(-4, 4), torch.full_like(diff, 4.0)) * alpha
            grad[hn == neg] = 0                           # không tự đẩy chính mình
            Y.index_add_(0, hn, grad)
        return Y.numpy().astype(np.float64)


def knn_preservation(X_high: np.ndarray, Y_low: np.ndarray, k: int = 15) -> float:
    """Tỷ lệ trung bình k láng giềng gần nhất trong không gian gốc vẫn là k láng giềng gần nhất trong 2D."""
    _, i_high = knn_graph(np.asarray(X_high, dtype=np.float64), k)
    _, i_low = knn_graph(np.asarray(Y_low, dtype=np.float64), k)
    return knn_overlap(i_high, i_low)


def knn_overlap(i_high: np.ndarray, i_low: np.ndarray) -> float:
    """Tỷ lệ phần tử chung giữa hai danh sách láng giềng (mỗi dòng k chỉ số khác nhau), trung bình qua các điểm."""
    both = np.sort(np.concatenate([i_high, i_low], axis=1), axis=1)
    hits = (both[:, 1:] == both[:, :-1]).sum(axis=1)
    return float(hits.mean() / i_high.shape[1])
