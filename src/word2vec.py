"""Word2Vec skip-gram với negative sampling, tự cài bằng numpy + PyTorch (không dùng gensim).

Thuật toán theo Mikolov et al. (2013):
- Mỗi từ có hai vector: vector "trung tâm" v_w (dùng làm embedding) và vector "ngữ cảnh" u_w.
- Với mỗi cặp (từ trung tâm c, từ ngữ cảnh o) lấy trong cửa sổ quanh c, cùng K từ ngẫu nhiên n_1..n_K
  (mẫu âm, lấy theo tần suất^0.75), cực đại hóa
      log sigma(v_c . u_o) + sum_k log sigma(-v_c . u_{n_k}).
- Cửa sổ động: với mỗi từ trung tâm, kích thước cửa sổ thật b được lấy đều trong {1..window},
  nên từ càng gần càng được dùng nhiều (như bản gốc).
- Subsampling: từ có tần suất tương đối f bị giữ lại với xác suất min(1, (sqrt(f/t) + 1) * t / f).
"""
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class SkipGramNS(nn.Module):
    def __init__(self, vocab_size, dim):
        super().__init__()
        self.center = nn.Embedding(vocab_size, dim, sparse=True)
        self.context = nn.Embedding(vocab_size, dim, sparse=True)
        nn.init.uniform_(self.center.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.context.weight)

    def forward(self, centers, contexts, negatives):
        v = self.center(centers)                                    # (B, d)
        u_pos = self.context(contexts)                              # (B, d)
        u_neg = self.context(negatives)                             # (B, K, d)
        pos = F.logsigmoid((v * u_pos).sum(1))
        neg = F.logsigmoid(-torch.bmm(u_neg, v.unsqueeze(2)).squeeze(2)).sum(1)
        return -(pos + neg).mean()


class Word2Vec:
    """Huấn luyện bằng `fit(list các list token)`; sau đó dùng `vectors`, `index`, `most_similar`, `doc_vectors`."""

    def __init__(self, dim=100, window=5, min_count=5, negative=5, epochs=5, subsample=1e-3,
                 batch_size=4096, lr=0.003, seed=42, verbose=True):
        self.dim, self.window, self.min_count, self.negative = dim, window, min_count, negative
        self.epochs, self.subsample, self.batch_size, self.lr = epochs, subsample, batch_size, lr
        self.seed, self.verbose = seed, verbose

    # ----- từ vựng -----
    def _build_vocab(self, docs):
        counts = {}
        for toks in docs:
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
        words = sorted((w for w, c in counts.items() if c >= self.min_count), key=lambda w: (-counts[w], w))
        self.words = words
        self.index = {w: i for i, w in enumerate(words)}
        self.counts = np.array([counts[w] for w in words], dtype=np.int64)

    def _encode(self, docs):
        ids, doc_ids = [], []
        for d, toks in enumerate(docs):
            row = [self.index[t] for t in toks if t in self.index]
            ids.extend(row)
            doc_ids.extend([d] * len(row))
        return np.array(ids, dtype=np.int64), np.array(doc_ids, dtype=np.int64)

    # ----- sinh cặp cho một epoch -----
    def _pairs(self, ids, doc_ids, rng):
        if self.subsample:
            f = self.counts / self.counts.sum()
            keep_p = np.minimum(1.0, (np.sqrt(f / self.subsample) + 1) * self.subsample / f)
            keep = rng.random(len(ids)) < keep_p[ids]
            ids, doc_ids = ids[keep], doc_ids[keep]
        b = rng.integers(1, self.window + 1, size=len(ids))          # cửa sổ động của từng từ trung tâm
        centers, contexts = [], []
        for k in range(1, self.window + 1):
            same_doc = doc_ids[:-k] == doc_ids[k:]
            left = same_doc & (k <= b[:-k])      # trung tâm ở vị trí i, ngữ cảnh ở i + k
            right = same_doc & (k <= b[k:])      # trung tâm ở vị trí i + k, ngữ cảnh ở i
            centers += [ids[:-k][left], ids[k:][right]]
            contexts += [ids[k:][left], ids[:-k][right]]
        centers, contexts = np.concatenate(centers), np.concatenate(contexts)
        order = rng.permutation(len(centers))
        return centers[order], contexts[order]

    def fit(self, docs):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self._build_vocab(docs)
        ids, doc_ids = self._encode(docs)
        noise = self.counts.astype(np.float64) ** 0.75
        noise /= noise.sum()
        self.model = SkipGramNS(len(self.words), self.dim)
        opt = torch.optim.SparseAdam(list(self.model.parameters()), lr=self.lr)
        self.history = []
        for epoch in range(self.epochs):
            t0 = time.time()
            centers, contexts = self._pairs(ids, doc_ids, rng)
            negatives = rng.choice(len(self.words), size=(len(centers), self.negative), p=noise)
            c_t, o_t, n_t = map(torch.from_numpy, (centers, contexts, negatives))
            total, steps = 0.0, 0
            for s in range(0, len(centers), self.batch_size):
                sl = slice(s, s + self.batch_size)
                loss = self.model(c_t[sl], o_t[sl], n_t[sl])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()
                steps += 1
            self.history.append({'epoch': epoch + 1, 'pairs': len(centers), 'loss': total / steps,
                                 'seconds': time.time() - t0})
            if self.verbose:
                h = self.history[-1]
                print(f"  epoch {h['epoch']}: {h['pairs']:,} cặp, loss {h['loss']:.4f}, {h['seconds']:.0f} s")
        self.vectors = self.model.center.weight.detach().numpy().copy()
        return self

    # ----- dùng vector -----
    def most_similar(self, word, topn=8):
        unit = self.vectors / np.linalg.norm(self.vectors, axis=1, keepdims=True).clip(1e-12)
        sims = unit @ unit[self.index[word]]
        best = np.argsort(-sims)[1:topn + 1]
        return [(self.words[i], float(sims[i])) for i in best]

    def doc_vectors(self, docs):
        """Vector văn bản = trung bình vector các từ có trong từ vựng; review không có từ nào -> vector 0."""
        out = np.zeros((len(docs), self.dim), dtype=np.float32)
        for d, toks in enumerate(docs):
            row = [self.index[t] for t in toks if t in self.index]
            if row:
                out[d] = self.vectors[row].mean(axis=0)
        return out

    def save(self, path):
        np.savez_compressed(path, vectors=self.vectors, words=np.array(self.words, dtype=str), counts=self.counts)

    @classmethod
    def load(cls, path, **params):
        data = np.load(path)
        obj = cls(**params)
        obj.vectors, obj.words, obj.counts = data['vectors'], list(data['words']), data['counts']
        obj.index = {w: i for i, w in enumerate(obj.words)}
        obj.dim = obj.vectors.shape[1]
        return obj
