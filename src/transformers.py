"""Bộ biến đổi tự viết, tương thích scikit-learn, dùng chung cho các notebook dữ liệu bảng."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class Winsorizer(BaseEstimator, TransformerMixin):
    """Cắt mỗi cột về [phân vị `lower`, phân vị `upper`] học trên dữ liệu fit (bỏ qua NaN).

    NaN được giữ nguyên để bước điền khuyết phía sau xử lý.
    """

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.lower, axis=0)
        self.high_ = np.nanquantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def _as_object_frame(X):
    import pandas as pd
    frame = pd.DataFrame(X).copy()
    frame.columns = [str(c) for c in frame.columns]
    return frame.astype(object).where(frame.notna(), '__nan__')


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Thay mỗi nhóm bằng tỷ lệ xuất hiện của nhóm đó trong dữ liệu fit; nhóm chưa gặp nhận 0."""

    def fit(self, X, y=None):
        frame = _as_object_frame(X)
        self.columns_ = list(frame.columns)
        self.freq_ = {c: frame[c].value_counts(normalize=True).to_dict() for c in self.columns_}
        self.n_features_in_ = frame.shape[1]
        return self

    def transform(self, X):
        frame = _as_object_frame(X)
        frame.columns = self.columns_
        return np.column_stack([frame[c].map(self.freq_[c]).fillna(0.0).to_numpy(dtype=float)
                                for c in self.columns_])

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f'{c}_freq' for c in self.columns_], dtype=object)


class BinaryEncoder(BaseEstimator, TransformerMixin):
    """Đánh số các nhóm 1..K (theo thứ tự chữ cái, học trên dữ liệu fit) rồi viết dạng nhị phân.

    Mã 0 dành cho nhóm chưa gặp khi fit, nên cần ceil(log2(K + 1)) cột cho mỗi cột gốc.
    """

    def fit(self, X, y=None):
        frame = _as_object_frame(X)
        self.columns_ = list(frame.columns)
        self.codes_, self.n_bits_ = {}, {}
        for c in self.columns_:
            levels = sorted(frame[c].unique(), key=str)
            self.codes_[c] = {level: i + 1 for i, level in enumerate(levels)}
            self.n_bits_[c] = int(np.ceil(np.log2(len(levels) + 1)))
        self.n_features_in_ = frame.shape[1]
        return self

    def transform(self, X):
        frame = _as_object_frame(X)
        frame.columns = self.columns_
        blocks = []
        for c in self.columns_:
            codes = frame[c].map(self.codes_[c]).fillna(0).to_numpy(dtype=np.int64)
            bits = (codes[:, None] >> np.arange(self.n_bits_[c] - 1, -1, -1)) & 1
            blocks.append(bits.astype(float))
        return np.hstack(blocks)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f'{c}_bit{b}' for c in self.columns_ for b in range(self.n_bits_[c])], dtype=object)
