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
