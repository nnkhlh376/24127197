"""Tiền xử lý Home Credit theo các lựa chọn của notebook 02–05, dùng chung cho notebook 06 và 08."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src.transformers import Winsorizer

SENTINEL_DAYS_EMPLOYED = 365243
HIGH_CARD_COLS = ['ORGANIZATION_TYPE']   # > 20 nhóm: Target Encoding (notebook 05)


def apply_fixed_rules(df):
    """Các quyết định không học từ dữ liệu (notebook 02–04), áp dụng được trước khi chia fold."""
    df = df.copy()
    df['DAYS_EMPLOYED_ANOM'] = (df['DAYS_EMPLOYED'] == SENTINEL_DAYS_EMPLOYED).astype(int)
    df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].mask(df['DAYS_EMPLOYED'] == SENTINEL_DAYS_EMPLOYED)
    df['OWN_CAR_AGE_64_65'] = df['OWN_CAR_AGE'].isin([64, 65]).astype(int)
    df.loc[df['FLAG_OWN_CAR'] == 'N', 'OWN_CAR_AGE'] = 0
    df['CODE_GENDER'] = df['CODE_GENDER'].mask(df['CODE_GENDER'] == 'XNA')
    df['NAME_FAMILY_STATUS'] = df['NAME_FAMILY_STATUS'].mask(df['NAME_FAMILY_STATUS'] == 'Unknown')
    return df


def column_groups(X):
    """Chia cột thành: số cần cắt ngưỡng (như notebook 04), số còn lại, phân loại ít nhóm, phân loại nhiều nhóm."""
    num = X.select_dtypes(include='number').columns.tolist()
    cat = X.select_dtypes(exclude='number').columns.tolist()
    n_unique = X[num].nunique()
    outlier = [c for c in n_unique[n_unique > 2].index
               if not c.endswith(('_AVG', '_MODE', '_MEDI')) and c != 'OWN_CAR_AGE']
    other = [c for c in num if c not in outlier]
    low = [c for c in cat if c not in HIGH_CARD_COLS]
    high = [c for c in cat if c in HIGH_CARD_COLS]
    return outlier, other, low, high


def build_preprocessor(X, seed=42):
    """Cắt ngưỡng 1–99% + median + Z-score cho số; "Missing" + One-Hot cho phân loại ít nhóm;
    "Missing" + Target Encoding (cross-fit) cho ORGANIZATION_TYPE."""
    outlier, other, low, high = column_groups(X)
    return ColumnTransformer([
        ('num', Pipeline([('clip', Winsorizer(0.01, 0.99)), ('impute', SimpleImputer(strategy='median')),
                          ('scale', StandardScaler())]), outlier),
        ('num2', Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                           ('scale', StandardScaler())]), other),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='constant', fill_value='Missing')),
                          ('encode', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))]), low),
        ('org', Pipeline([('impute', SimpleImputer(strategy='constant', fill_value='Missing')),
                          ('encode', TargetEncoder(target_type='binary',
                                                   cv=StratifiedKFold(5, shuffle=True, random_state=seed))),
                          ('scale', StandardScaler())]), high),
    ])
