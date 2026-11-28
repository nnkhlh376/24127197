"""Nạp Home Credit theo split cố định; dùng chung cho các notebook dữ liệu bảng."""
from pathlib import Path

import pandas as pd

from src.data_download import prepare_home_credit


def find_project_root(start=None):
    start = Path(start or Path.cwd()).resolve()
    for folder in [start, *start.parents]:
        if (folder / 'requirements.txt').is_file() and (folder / 'src').is_dir():
            return folder
    raise FileNotFoundError(f'Không tìm thấy gốc repo khi đi lên từ {start}')


def load_home_credit(root, split='development'):
    """Trả về các dòng thuộc `split` ('development' hoặc 'test') theo split của notebook 01."""
    root = Path(root)
    data_dir = root / 'data' / 'raw' / 'home_credit'
    split_path = root / 'data' / 'splits' / 'home_credit_split_ids.csv'
    if not split_path.is_file():
        raise FileNotFoundError('Chưa có split; hãy chạy notebook tabular/01 trước.')
    prepare_home_credit(data_dir)
    df = pd.read_csv(data_dir / 'application_train.csv')
    ids = pd.read_csv(split_path)
    keep = ids.loc[ids['split'] == split, 'SK_ID_CURR']
    if keep.empty:
        raise ValueError(f"split phải là 'development' hoặc 'test', nhận được {split!r}")
    subset = df[df['SK_ID_CURR'].isin(keep)].reset_index(drop=True)
    assert len(subset) == len(keep), 'Split không khớp với dữ liệu gốc.'
    return subset
