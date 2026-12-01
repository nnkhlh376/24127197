"""Chuẩn bị hai CSV Home Credit; được gọi từ notebook 01."""
import csv
from pathlib import Path
import shutil
import tempfile
import zipfile


REQUIRED_FILES = {
    'application_train.csv': ('utf-8', {'SK_ID_CURR', 'TARGET'}),
    'HomeCredit_columns_description.csv': ('cp1252', {'Table', 'Row', 'Description'}),
}


def validate_csv(path, encoding, expected_columns):
    with path.open(encoding=encoding, newline='') as source:
        header = next(csv.reader(source), [])
    if not expected_columns.issubset(header):
        raise ValueError(f'{path.name} thiếu cột bắt buộc; kiểm tra lại file tại {path.parent}.')


def prepare_home_credit(data_dir):
    """Tải file thiếu, giải nén và kiểm tra header; không tải lại CSV có sẵn."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    missing = [name for name in REQUIRED_FILES
               if not (data_dir / name).is_file() or (data_dir / name).stat().st_size == 0]
    if missing:
        # Import muộn để người đã có dữ liệu không cần xác thực hay kết nối mạng.
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
            api = KaggleApi()
            api.authenticate()
        except (Exception, SystemExit):
            raise RuntimeError(
                'Chưa khởi tạo được Kaggle API. Cài requirements.txt và cấu hình token '
                'theo README; khởi động lại kernel nếu cần rồi chạy lại cell.'
            ) from None
        for name in missing:
            print('Đang tải:', name)
            try:
                with tempfile.TemporaryDirectory(dir=data_dir) as temporary:
                    staging = Path(temporary)
                    api.competition_download_file(
                        'home-credit-default-risk', name, path=str(staging), quiet=True
                    )
                    downloaded = staging / name
                    archive = staging / (name + '.zip')
                    if not downloaded.is_file() and archive.is_file():
                        with zipfile.ZipFile(archive) as zipped:
                            # Chỉ đọc đúng CSV, không giải nén đường dẫn tùy ý.
                            with zipped.open(name) as source, downloaded.open('wb') as target:
                                shutil.copyfileobj(source, target)
                    if not downloaded.is_file() or downloaded.stat().st_size == 0:
                        raise ValueError('Không nhận được CSV hợp lệ.')
                    validate_csv(downloaded, *REQUIRED_FILES[name])
                    downloaded.replace(data_dir / name)
            except Exception:
                raise RuntimeError(
                    f'Không tải/chuẩn bị được {name}. Kiểm tra mạng, token Kaggle '
                    'và việc chấp nhận luật tại '
                    'https://www.kaggle.com/competitions/home-credit-default-risk/rules. '
                    'Sau khi khắc phục, chạy lại cell.'
                ) from None
    else:
        print('Đã có đủ CSV; dùng lại dữ liệu trên máy, không gọi Kaggle.')
    for name, settings in REQUIRED_FILES.items():
        validate_csv(data_dir / name, *settings)
        print('Sẵn sàng:', name)


IMDB_SPLITS = ('train', 'test')


def prepare_imdb(data_dir):
    """Tải IMDb (stanfordnlp/imdb) từ Hugging Face một lần, lưu train/test thành Parquet; bỏ split `unsupervised`."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    targets = {split: data_dir / f'imdb_{split}.parquet' for split in IMDB_SPLITS}
    if all(path.is_file() for path in targets.values()):
        print('Đã có IMDb dạng Parquet; dùng lại dữ liệu trên máy, không gọi Hugging Face.')
    else:
        # Import muộn: chỉ cần thư viện `datasets` và mạng khi chưa có dữ liệu.
        import datasets
        datasets.disable_progress_bars()
        print('Đang tải stanfordnlp/imdb từ Hugging Face...')
        dataset = datasets.load_dataset('stanfordnlp/imdb', cache_dir=str(data_dir / 'hf_cache'))
        for split, path in targets.items():
            dataset[split].to_pandas().to_parquet(path, index=False)
    for split, path in targets.items():
        print(f'Sẵn sàng: imdb_{split}.parquet')
    return targets
