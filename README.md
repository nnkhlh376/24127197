# Đồ án Tiền xử lý dữ liệu - 24127197

**Sinh viên:** Nguyễn Khánh Linh - **MSSV:** 24127197

Đồ án môn Khai thác dữ liệu (HCMUS): cài đặt, so sánh và giải thích các kỹ thuật tiền xử lý
cho **dữ liệu bảng** (Home Credit Default Risk) và **dữ liệu văn bản** (IMDb Movie Reviews).

- Đề bài: <https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/>
- Book: <https://nnkhlh376.github.io/data-preprocessing-24127197/>

## Dữ liệu

| Phần | Dataset | Bài toán và nhãn | Kích thước | Nguồn | Đặt tại |
|---|---|---|---|---|---|
| Bảng | Home Credit Default Risk: `application_train.csv`, `HomeCredit_columns_description.csv` | Dự đoán khách hàng gặp khó khăn trả nợ; `TARGET` = 1 (8,07%) hoặc 0 | 307.511 dòng × 122 cột (số, phân loại, nhiều giá trị thiếu) | [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data) | `data/raw/home_credit/` |
| Văn bản | IMDb Large Movie Review (`stanfordnlp/imdb`) | Phân loại cảm xúc review phim; `label` = 1 tích cực, 0 tiêu cực (cân bằng 50/50) | 25.000 train + 25.000 test (bỏ phần `unsupervised`) | [Hugging Face](https://huggingface.co/datasets/stanfordnlp/imdb) | `data/raw/imdb/` (Parquet) |

**Điều khoản sử dụng.**
- Home Credit là dữ liệu của một cuộc thi Kaggle: chỉ tải được sau khi đăng nhập và chấp nhận luật cuộc thi, và chỉ được dùng theo luật đó (phi thương mại). Không phân phối lại dữ liệu.
- IMDb do Maas và cộng sự (2011) công bố cho nghiên cứu; khi dùng cần trích dẫn bài báo *Learning Word Vectors for Sentiment Analysis* (ACL 2011).

Dữ liệu thô không được đưa lên GitHub (`data/raw/` và `data/processed/` nằm trong `.gitignore`). Danh sách ID chia tập của Home Credit nằm ở `data/splits/` để tái lập.

### Chuẩn bị Home Credit bằng Kaggle API

Notebook `book/tabular/01_data_overview.ipynb`, mục **1.1. Chuẩn bị Home Credit bằng Kaggle API**,
tự tạo `data/raw/home_credit/`, tải hai CSV còn thiếu và giải nén nếu cần.
Nếu đã có đủ hai CSV không rỗng, notebook dùng lại dữ liệu và không gọi Kaggle.

Trước lần tải đầu tiên:

1. Đăng nhập Kaggle và **chấp nhận luật cuộc thi** tại [Home Credit Rules](https://www.kaggle.com/competitions/home-credit-default-risk/rules).
2. Vào [Kaggle API settings](https://www.kaggle.com/settings/api), tạo token rồi lưu vào
   `~/.kaggle/access_token` (Windows: `%USERPROFILE%\.kaggle\access_token`),
   hoặc cấu hình biến môi trường `KAGGLE_API_TOKEN` trước khi mở Jupyter.
   Nếu dùng **Legacy API Credentials**, đặt file `kaggle.json` tại `~/.kaggle/kaggle.json`.
3. Cài `requirements.txt` theo hướng dẫn bên dưới rồi chạy notebook từ trên xuống.

Token là thông tin riêng của người chạy: không chèn vào notebook, output hoặc commit lên GitHub.
Xem [hướng dẫn xác thực Kaggle](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication).
Nếu tải thất bại, kiểm tra kết nối, token và quyền truy cập sau khi chấp nhận luật, rồi chạy lại cell.
File tải dở được giữ trong thư mục tạm và dọn khi cell kết thúc; CSV hoàn tất được dùng lại.

### Tải IMDb bằng Hugging Face

Không cần tài khoản. Lần đầu chạy, hàm `load_imdb` trong `src/data_utils.py` (gọi từ notebook `book/text/01_data_overview_eda.ipynb`) tải `stanfordnlp/imdb` bằng thư viện `datasets` rồi lưu thành `data/raw/imdb/imdb_{train,test}.parquet`; các lần sau đọc lại file Parquet. Các notebook văn bản tự tải tài nguyên NLTK cần thiết (`punkt_tab`, `stopwords`, `wordnet`, ...), và notebook `text/05` tải mô hình `sentence-transformers/all-MiniLM-L6-v2` ở lần chạy đầu.

## Cấu trúc

```text
book/        notebook và báo cáo (tabular/, text/)
src/         hàm dùng chung
data/        raw/ (không commit), processed/, splits/
results/     bảng và hình từ thí nghiệm thật
```

### Phần tự cài đặt

Đề chỉ cho dùng các thư viện được liệt kê, nên những phương pháp không có trong các thư viện đó được tự cài lại bằng numpy, scipy, scikit-learn hoặc PyTorch:

| Ở đâu | Nội dung | Dùng trong |
|---|---|---|
| `src/umap.py` | UMAP: đồ thị kNN mờ, khởi tạo phổ, tối ưu cross-entropy bằng SGD với negative sampling | tabular/06 |
| `src/word2vec.py` | Word2Vec skip-gram với negative sampling (PyTorch) | text/04 |
| `src/bpe.py` | Byte-Pair Encoding (học phép ghép trên train, áp dụng lên test) | text/02 |
| `src/transformers.py` | `Winsorizer` (cắt theo phân vị), `BinaryEncoder`, `FrequencyEncoder` | tabular/04, 05 |
| notebook tabular/02 | Little's MCAR test (ước lượng EM) | tabular/02 |
| notebook text/01 | Word cloud (matplotlib, đặt chữ theo xoắn ốc, tránh chồng bằng hộp bao) | text/01 |

## Chạy lại

Cần Python 3.12. Tạo môi trường ảo và cài thư viện với **version cố định** trong `requirements.txt`.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
jupyter lab
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # Linux; trên macOS bỏ --index-url
pip install -r requirements.txt
jupyter lab
```

Cài `torch` bản CPU trước để `pip` không kéo bản CUDA (vài GB); đồ án không cần GPU. Khi chạy notebook từ terminal bằng `jupyter nbconvert`, hãy kích hoạt `.venv` trước để kernel dùng đúng thư viện của môi trường này.

Mở notebook trong `book/` và chạy từ trên xuống. Notebook tự tìm thư mục gốc repo,
nên có thể mở từ bất kỳ thư mục con nào.

## Build book

Book dùng [Jupyter Book 2](https://jupyterbook.org) (cần Node.js ≥ 18), cấu hình tại `book/myst.yml`.

```bash
cd book
jupyter book start          # xem trước tại http://localhost:3000
jupyter book build --html   # xuất HTML vào book/_build/html
```

Mỗi lần push lên `main`, workflow `.github/workflows/deploy-book.yml` tự build và xuất bản lên
GitHub Pages. Book hiển thị output đã lưu trong notebook; notebook không được chạy lại trên CI.
