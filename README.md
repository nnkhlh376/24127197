# Đồ án Tiền xử lý dữ liệu — 24127197

**Sinh viên:** Nguyễn Khánh Linh — **MSSV:** 24127197

Đồ án môn Khai thác dữ liệu (HCMUS): cài đặt, so sánh và giải thích các kỹ thuật tiền xử lý
cho **dữ liệu bảng** (Home Credit Default Risk) và **dữ liệu văn bản** (IMDb Movie Reviews).

- Đề bài: <https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/>
- Book: <https://nnkhlh376.github.io/data-preprocessing-24127197/>

## Dữ liệu

| Phần | Dataset | Nguồn | Đặt tại |
|---|---|---|---|
| Bảng | Home Credit — `application_train.csv`, `HomeCredit_columns_description.csv` | [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data) | `data/raw/home_credit/` |
| Văn bản | IMDb (25.000 train / 25.000 test) | [Hugging Face](https://huggingface.co/datasets/stanfordnlp/imdb) | tải bằng thư viện `datasets` |

Dữ liệu thô không được đưa lên GitHub. Danh sách ID chia tập nằm ở `data/splits/` để tái lập.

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

## Cấu trúc

```text
book/        notebook và báo cáo (tabular/, text/)
src/         hàm dùng chung
data/        raw/ (không commit), processed/, splits/
results/     bảng và hình từ thí nghiệm thật
```

## Chạy lại

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
jupyter lab
```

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
