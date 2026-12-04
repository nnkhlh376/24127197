# Đồ án Tiền xử lý dữ liệu

**Sinh viên:** *Nguyễn Khánh Linh* — **MSSV:** 24127197
**Môn:** Khai thác dữ liệu — HCMUS
**Đề bài:** <https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/>

## Mục tiêu

Đồ án cài đặt, so sánh và giải thích các kỹ thuật tiền xử lý cho hai loại dữ liệu: **dữ liệu bảng** (hồ sơ vay tiêu dùng, dự đoán vỡ nợ) và **văn bản** (review phim, phân loại cảm xúc). Chất lượng của mô hình phụ thuộc nhiều vào cách dữ liệu được làm sạch và biểu diễn, nhưng không có kỹ thuật nào tốt nhất cho mọi bài toán. Vì vậy, với mỗi bước (giá trị thiếu, ngoại lai, chuẩn hóa, mã hóa, chọn đặc trưng, mất cân bằng; làm sạch, tách từ, stop words, dạng từ, vector hóa), đồ án thử nhiều phương án như những **thí nghiệm song song**, đo bằng cùng một mô hình và kiểm định thống kê, rồi mới chọn phương án đưa vào **pipeline cuối**. Pipeline cuối của mỗi phần được đánh giá một lần trên tập test dành riêng và so với baseline.

## Dữ liệu

| Phần | Dataset | Bài toán | Kích thước |
|---|---|---|---|
| (a) Bảng | Home Credit Default Risk — `application_train.csv` | Dự đoán khó khăn thanh toán (TARGET 0/1) | 307.511 dòng × 122 cột |
| (b) Văn bản | IMDb Movie Reviews | Phân loại cảm xúc (0 tiêu cực / 1 tích cực) | 25.000 train + 25.000 test |

## Nguyên tắc thí nghiệm

1. **Chia tập trước mọi thứ.** Dữ liệu bảng: 20% được tách làm test (phân tầng theo nhãn, `SEED = 42`) ngay ở notebook 01, danh sách ID lưu ở `data/splits/`. Văn bản: dùng train/test chính thức 25.000/25.000 của IMDb.
2. **Mọi bước học từ dữ liệu chỉ `fit` trên phần train của fold.** Imputer, scaler, encoder, bộ chọn đặc trưng, sampler, từ vựng và IDF đều nằm trong `Pipeline` của scikit-learn hoặc imbalanced-learn, nên không có thông tin nào của fold kiểm tra lọt vào lúc huấn luyện.
3. **Các phương án là nhánh song song.** Mỗi so sánh dùng cùng dữ liệu, cùng 5 fold (`StratifiedKFold`, `SEED = 42`) và cùng mô hình; chỉ bước đang xét thay đổi. Khác biệt được kiểm định bằng t-test ghép cặp theo fold, có hiệu chỉnh Bonferroni khi so nhiều cặp.
4. **Chọn bằng CV, test mở một lần.** Siêu tham số (C, ngưỡng quyết định) được chọn bằng CV lồng hoặc xác suất out-of-fold. Tập test chỉ được dùng ở notebook pipeline cuối của mỗi phần, sau khi cấu hình đã chốt.
5. **Không bịa số liệu.** Mọi điểm số và p-value trong book do code tính ra, được in ra và gán vào biến Python. Phép tính chậm (KNN-imputer, LOF, t-SNE, ...) chạy trên mẫu con phân tầng, và kích thước mẫu được ghi rõ ở từng chỗ.

## Nội dung

**Phần (a) — Dữ liệu bảng**
1. Tổng quan dữ liệu và baseline
2. EDA chuyên sâu
3. Xử lý giá trị thiếu
4. Phát hiện ngoại lai
5. Chuẩn hóa và mã hóa
6. Lựa chọn và giảm chiều đặc trưng
7. [Nâng cao] Mất cân bằng lớp
8. Pipeline cuối

**Phần (b) — Văn bản**
1. Tổng quan và Text EDA
2. Làm sạch và tokenization
3. Stop words, stemming, lemmatization
4. Vector hóa
5. [Nâng cao] Sentence Transformer
6. Pipeline cuối

**Báo cáo tổng hợp:** so sánh, thảo luận và hạn chế.
