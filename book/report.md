# Báo cáo tổng hợp

Mọi số liệu trong báo cáo này do các notebook tính ra; mỗi mục dẫn về notebook tương ứng. Trừ khi ghi khác, điểm là trung bình 5-fold CV trên tập phát triển (dữ liệu bảng) hoặc tập train (văn bản), với cùng các fold và `SEED = 42` cho mọi nhánh được so sánh. Tập test chỉ được mở một lần, ở notebook pipeline cuối của mỗi phần.

## 1. Tóm tắt

- **Dữ liệu bảng (Home Credit, 8,07% vỡ nợ).** Pipeline cuối gồm quy tắc cố định → cắt ngưỡng 1–99% → median → Z-score / One-Hot / Target Encoding → 40 đặc trưng theo Gradient Boosting → Logistic Regression với trọng số lớp, ngưỡng 0,69 chọn bằng CV. Trên test, F1-macro tăng từ **0,4916** (baseline) lên **0,6083** (bootstrap 95%: +0,110 đến +0,123), recall lớp vỡ nợ từ 0,013 lên 0,356.
- **Toàn bộ cải thiện đó đến từ trọng số lớp và ngưỡng quyết định.** AUC-ROC không đổi (0,7469 so với 0,7484, khoảng tin cậy của hiệu chứa 0). Các kỹ thuật điền thiếu, xử lý ngoại lai, chuẩn hóa, mã hóa và chọn đặc trưng ở notebook 03–06 cho kết quả ngang nhau trong phạm vi vài phần nghìn; phương pháp phức tạp (MICE, KNN-imputer, SMOTE, ADASYN, PCA) không thắng phương pháp đơn giản.
- **Văn bản (IMDb).** Pipeline cuối gồm làm sạch 9 bước (giữ điểm `x/10` và `!`/`?`) → tách từ NLTK → bỏ stop words nhưng giữ phủ định → TF-IDF (1, 2)-gram → Linear SVM. Trên 25.000 review test, F1-macro tăng từ **0,8828** (baseline) lên **0,8980** (bootstrap 95%: +0,012 đến +0,018). Bước có lợi nhất là bigram đi kèm chọn lại hệ số điều chuẩn C bằng CV lồng (+0,014); làm sạch và bỏ stop words mỗi bước thêm khoảng 0,003. Word2Vec tự cài và Sentence Transformer đều kém TF-IDF.
- **Bài học chung:** chỉ số "nội tại" (NRMSE khi điền thiếu, silhouette, độ tương đồng cosine) xếp hạng phương pháp khác với chỉ số trên mô hình; tiền xử lý có lợi nhất là những bước giữ lại thông tin liên quan tới nhãn (điểm `x/10`, phủ định, bigram, trọng số lớp), không phải những biến đổi tổng quát.

## 2. Phần (a): Dữ liệu bảng

### 2.1. Các lựa chọn

Mô hình đánh giá cố định là Logistic Regression để chỉ tiền xử lý thay đổi. Các notebook 03–06 chạy trên mẫu con phân tầng 30.000–50.000 dòng của tập phát triển (các phép tính O(n²) như KNN, LOF, t-SNE); notebook 07–08 chạy trên toàn bộ 246.008 dòng.

| Bước | Các phương án đã thử | Phương án chọn | Lý do (dẫn số liệu) |
|---|---|---|---|
| EDA ([02](tabular/02_eda.ipynb)) | D'Agostino cho 72 cột số, Pearson/Spearman, missingno, Little's MCAR test tự cài (EM) | Spearman thay Pearson; coi thiếu là MAR/MNAR | 0/72 cột chuẩn; Little's test bác bỏ MCAR; 15 nhóm đa cộng tuyến (\|r\| > 0,9) |
| Giá trị thiếu ([03](tabular/03_missing_values.ipynb)) | mean, median, mode, KNN (k = 3, 5, 10), MICE | **median**, không thêm chỉ báo thiếu; `OWN_CAR_AGE` = 0 khi không có xe; nhóm "Missing" cho cột phân loại | Che 10% MCAR: MICE tốt nhất (NRMSE 0,494 so với 0,996 của mean), nhưng che theo khối thì cả ba ≈ 1,01. Trên mô hình: MICE ≈ median (AUC p = 0,69); KNN10 +0,0024 AUC (p = 0,017, không qua Bonferroni) nhưng chậm gấp khoảng 30 lần; chỉ báo thiếu không giúp (p = 0,43) |
| Ngoại lai ([04](tabular/04_outliers.ipynb)) | IQR, Z-score, Isolation Forest (contamination 0,01/0,05/0,1), LOF (k = 10/20/50), DBSCAN | **không xóa dòng**, cắt ngưỡng 1–99% học trên train, cờ `OWN_CAR_AGE_64_65` | Xóa 5% ngoại lai hay cắt ngưỡng đều cho AUC 0,7448–0,7450 (p ≥ 0,16); nhóm bị Isolation Forest đánh dấu có tỷ lệ vỡ nợ cao hơn, tức bất thường mang thông tin |
| Chuẩn hóa ([05](tabular/05_scaling_encoding.ipynb)) | Min-Max, Z-score, Robust, Quantile (uniform/normal); Levene | **Z-score** | Z-score = Robust = Min-Max về AUC (0,7451); Quantile-normal kém hơn 0,0028 (p = 0,001) |
| Mã hóa ([05](tabular/05_scaling_encoding.ipynb)) | One-Hot, Ordinal, Target (cross-fit), Binary, Frequency | **One-Hot** cho cột ít nhóm, **Target Encoding cross-fit** cho `ORGANIZATION_TYPE` (58 nhóm) | Target Encoding: AUC 0,7452, 1 cột, VIF 2,15 so với 3.078 của One-Hot. Minh họa rò rỉ: Target Encoding không cross-fit cho một cột nhiễu AUC 0,813, cross-fit về 0,506 |
| Chọn đặc trưng ([06](tabular/06_feature_selection.ipynb)) | ANOVA F, Chi-square, MI, RF, GB, RFE-CV (tiền xử lý trong từng fold), PCA, t-SNE, **UMAP tự cài** | **40 đặc trưng theo Gradient Boosting**, chọn lại trong mỗi fold | F1-macro 0,5303 so với 0,5290 khi dùng cả 180 cột (p = 0,49) với ít hơn 4,5 lần số cột; PCA kém ở mọi k < 180 (p < 0,001); MI không ổn định (Jaccard top-20 giữa các fold 0,24); RFE theo hệ số LR sụp dưới 20 cột vì đa cộng tuyến. UMAP tự cài chạy toàn bộ 246.008 dòng trong 110 giây (t-SNE chậm hơn khoảng 6 lần ở 50.000 dòng); hai lớp không tách trong 2D (κ của `TARGET` 0,014), bố cục gắn chặt với các cột rời rạc và giá trị thiếu đã điền |
| Mất cân bằng ([07](tabular/07_class_imbalance.ipynb)) | không xử lý, `class_weight`, Random Under/Over-sampling, SMOTE, ADASYN | **`class_weight="balanced"` + ngưỡng chọn bằng CV** | Ở ngưỡng 0,5 mọi cách cho F1-macro 0,528–0,532 (không xử lý 0,489); SMOTE và ADASYN giảm AUC 0,008 (p < 0,001); sau khi chọn ngưỡng bằng CV lồng, "không xử lý" (0,6044) ngang `class_weight` (0,6050, p = 0,61) |

### 2.2. Pipeline cuối và kết quả trên test

Chi tiết ở [notebook 08](tabular/08_final_pipeline.ipynb). **Ablation** trên 5-fold CV toàn bộ tập phát triển, mỗi bước thêm một thay đổi:

| Pipeline | F1-macro | Recall (vỡ nợ) | AUC-ROC | So với bước trước |
|---|---|---|---|---|
| A. Baseline (notebook 01) | 0,4906 | 0,012 | 0,7436 | |
| B. A + trọng số lớp | 0,5307 | 0,675 | 0,7449 | F1 +0,0402 (5/5 fold, p ≈ 0) |
| C. Tiền xử lý 02–05 + trọng số lớp | 0,5299 | 0,675 | 0,7455 | không khác (p ≥ 0,13) |
| D. C + 40 đặc trưng GB | 0,5297 | 0,676 | 0,7446 | không khác (p ≥ 0,07) |

**Test (61.503 hồ sơ, mở một lần):**

| | F1-macro | Precision (vỡ nợ) | Recall (vỡ nợ) | AUC-ROC |
|---|---|---|---|---|
| A. Baseline, ngưỡng 0,5 | 0,4916 | 0,5565 | 0,0129 | 0,7484 |
| D. Pipeline cuối, ngưỡng 0,5 | 0,5307 | 0,1600 | 0,6727 | 0,7469 |
| D. Pipeline cuối, ngưỡng 0,69 | **0,6083** | 0,2495 | 0,3561 | 0,7469 |

- **Khớp với CV:** F1-macro test nằm trong 1 độ lệch chuẩn của CV. AUC và AP trên test cao hơn CV khoảng 1,6–2,8 độ lệch chuẩn, nhưng ở **cả** baseline lẫn pipeline cuối. Baseline không có bước lựa chọn nào, nên cách giải thích hợp lý là tập test hơi dễ xếp hạng hơn các fold CV. Chiều chênh lệch tự nó không chứng minh được là không có rò rỉ; điều loại trừ rò rỉ là thiết kế: mọi bước học từ dữ liệu fit trong fold train, ngưỡng chọn trên xác suất out-of-fold, và test chỉ mở một lần.
- **Loại lỗi:** baseline bỏ sót 98,7% hồ sơ vỡ nợ. Pipeline cuối ở ngưỡng 0,5 bắt 67% nhưng cảnh báo nhầm 31% hồ sơ tốt; ngưỡng 0,69 cân bằng hơn (bắt 36%, cảnh báo nhầm 9,4%, precision gấp 3 lần tỷ lệ nền).
- **Thảo luận.** ROC và PR của baseline và pipeline cuối gần như trùng nhau: ba cấu hình trong bảng là ba điểm làm việc khác nhau trên **cùng một đường cong**. Với Logistic Regression trên 246 nghìn dòng, các bước tiền xử lý không làm mô hình xếp hạng rủi ro tốt hơn; thông tin dự báo tập trung ở ba cột `EXT_SOURCE_*` (67% importance của Gradient Boosting), và giới hạn AUC ≈ 0,75 là giới hạn của bảng `application`. Vấn đề thực sự của bài toán là mất cân bằng lớp và chọn ngưỡng.

## 3. Phần (b): Văn bản

### 3.1. Các lựa chọn

Mọi so sánh dùng 5-fold CV trên 25.000 review train; test chỉ dùng cho OOV (notebook 02) và đánh giá cuối (notebook 06).

| Bước | Các phương án đã thử | Phương án chọn | Lý do (dẫn số liệu) |
|---|---|---|---|
| EDA ([01](text/01_data_overview_eda.ipynb)) | độ dài theo nhãn (Mann-Whitney, KS), TTR, Heaps, Zipf (OLS và MLE), log-odds Dirichlet, word cloud tự cài | không dùng độ dài làm đặc trưng; giữ điểm `x/10` và từ phủ định | Độ dài không khác giữa hai lớp (Mann-Whitney p = 0,82); Zipf s = 1,21 (R² 0,984), 38% hapax; điểm `x/10` trung bình 2,8 ở review tiêu cực so với 8,5 ở tích cực |
| Làm sạch ([02](text/02_cleaning_tokenization.ipynb)) | thô, 9 bước, làm sạch mạnh tay, xóa cả điểm số, bỏ `!`/`?` | **9 bước** (HTML, cp1252, chữ thường, URL, mention, hashtag, số có điều kiện `x/10` → `rating_x`, ký tự đặc biệt giữ `!`/`?`, khoảng trắng) | \|V\| giảm 71,4% mà độ dài không đổi (KS D = 0,003). BoW + LR: 0,8791 so với thô 0,8728 (p = 0,010); xóa điểm số giảm còn 0,8740 (p = 0,0006) |
| Tokenization ([02](text/02_cleaning_tokenization.ipynb)) | word (NLTK), sentence, character, **BPE tự cài** 1k/4k/16k | **word-level NLTK** | OOV theo lượt trên test 0,90% (văn bản thô 3,20%); BPE 16k OOV 0,002% nhưng token không phải từ thật nên không stemming/lemmatization được; character \|V\| = 41 |
| Stop words ([03](text/03_stopwords_normalization.ipynb)) | giữ, bỏ theo NLTK, bỏ nhưng giữ phủ định | **bỏ, giữ `not`/`no`/`nor`/`n't`** | Naive Bayes +0,018 (p = 0,0001); LR không đổi (p ≥ 0,14). Giữ hay bỏ phủ định không khác có ý nghĩa (p 0,13–0,39); giữ vì bigram `not funny` chỉ 6,9% tích cực so với 47,9% của `funny` |
| Dạng từ ([03](text/03_stopwords_normalization.ipynb)) | Porter, Snowball, WordNet, WordNet + POS | **không biến đổi** | Collision rate 13,6–28,5% (tỷ lệ dạng gốc gộp từ 2 loại từ trở lên, tính cả gộp đúng như `movie`/`movies`); 11–71 nhóm trộn cảm xúc; LR không cải thiện (p ≥ 0,10); WordNet + POS chậm gấp khoảng 50 lần Porter |
| Vector hóa ([04](text/04_vectorization.ipynb)) | BoW, TF-IDF với n = 1, 2, 3; **Word2Vec skip-gram tự cài** (PyTorch) | **n-gram (1, 2)**, `min_df = 2` | BoW n = 1 → 2: 0,8821 → 0,8956 (p = 0,0001); n = 3 không thêm (p = 0,47). Word2Vec 0,8755, thua TF-IDF unigram 0,017. Silhouette và AUC cosine xếp hạng ngược với F1 |
| Embedding câu ([05](text/05_sentence_embeddings.ipynb)) | `all-MiniLM-L6-v2` cắt 256 token / chia đoạn, ghép với TF-IDF | **không dùng** | Linear SVM: ST chia đoạn 0,8387 so với TF-IDF n = 2 0,9071; thua ở mọi cỡ dữ liệu 100–20.000; ghép không thêm (p = 0,44); encode chậm khoảng 450 lần. ST nhận ra `great movie` ≈ `excellent film` (0,878) nhưng cũng coi `good` ≈ `not good` (0,819) |

### 3.2. Pipeline cuối và kết quả trên test

Chi tiết ở [notebook 06](text/06_final_pipeline.ipynb). **Bậc thang** trên 5-fold CV, mỗi bậc thêm một thay đổi (riêng L1 đổi cả cách làm sạch lẫn cách tách từ):

| Cấu hình | F1-macro CV | So với bậc trước |
|---|---|---|
| L0. Baseline: bỏ `<br />`, chữ thường, TF-IDF unigram, LR C = 1 | 0,8869 | |
| L0b. + `min_df = 2` | 0,8864 | −0,0005 (1/5 fold, p = 0,28) |
| L1. + làm sạch 9 bước, tách từ NLTK | 0,8895 | +0,0030 (4/5 fold, p = 0,036) |
| L2. + bỏ stop words, giữ phủ định | 0,8927 | +0,0032 (5/5 fold, p = 0,025) |
| L3. + bigram (C = 1) | 0,8919 | −0,0007 (p = 0,15) |
| TF-IDF n = 2 + LR, C chọn bằng CV lồng (C = 30) | 0,9062 | +0,0142 so với L3 (5/5 fold, p < 0,0001) |
| **TF-IDF n = 2 + Linear SVM, C chọn bằng CV lồng (C = 1)** | **0,9071** | +0,0010 so với LR (p = 0,12) |
| BoW n = 2 + LR, C chọn bằng CV lồng | 0,8963 | kém Linear SVM 0,0108 (p = 0,0009) |

**Test (25.000 review, mở một lần):**

| | Accuracy | F1-macro | AUC-ROC |
|---|---|---|---|
| Baseline | 0,8828 | 0,8828 | 0,9529 |
| Pipeline cuối | **0,8980** | **0,8980** | **0,9615** |
| Pipeline cuối, bỏ 123 review trùng train | 0,8975 | 0,8975 | 0,9611 |

- **Cải thiện có ý nghĩa:** +0,0152 F1-macro, khoảng tin cậy bootstrap 95% [0,0120; 0,0184]. Review trùng train–test không thổi phồng kết quả (bỏ đi chỉ giảm 0,0005).
- **Test thấp hơn CV** ở cả baseline (−0,0041) và pipeline cuối (−0,0091). Một giải thích khả dĩ: train và test của IMDb lấy từ các bộ phim khác nhau, trong khi CV trộn review của cùng phim vào train và validation, nên những đặc trưng riêng của phim (tên phim, tên diễn viên) giúp ở CV nhưng không giúp trên test. Thứ hạng giữa hai mô hình không đổi.
- **Phân tích lỗi** (tỷ lệ lỗi chung 10,2%): review có từ 3 từ chuyển ý trở lên khó hơn (11,6% so với 9,5%, p < 10⁻⁶); review có điểm `rating_x` dễ hơn (6,7% so với 10,5%), xác nhận quyết định giữ điểm số ở notebook 02; review có phủ định đứng gần (`not good`, `didn't like`, 4.346 review) không khó hơn các review khác (10,4% so với 10,2%, p = 0,66). 87% lỗi nằm ở 40% review có độ tự tin thấp nhất. Trong các lỗi tự tin nhất, nhiều review có nội dung trái với nhãn (nhãn IMDb lấy từ số sao, ví dụ một review "pure genius … rating_9" mang nhãn tiêu cực), tức là nhiễu nhãn mà không bước tiền xử lý nào sửa được.
- **Thảo luận.** Tiền xử lý văn bản kinh điển cho lợi ích nhỏ nhưng nhất quán. Lợi ích lớn đến từ việc giữ thông tin mang nhãn (điểm số, phủ định) và từ việc chọn siêu tham số điều chuẩn **cùng với** biểu diễn: kết luận "bigram không giúp TF-IDF" ở notebook 04 chỉ đúng khi C cố định bằng 1. Lỗi còn lại chủ yếu thuộc về giới hạn của túi từ (review vừa khen vừa chê, mỉa mai) và của nhãn, không còn là vấn đề tiền xử lý.

## 4. Thảo luận chung

**1. Phương pháp phức tạp hiếm khi thắng phương pháp đơn giản trên mô hình.**

| Phức tạp | Đơn giản | Kết quả |
|---|---|---|
| MICE, KNN-imputer | median | ngang nhau (MICE p = 0,69); KNN +0,0024 AUC, không qua Bonferroni, chậm 30 lần |
| Xóa ngoại lai bằng Isolation Forest | giữ, cắt ngưỡng | AUC như nhau (p ≥ 0,16) |
| SMOTE, ADASYN | trọng số lớp | AUC **giảm** 0,008 |
| Lemmatization kèm POS | không biến đổi | không cải thiện, chậm 50 lần |
| Word2Vec, Sentence Transformer | TF-IDF n-gram | thua 0,017 và 0,060–0,068 F1 |

Các khác biệt giữa những lựa chọn hợp lý thường ở mức vài phần nghìn, nhỏ hơn hoặc bằng độ dao động giữa các fold. Khi chênh lệch nhỏ như vậy, đồ án chọn theo chi phí, độ ổn định và rủi ro rò rỉ, và ghi rõ rằng lựa chọn không dựa trên khác biệt có ý nghĩa thống kê.

**2. Những bước có lợi đều giữ lại hoặc thêm thông tin liên quan tới nhãn,** và thường đến từ việc đọc dữ liệu (EDA) chứ không từ một kỹ thuật tổng quát:
- giữ điểm `x/10` khi xóa số (EDA cho thấy 2,8 so với 8,5): bỏ đi làm giảm F1 có ý nghĩa;
- giữ phủ định và dùng bigram: bắt được `not good`, `not worth`;
- trọng số lớp và ngưỡng quyết định: +0,117 F1-macro trên test của dữ liệu bảng.

**3. Chỉ số nội tại không thay được chỉ số trên mô hình.**
- MICE khôi phục giá trị bị che tốt nhất (NRMSE) nhưng không cho mô hình tốt hơn median; lợi thế của nó đến từ việc chép giữa các cột gần trùng và mất đi khi che theo khối, đúng với kiểu thiếu thật.
- Word2Vec có silhouette và AUC cosine cao nhất nhưng F1 thấp nhất; tương quan Spearman giữa thứ tự hình học và thứ tự F1 là âm (−0,43).
- Sentence Transformer gom cụm theo chủ đề phim, không theo cảm xúc (ARI 0,02–0,03).

Muốn chọn một bước tiền xử lý cho bài toán dự đoán thì phải đo trên chính bài toán đó.

**4. Rò rỉ dữ liệu làm điểm tăng mạnh và khó phát hiện.** Hai minh họa trong đồ án:
- Target Encoding không cross-fit cho một cột **hoàn toàn ngẫu nhiên** AUC 0,813 (đúng: 0,506), [notebook 05](tabular/05_scaling_encoding.ipynb).
- SMOTE trước khi chia tập đẩy AUC của kNN từ 0,60 lên 0,91, [notebook 07](tabular/07_class_imbalance.ipynb).

Vì vậy mọi bước học từ dữ liệu (imputer, scaler, encoder, bộ chọn đặc trưng, sampler, từ vựng, IDF, Word2Vec) đều nằm trong `Pipeline` và chỉ fit trên fold train; siêu tham số (C, ngưỡng) chọn bằng CV lồng hoặc xác suất out-of-fold; test mở đúng một lần.

**5. Chi phí tính toán là một tiêu chí thật.** KNN-imputer chậm 30 lần median, chọn đặc trưng bằng Gradient Boosting làm fit chậm 16 lần, Sentence Transformer encode chậm khoảng 450 lần TF-IDF trên CPU, ADASYN chậm gấp 5 lần trọng số lớp. Không bước nào trong số đó mang lại cải thiện có ý nghĩa.

## 5. Hạn chế và hướng phát triển

- **Mô hình cố định và tuyến tính.** Logistic Regression và Linear SVM giúp so sánh công bằng các bước tiền xử lý, nhưng kết luận có thể khác với mô hình cây (không cần chuẩn hóa, ít nhạy ngoại lai) hoặc mạng nơ-ron. Siêu tham số của dữ liệu bảng chưa được tối ưu.
- **Mẫu con.** Notebook 03–06 chạy trên 30.000–50.000 dòng do giới hạn CPU; notebook 08 xác nhận các kết luận trên toàn bộ dữ liệu, nhưng một số khác biệt nhỏ có thể bị bỏ sót.
- **Kiểm định lạc quan.** t-test ghép cặp theo fold coi 5 fold là độc lập trong khi chúng dùng chung phần lớn dữ liệu train; chưa áp dụng hiệu chỉnh Nadeau–Bengio. Đồ án dùng thêm Bonferroni và bootstrap trên test để bù phần nào.
- **Dữ liệu bảng:** chỉ dùng `application_train`; các bảng lịch sử tín dụng (`bureau`, `previous_application`, ...) có thể cải thiện AUC nhiều hơn mọi bước tiền xử lý. SMOTE chạy sau One-Hot thay vì `SMOTENC`. Ngưỡng tối ưu F1-macro, chưa theo chi phí cho vay thực tế.
- **Văn bản:** một miền (review phim, tiếng Anh); Sentence Transformer không được fine-tune; chưa thử mô hình ngôn ngữ fine-tune trên IMDb, vốn được biết là vượt TF-IDF ở bài toán này.

## 6. Tài liệu tham khảo

- Đề bài: <https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/>
- Home Credit Default Risk (Kaggle): <https://www.kaggle.com/competitions/home-credit-default-risk>
- Maas, A. L. et al. (2011). *Learning Word Vectors for Sentiment Analysis*. ACL. (Bộ dữ liệu IMDb.)
- Little, R. J. A. (1988). A test of missing completely at random for multivariate data with missing values. *JASA*, 83(404).
- van Buuren, S. & Groothuis-Oudshoorn, K. (2011). mice: Multivariate Imputation by Chained Equations in R. *Journal of Statistical Software*, 45(3).
- Liu, F. T., Ting, K. M. & Zhou, Z.-H. (2008). Isolation Forest. *ICDM*.
- Breunig, M. M. et al. (2000). LOF: Identifying Density-Based Local Outliers. *SIGMOD*.
- Ester, M. et al. (1996). A Density-Based Algorithm for Discovering Clusters (DBSCAN). *KDD*.
- Micci-Barreca, D. (2001). A preprocessing scheme for high-cardinality categorical attributes. *SIGKDD Explorations*, 3(1).
- Chawla, N. V. et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *JAIR*, 16.
- He, H. et al. (2008). ADASYN: Adaptive Synthetic Sampling Approach for Imbalanced Learning. *IJCNN*.
- Monroe, B. L., Colaresi, M. P. & Quinn, K. M. (2008). Fightin' Words: Lexical Feature Selection and Evaluation for Identifying the Content of Political Conflict. *Political Analysis*, 16(4).
- Sennrich, R., Haddow, B. & Birch, A. (2016). Neural Machine Translation of Rare Words with Subword Units (BPE). *ACL*.
- Mikolov, T. et al. (2013). Distributed Representations of Words and Phrases and their Compositionality. *NeurIPS*.
- Reimers, N. & Gurevych, I. (2019). Sentence-BERT. *EMNLP*.
- Nadeau, C. & Bengio, Y. (2003). Inference for the Generalization Error. *Machine Learning*, 52.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12. Lemaître, G. et al. (2017). Imbalanced-learn. *JMLR*, 18.
