# Phân loại văn bản & Phân tích cảm xúc trên tập dữ liệu IMDB (HW03)

Dự án cài đặt hoàn chỉnh **Bài tập HW03** thuộc **Phần 4. Case study: các bài toán phân loại văn bản** (`5. NLP_Classification.pptx`, Slide 72–97), gồm:
1. **Bài tập thực hành Biểu thức chính quy (Regex)** (`bt12.py`, Slide 87).
2. **Pipeline hoàn chỉnh cho bài toán Phân tích cảm xúc (Sentiment Analysis)** trên bộ dữ liệu đánh giá phim **IMDB** (50.000 bình luận, phân loại nhị phân `Positive = 1` / `Negative = 0`), đi từ đọc dữ liệu → tiền xử lý → trích xuất đặc trưng → huấn luyện Linear SVM → đánh giá so sánh → lưu mô hình và dự đoán câu mới.

---

## Cấu trúc dự án

```text
classification-of-emotions/
├── bt12.py              # Bài tập HW03 (Bài 1 & 2 - Slide 87): trích xuất số và email bằng Regex
├── load_data.py         # Bước 1: Đọc 50.000 file review từ aclImdb/ và tự động cache bằng pickle
├── preprocessing.py     # Bước 2: Hàm clean_text() làm sạch văn bản bằng Regex
├── experiments.py       # Bước 3–5: Vector hóa (BoW, TF-IDF, TF-IDF + Bigram), train LinearSVC, đánh giá & lưu model
├── predict.py           # Bước 6 (Mở rộng): Nạp model đã lưu để dự đoán nhanh câu review mới
├── results.csv          # Bảng kết quả tổng hợp (CSV)
├── results.txt          # Bảng kết quả tổng hợp (TXT)
└── .gitignore           # Bỏ qua dữ liệu thô aclImdb/, file nén và các file .pkl nặng
```

---

## Phần 1: Bài tập Regex cơ bản (`bt12.py` — Slide 87)

Trước khi xử lý tập dữ liệu IMDB, `bt12.py` giải 2 bài tập làm quen với module `re` trong Python:

1. **Bài 1 — Trích xuất toàn bộ các số trong chuỗi**:
   * Đầu vào: `'My 2 favourite numbers are 8 and 25. My mobile is 0912203062'`
   * Biểu thức sử dụng: `re.findall(r'\d+', s)` (khớp một hoặc nhiều chữ số liên tiếp).
   * Kết quả: `['2', '8', '25', '0912203062']`.

2. **Bài 2 — Trích xuất toàn bộ địa chỉ email trong chuỗi**:
   * Đầu vào:
     ```text
     Hello from shubhamg199630@gmail.com to priya@yahoo.com
          about the meeting @2PM
     ```
   * Biểu thức sử dụng: `r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'` (khớp phần tên người dùng + `@` + tên miền có dấu `.`, nên bỏ qua `@2PM`).
   * Kết quả: `['shubhamg199630@gmail.com', 'priya@yahoo.com']`.

---

## Phần 2: Phân tích cảm xúc trên tập dữ liệu IMDB (Slide 80–95)

Mục tiêu của bài toán là nhận đầu vào là một đoạn nhận xét phim bằng tiếng Anh và phân loại thành:
* **`1` (Positive)**: Nhận xét tích cực.
* **`0` (Negative)**: Nhận xét tiêu cực.

Quy trình thực hiện gồm **5 bước chính** (cộng thêm bước **dự đoán thực tế** sau khi lưu mô hình):

### Bước 1: Đọc & Cache dữ liệu (`load_data.py`)

* **Dữ liệu đầu vào**: Bộ dữ liệu Stanford IMDB (`aclImdb_v1.tar.gz` sau khi giải nén thành thư mục `aclImdb/`) gồm **50.000 file `.txt` riêng lẻ**:
  * Tập huấn luyện (`aclImdb/train/`): **25.000 mẫu** (`pos/`: 12.500 file, `neg/`: 12.500 file).
  * Tập kiểm thử (`aclImdb/test/`): **25.000 mẫu** (`pos/`: 12.500 file, `neg/`: 12.500 file).
  * Hai tập đều **cân bằng tuyệt đối 50% / 50%** giữa hai lớp.
* **Cách hoạt động của `load_imdb_data(split, data_dir, use_cache=True)`**:
  1. Hàm duyệt lần lượt hai thư mục con `pos` (gán nhãn `1`) và `neg` (gán nhãn `0`) trong `aclImdb/<split>/`.
  2. Mở từng file `.txt` (encoding `utf-8`), đọc nội dung đưa vào danh sách `texts` và thêm nhãn tương ứng vào danh sách `labels`.
  3. **Tối ưu tốc độ với cache (`pickle`)**: Do việc mở/đọc/đóng 50.000 file nhỏ lẻ trên Windows rất tốn thời gian I/O, lần chạy đầu tiên sẽ lưu gộp `(texts, labels)` thành 2 file `imdb_train.pkl` và `imdb_test.pkl`. Từ lần thứ 2 trở đi, chương trình đọc thẳng từ cache và chỉ mất **~0.60 giây** cho toàn bộ 50.000 mẫu.
* **Đầu ra**: Cặp `(train_texts, train_labels)` và `(test_texts, test_labels)` sẵn sàng đưa vào bước tiền xử lý.

---

### Bước 2: Tiền xử lý văn bản (`preprocessing.py`)

Các bài review thu thập từ web chứa rất nhiều nhiễu (thẻ HTML `<br />`, viết hoa/thường lẫn lộn, dấu câu, URL, chữ số điểm số như `10/10`, khoảng trắng thừa). Hàm `clean_text(text)` xử lý tuần tự mỗi văn bản qua **5 bước**:

1. **Chuyển về chữ thường** (`text.lower()`): Để `"Good"`, `"GOOD"` và `"good"` được xem là cùng một từ.
2. **Xóa thẻ HTML** (`re.sub(r'<[^>]+>', ' ', text)`): Loại bỏ toàn bộ thẻ như `<br />`, `<b>`, `<a href=...>`.
3. **Xóa đường dẫn URL** (`re.sub(r'https?://\S+|www\.\S+', ' ', text)`): Loại bỏ link web nếu có.
4. **Chỉ giữ chữ cái tiếng Anh và khoảng trắng** (`re.sub(r'[^a-z\s]', ' ', text)`): Loại bỏ dấu câu, chữ số, ký tự đặc biệt và thay bằng dấu cách để không làm dính từ.
5. **Chuẩn hóa khoảng trắng** (`re.sub(r'\s+', ' ', text).strip()`): Gộp nhiều khoảng trắng liên tiếp thành 1 khoảng trắng và cắt khoảng trắng thừa ở 2 đầu.

**Ví dụ minh họa thực tế:**
* **Trước khi làm sạch**:
  > `I loved this movie!!! <br /><br /> The plot was amazing, and actors' performance was 10/10. Check: http://example.com/review`
* **Sau `clean_text`**:
  > `i loved this movie the plot was amazing and actors performance was check`

Khi chạy trên toàn bộ **50.000 văn bản** (`25,000 train + 25,000 test`) trong `experiments.py`, bước làm sạch này hoàn thành trong **5.86 giây**.

---

### Bước 3: Trích xuất đặc trưng / Vector hóa (`experiments.py`)

Các thuật toán học máy không xử lý trực tiếp chuỗi chữ mà cần biểu diễn dưới dạng **ma trận số**. Trong `experiments.py`, cả 3 thí nghiệm đều dùng tham số `stop_words="english"` để loại bỏ các từ dừng tiếng Anh ít mang nghĩa phân loại (như `"the"`, `"is"`, `"a"`, `"an"`, `"in"`, `"of"`...).

> **Nguyên tắc chống rò rỉ dữ liệu (Data Leakage):**
> Bộ vector hóa chỉ gọi `fit_transform(X_train)` để học từ vựng (và trọng số IDF) trên **tập `train`**, sau đó dùng `transform(X_test)` để biến đổi **tập `test`** theo đúng không gian đặc trưng đã học.

Ba cách biểu diễn đặc trưng được thử nghiệm lần lượt:

1. **Thí nghiệm 1 — Bag of Words (`CountVectorizer(stop_words="english")`)**:
   * Xây dựng từ điển gồm toàn bộ từ đơn (unigram) xuất hiện trong tập huấn luyện: **72.857 từ**.
   * Biến mỗi văn bản thành vector đếm số lần xuất hiện của từng từ (ma trận thưa kích thước `25,000 × 72,857`).
   * *Hạn chế*: Văn bản càng dài thì số đếm càng lớn, dễ gây thiên lệch; mọi từ xuất hiện nhiều đều có giá trị lớn dù không đặc trưng cho cảm xúc.
   * *Thời gian vector hóa*: **9.12s**.

2. **Thí nghiệm 2 — TF-IDF (`TfidfVectorizer(stop_words="english")`)**:
   * Giữ nguyên bộ từ vựng **72.857 từ** (ma trận `25,000 × 72,857`).
   * Thay số đếm thô bằng trọng số $\text{TF-IDF} = \text{TF} \times \text{IDF}$ và chuẩn hóa độ dài vector (L2 norm): từ xuất hiện nhiều trong một review cụ thể nhưng hiếm trong toàn bộ tập dữ liệu sẽ có trọng số cao hơn.
   * Khắc phục được nhược điểm thiên lệch theo độ dài của BoW.
   * *Thời gian vector hóa*: **7.93s**.

3. **Thí nghiệm 3 — TF-IDF + Bigram (`TfidfVectorizer(stop_words="english", ngram_range=(1, 2))`)**:
   * Ngoài từ đơn (1-gram), trích xuất thêm mọi **cặp 2 từ liên tiếp (2-gram / bigram)**.
   * Giúp mô hình phân biệt được ngữ cảnh phủ định hoặc nhấn mạnh mà từ đơn không thể hiện được (ví dụ: `"not good"`, `"very great"`, `"waste time"`).
   * Kích thước từ vựng tăng lên **1.751.018 đặc trưng** (ma trận `25,000 × 1,751,018`).
   * *Thời gian vector hóa*: **23.05s**.

---

### Bước 4: Huấn luyện mô hình Linear SVM (`experiments.py`)

* Vì ma trận đặc trưng văn bản có **số chiều rất lớn** (từ 72.857 đến 1.751.018 chiều) và **rất thưa** (đa số phần tử bằng 0), bài toán sử dụng bộ phân loại tuyến tính **Linear SVM (`LinearSVC`)**:
  ```python
  clf = LinearSVC(dual=False, random_state=42, max_iter=2000)
  ```
* Tham số `dual=False` giải bài toán gốc (primal problem), giúp tối ưu và hội tụ nhanh khi số lượng mẫu và số chiều lớn, hoạt động ổn định cho cả dữ liệu đếm (BoW) lẫn số thực chuẩn hóa (TF-IDF).
* **So sánh thời gian huấn luyện**:
  * **BoW**: **45.54s** — chậm nhất vì các vector đếm thô chưa chuẩn hóa biên độ khiến thuật toán tối ưu cần nhiều vòng lặp hơn.
  * **TF-IDF**: **0.77s** — nhanh gấp ~59 lần so với BoW nhờ các vector đã được chuẩn hóa.
  * **TF-IDF + Bigram**: **6.28s** — dù số chiều tăng gấp ~24 lần nhưng vẫn hội tụ rất nhanh.

---

### Bước 5: Đánh giá kết quả trên tập kiểm thử & Lưu mô hình (`experiments.py`)

Cả 3 mô hình được đánh giá trên cùng **25.000 mẫu của tập `test`** (`12,500 Negative` + `12,500 Positive`) theo **Accuracy**, **Macro-F1** và báo cáo chi tiết từng lớp (`classification_report`).

#### Bảng tổng hợp so sánh (điền vào Slide 95)

| Phương pháp đặc trưng | Mô hình | Số chiều từ vựng | Thời gian vector hóa | Thời gian huấn luyện | Tổng thời gian | Accuracy (%) | Macro-F1 (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. BoW (`CountVectorizer`)** | Linear SVM | 72,857 | 9.12s | 45.54s | **54.67s** | **83.39%** | **83.39%** |
| **2. TF-IDF (`TfidfVectorizer`)** | Linear SVM | 72,857 | 7.93s | 0.77s | **8.70s** | **86.60%** | **86.60%** |
| **3. TF-IDF + Bigram (`ngram_range=(1, 2)`)** | Linear SVM | 1,751,018 | 23.05s | 6.28s | **29.33s** | **88.74%** | **88.74%** |

#### Chi tiết từng lớp trên tập kiểm thử (25.000 mẫu)

1. **BoW (`CountVectorizer`)**:
   * `Negative (0)`: Precision = `0.8274`, Recall = `0.8439`, F1-score = `0.8356` (`12,500` mẫu)
   * `Positive (1)`: Precision = `0.8407`, Recall = `0.8239`, F1-score = `0.8322` (`12,500` mẫu)
2. **TF-IDF (`TfidfVectorizer`)**:
   * `Negative (0)`: Precision = `0.8567`, Recall = `0.8790`, F1-score = `0.8677` (`12,500` mẫu)
   * `Positive (1)`: Precision = `0.8758`, Recall = `0.8530`, F1-score = `0.8642` (`12,500` mẫu)
3. **TF-IDF + Bigram (`ngram_range=(1, 2)`)**:
   * `Negative (0)`: Precision = `0.8870`, Recall = `0.8878`, F1-score = `0.8874` (`12,500` mẫu)
   * `Positive (1)`: Precision = `0.8877`, Recall = `0.8869`, F1-score = `0.8873` (`12,500` mẫu)

#### Kết luận rút ra từ thực nghiệm
* **TF-IDF vượt trội BoW**: Chuyển từ đếm tần suất thô sang TF-IDF giúp **tăng +3.21% Accuracy** (từ `83.39%` lên `86.60%`) và **giảm tổng thời gian chạy hơn 6 lần** (từ `54.67s` xuống `8.70s`).
* **Bigram cải thiện ngữ cảnh**: Bổ sung cụm 2 từ liên tiếp giúp mô hình tăng thêm **+2.14% Accuracy** (lên **`88.74%`**), đồng thời cân bằng độ chính xác ở cả hai lớp `Positive` và `Negative` (~`0.887`).
* **Sản phẩm sinh ra sau khi chạy `experiments.py`**:
  * Bảng kết quả lưu tại `results.csv` và `results.txt`.
  * Toàn bộ cặp `(vectorizer, model)` được đóng gói bằng `pickle` vào `models/bow_svm.pkl`, `models/tfidf_svm.pkl`, `models/tfidf_bigram_svm.pkl` và mô hình tốt nhất tại `models/best_model.pkl`.

---

### Bước 6: Dự đoán câu review mới không cần train lại (`predict.py`)

`predict.py` nạp trực tiếp `models/best_model.pkl` (mô hình TF-IDF + Bigram đạt `88.74%`), đưa câu nhận xét mới qua đúng pipeline `clean_text` → `vectorizer.transform` → `model.predict` và `decision_function`:
* Giá trị `margin > 0` → **Positive (Tích cực - 1)**
* Giá trị `margin < 0` → **Negative (Tiêu cực - 0)**

**Kết quả chạy thử thực tế:**
* Câu nhập vào: `"This movie was not good at all, very boring!"`
* Sau `clean_text`: `"this movie was not good at all very boring"`
* Dự đoán: **`Negative (Tiêu cực - 0)`** (`margin = -0.8026`)

---

## Hướng dẫn cài đặt & chạy lại

### Yêu cầu
* Python 3.x và `scikit-learn`:
  ```powershell
  pip install scikit-learn
  ```
* Tải dữ liệu IMDB tại `http://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz` và giải nén thành thư mục `aclImdb/` đặt cùng cấp với các file `.py`.

### Các lệnh chạy
```powershell
# 1. Chạy 2 bài tập Regex (Slide 87)
python bt12.py

# 2. Đọc dữ liệu và tạo cache .pkl cho các lần chạy sau
python load_data.py

# 3. Kiểm tra hàm làm sạch văn bản clean_text
python preprocessing.py

# 4. Chạy cả 3 thí nghiệm, xuất results.csv / results.txt và lưu models/
python experiments.py

# 5. Dự đoán cảm xúc cho câu review mới (nhập tương tác)
python predict.py

# Hoặc truyền trực tiếp câu review qua tham số dòng lệnh:
python predict.py "This movie was not good at all, very boring!"
```
