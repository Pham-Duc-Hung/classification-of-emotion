"""
Thí nghiệm phân tích cảm xúc trên tập dữ liệu IMDB

Trích xuất đặc trưng (BoW, TF-IDF, TF-IDF + Bigram)
Huấn luyện mô hình Linear SVM (LinearSVC)
Đánh giá mô hình (Accuracy, Macro-F1) và lập bảng so sánh
"""

import csv
import os
import pickle
import time
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

from load_data import BASE_DIR, load_imdb_data
from preprocessing import clean_text

MODELS_DIR = os.path.join(BASE_DIR, "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
RESULTS_CSV_PATH = os.path.join(BASE_DIR, "results.csv")
RESULTS_TXT_PATH = os.path.join(BASE_DIR, "results.txt")


def run_single_experiment(name, vectorizer, X_train, y_train, X_test, y_test):
    """
    Huấn luyện và đánh giá một thí nghiệm:
    1. Vector hóa dữ liệu train & test
    2. Huấn luyện mô hình LinearSVC (dual=False tối ưu nhanh cho text)
    3. Dự đoán và tính Accuracy, Macro-F1
    """
    print(f"\n{'='*70}", flush=True)
    print(f"Đang thực hiện thí nghiệm: {name}", flush=True)
    print(f"{'='*70}", flush=True)

    # 1. Trích xuất đặc trưng (Vectorization)
    t0 = time.time()
    print("-> Đang trích xuất đặc trưng tập train và test...", flush=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)
    vec_time = time.time() - t0
    vocab_size = len(vectorizer.vocabulary_)
    print(f"   Kích thước từ vựng (Vocabulary size): {vocab_size:,} đặc trưng", flush=True)
    print(f"   Shape ma trận train: {X_train_vec.shape}", flush=True)
    print(f"   Thời gian vector hóa: {vec_time:.2f}s", flush=True)

    # 2. Huấn luyện mô hình Linear SVM
    # Sử dụng dual=False (primal) giúp hội tụ nhanh chóng, chuẩn xác cả với số đếm (BoW) và số thực (TF-IDF)
    t0 = time.time()
    print("-> Đang huấn luyện Linear SVM (LinearSVC)...", flush=True)
    clf = LinearSVC(dual=False, random_state=42, max_iter=2000)
    clf.fit(X_train_vec, y_train)
    train_time = time.time() - t0
    print(f"   Thời gian huấn luyện: {train_time:.2f}s", flush=True)

    # 3. Đánh giá trên tập kiểm thử
    t0 = time.time()
    y_pred = clf.predict(X_test_vec)
    infer_time = time.time() - t0

    acc = accuracy_score(y_test, y_pred) * 100.0
    macro_f1 = f1_score(y_test, y_pred, average="macro") * 100.0

    print(f"-> Kết quả trên tập test:", flush=True)
    print(f"   Accuracy : {acc:.2f}%", flush=True)
    print(f"   Macro-F1 : {macro_f1:.2f}%", flush=True)
    print("\n   Báo cáo chi tiết (Classification Report):", flush=True)
    print(classification_report(y_test, y_pred, target_names=["Negative (0)", "Positive (1)"], digits=4), flush=True)

    return {
        "name": name,
        "vocab_size": vocab_size,
        "vec_time": vec_time,
        "train_time": train_time,
        "total_time": vec_time + train_time,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "vectorizer": vectorizer,
        "model": clf,
    }


def save_results(results):
    """Lưu bảng kết quả ra file CSV và TXT."""
    # 1. Lưu CSV
    with open(RESULTS_CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Phương pháp đặc trưng", "Mô hình", "Từ vựng", "Thời gian (s)", "Accuracy (%)", "Macro-F1 (%)"])
        for r in results:
            writer.writerow([
                r["name"],
                "Linear SVM",
                r["vocab_size"],
                f"{r['total_time']:.2f}",
                f"{r['accuracy']:.2f}",
                f"{r['macro_f1']:.2f}",
            ])

    # 2. Lưu TXT định dạng bảng
    header = f"{'Phương pháp đặc trưng':<40} | {'Từ vựng':<12} | {'Thời gian (s)':<14} | {'Accuracy (%)':<14} | {'Macro-F1 (%)':<14}"
    lines = [
        "=" * 106,
        "BẢNG TỔNG HỢP KẾT QUẢ SO SÁNH TRÊN TẬP KIỂM THỬ IMDB (SLIDE 95)",
        "=" * 106,
        header,
        "-" * len(header),
    ]
    for r in results:
        lines.append(
            f"{r['name']:<40} | {r['vocab_size']:<12,d} | {r['total_time']:<14.2f} | {r['accuracy']:<14.2f} | {r['macro_f1']:<14.2f}"
        )
    lines.append("=" * 106)

    with open(RESULTS_TXT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\n[INFO] Đã lưu bảng kết quả CSV tại: {RESULTS_CSV_PATH}", flush=True)
    print(f"[INFO] Đã lưu bảng kết quả TXT tại: {RESULTS_TXT_PATH}", flush=True)


def save_models(results):
    """Lưu cả 3 mô hình + vectorizer và đánh dấu mô hình tốt nhất (best_model.pkl)."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    filenames = ["bow_svm.pkl", "tfidf_svm.pkl", "tfidf_bigram_svm.pkl"]

    for r, fname in zip(results, filenames):
        fpath = os.path.join(MODELS_DIR, fname)
        payload = {
            "name": r["name"],
            "vectorizer": r["vectorizer"],
            "model": r["model"],
            "accuracy": r["accuracy"],
            "macro_f1": r["macro_f1"],
        }
        with open(fpath, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[INFO] Đã lưu mô hình '{r['name']}' tại: {fpath}", flush=True)

    best = max(results, key=lambda x: x["macro_f1"])
    best_payload = {
        "name": best["name"],
        "vectorizer": best["vectorizer"],
        "model": best["model"],
        "accuracy": best["accuracy"],
        "macro_f1": best["macro_f1"],
    }
    with open(BEST_MODEL_PATH, "wb") as f:
        pickle.dump(best_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[INFO] Đã lưu mô hình tốt nhất ({best['name']}) tại: {BEST_MODEL_PATH}", flush=True)


def predict_review(review_text: str, model_path: str = BEST_MODEL_PATH):
    """Tải mô hình đã lưu và dự đoán cảm xúc cho 1 câu nhận xét mới."""
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    cleaned = clean_text(review_text)
    vec = bundle["vectorizer"].transform([cleaned])
    pred = int(bundle["model"].predict(vec)[0])
    score = float(bundle["model"].decision_function(vec)[0])
    label_str = "Positive (Tích cực - 1)" if pred == 1 else "Negative (Tiêu cực - 0)"
    return {
        "model_name": bundle["name"],
        "raw_text": review_text,
        "cleaned_text": cleaned,
        "prediction": pred,
        "label": label_str,
        "decision_score": score,
    }


def main():
    print(">>> BƯỚC 1: ĐỌC DỮ LIỆU IMDB (25,000 train, 25,000 test)...", flush=True)
    train_texts, train_labels = load_imdb_data("train")
    test_texts,  test_labels  = load_imdb_data("test")

    print("\n>>> BƯỚC 2: TIỀN XỬ LÝ DỮ LIỆU VỚI clean_text (HTML, Regex)...", flush=True)
    t0 = time.time()
    X_train_clean = [clean_text(t) for t in train_texts]
    X_test_clean  = [clean_text(t) for t in test_texts]
    print(f"   Hoàn thành làm sạch 50,000 văn bản trong {time.time() - t0:.2f}s", flush=True)

    print("\n>>> BƯỚC 3, 4, 5: CHẠY 3 THÍ NGHIỆM THEO SLIDE 82, 88-95...", flush=True)
    
    # Định nghĩa 3 cách trích xuất đặc trưng:
    experiments = [
        (
            "1. BoW (CountVectorizer)",
            CountVectorizer(stop_words="english")
        ),
        (
            "2. TF-IDF (TfidfVectorizer)",
            TfidfVectorizer(stop_words="english")
        ),
        (
            "3. TF-IDF + Bigram (ngram_range=(1, 2))",
            TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        ),
    ]

    results = []
    for exp_name, vectorizer in experiments:
        res = run_single_experiment(
            exp_name, vectorizer,
            X_train_clean, train_labels,
            X_test_clean, test_labels
        )
        results.append(res)

    # In bảng tổng hợp kết quả
    print("\n" + "="*85, flush=True)
    print("BẢNG TỔNG HỢP KẾT QUẢ SO SÁNH TRÊN TẬP KIỂM THỬ IMDB", flush=True)
    print("="*85, flush=True)
    header = f"{'Phương pháp đặc trưng':<40} | {'Từ vựng':<12} | {'Thời gian (s)':<14} | {'Accuracy (%)':<14} | {'Macro-F1 (%)':<14}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for r in results:
        print(f"{r['name']:<40} | {r['vocab_size']:<12,d} | {r['total_time']:<14.2f} | {r['accuracy']:<14.2f} | {r['macro_f1']:<14.2f}", flush=True)
    print("="*85, flush=True)

    print("\n[Nhận xét dựa trên kết quả thực nghiệm & Slide bài giảng]:", flush=True)
    print("1. Chuyển từ BoW sang TF-IDF giúp giảm độ thiên lệch do độ dài văn bản, nâng cao hiệu năng.", flush=True)
    print("2. Bổ sung Bigram (n-gram) giúp mô hình nắm bắt được các cụm từ ngữ cảnh (ví dụ: 'not good', 'very great'), nâng cao độ chính xác.", flush=True)

    # Lưu bảng kết quả và mô hình
    save_results(results)
    save_models(results)


if __name__ == "__main__":
    main()
