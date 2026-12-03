"""
Phân tích cảm xúc IMDB
Đọc dữ liệu từ thư mục đã giải nén

"""

import os
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "aclImdb")


def load_imdb_data(split: str = "train", data_dir: str = DATA_DIR, use_cache: bool = True):
    assert split in ("train", "test"), "split phải là 'train' hoặc 'test'"

    cache_path = os.path.join(BASE_DIR, f"imdb_{split}.pkl")
    if use_cache and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            texts, labels = pickle.load(f)
        print(f"[INFO] Đã đọc {len(texts):,} mẫu từ cache '{split}'  "
              f"(pos={labels.count(1):,}, neg={labels.count(0):,})")
        return texts, labels

    texts, labels = [], []
    split_dir = os.path.join(data_dir, split)

    for label_name, label_value in [("pos", 1), ("neg", 0)]:
        folder = os.path.join(split_dir, label_name)
        for fname in sorted(os.listdir(folder)):
            if not fname.endswith(".txt"):
                continue
            fpath = os.path.join(folder, fname)
            with open(fpath, encoding="utf-8") as f:
                texts.append(f.read())
            labels.append(label_value)

    if use_cache:
        with open(cache_path, "wb") as f:
            pickle.dump((texts, labels), f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[INFO] Đã lưu cache tại {cache_path}")

    print(f"[INFO] Đã đọc {len(texts):,} mẫu từ tập '{split}'  "
          f"(pos={labels.count(1):,}, neg={labels.count(0):,})")
    return texts, labels


if __name__ == "__main__":
    # Đọc dữ liệu từ thư mục aclImdb đã giải nén sẵn
    train_texts, train_labels = load_imdb_data("train")
    test_texts,  test_labels  = load_imdb_data("test")

    # Xem thử 1 mẫu
    print("\n--- Ví dụ nhận xét tích cực ---")
    idx = train_labels.index(1)
    print(train_texts[idx][:300], "...")

    print("\n--- Ví dụ nhận xét tiêu cực ---")
    idx = train_labels.index(0)
    print(train_texts[idx][:300], "...")
