"""
Phân tích cảm xúc IMDB
Tiền xử lý dữ liệu với Biểu thức chính quy (Regex) - Hàm clean_text
"""

import os
import re
from load_data import DATA_DIR


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    # Chuyển thành chữ thường
    text = text.lower()

    # Xóa các thẻ HTML
    text = re.sub(r'<[^>]+>', ' ', text)

    # Xóa đường dẫn URL (nếu có)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)

    # Loại bỏ các ký tự không phải chữ cái a-z (dấu câu, ký hiệu đặc biệt, chữ số)
    text = re.sub(r'[^a-z\s]', ' ', text)

    # Loại bỏ khoảng trắng thừa
    text = re.sub(r'\s+', ' ', text).strip()

    return text


if __name__ == "__main__":
    sample_file_path = os.path.join(DATA_DIR, "train", "pos", "10000_8.txt")
    if os.path.exists(sample_file_path):
        with open(sample_file_path, "r", encoding="utf-8") as f:
            raw_review = f.read()
        print("Văn bản gốc (đoạn đầu):")
        print(raw_review[:250], "...\n")
        cleaned_review = clean_text(raw_review)
        print("Sau khi làm sạch (đoạn đầu):")
        print(cleaned_review[:250], "...\n")
        print(f"-> Thẻ HTML '<br />' còn xuất hiện không? {'<br' in cleaned_review}")
    else:
        print(f"Không tìm thấy file {sample_file_path}")
