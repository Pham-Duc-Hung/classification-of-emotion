"""
Phân tích cảm xúc IMDB
Tiền xử lý dữ liệu với Biểu thức chính quy (Regex) - Hàm clean_text
"""

import os
import re
from load_data import DATA_DIR


def clean_text(text: str) -> str:
    """
    Làm sạch văn bản đầu vào trước khi trích xuất đặc trưng.
    Hàm này được thiết kế để truyền vào CountVectorizer hoặc TfidfVectorizer
    qua tham số `preprocessor=clean_text`.
    
    Các bước xử lý:
      1. Chuyển văn bản về chữ thường (lowercase)
      2. Loại bỏ các thẻ HTML (ví dụ: <br />, <b>, <p>...)
      3. Loại bỏ URLs nếu có
      4. Loại bỏ các ký tự đặc biệt, dấu câu, giữ lại các chữ cái tiếng Anh và khoảng trắng
      5. Chuẩn hóa khoảng trắng (loại bỏ nhiều dấu cách liên tiếp và khoảng trắng ở 2 đầu)
    """
    if not isinstance(text, str):
        return ""

    # 1. Chuyển thành chữ thường
    text = text.lower()

    # 2. Xóa các thẻ HTML (rất phổ biến trong tập IMDB, ví dụ: <br />, <a href=...>)
    text = re.sub(r'<[^>]+>', ' ', text)

    # 3. Xóa đường dẫn URL (nếu có)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)

    # 4. Loại bỏ các ký tự không phải chữ cái a-z (dấu câu, ký hiệu đặc biệt, chữ số)
    # Lưu ý: Giữ lại ký tự khoảng trắng
    text = re.sub(r'[^a-z\s]', ' ', text)

    # 5. Loại bỏ khoảng trắng thừa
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
