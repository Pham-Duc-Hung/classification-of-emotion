"""
Dự đoán cảm xúc cho câu review phim mới bằng mô hình đã huấn luyện (không cần train lại).
Cách dùng:
  - Chạy trực tiếp để nhập câu review từ bàn phím:
      python predict.py
  - Hoặc truyền câu review qua dòng lệnh:
      python predict.py "This movie was not good at all, very boring!"
"""

import os
import sys
from experiments import BEST_MODEL_PATH, predict_review


def main():
    if not os.path.exists(BEST_MODEL_PATH):
        print(f"[LỖI] Chưa tìm thấy mô hình tại: {BEST_MODEL_PATH}")
        print("Hãy chạy 'python experiments.py' một lần trước để huấn luyện và lưu mô hình.")
        return

    # Nếu truyền câu review qua tham số dòng lệnh
    if len(sys.argv) > 1:
        review = " ".join(sys.argv[1:])
        res = predict_review(review)
        print(f"\nMô hình sử dụng : {res['model_name']}")
        print(f"Câu review      : {res['raw_text']}")
        print(f"Sau clean_text  : {res['cleaned_text']}")
        print(f"Dự đoán         : {res['label']} (margin = {res['decision_score']:+.4f})")
        return

    print("Nhập câu review tiếng Anh để dự đoán")
    while True:
        try:
            user_input = input("\nNhập review > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nThoát.")
            break
        if not user_input or user_input.lower() in ("q", "quit", "exit"):
            print("Đã thoát.")
            break
        res = predict_review(user_input)
        print(f"-> Sau làm sạch: {res['cleaned_text']}")
        print(f"-> Dự đoán     : {res['label']} (margin = {res['decision_score']:+.4f})")


if __name__ == "__main__":
    main()
