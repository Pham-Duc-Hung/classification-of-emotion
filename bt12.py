"""
Trích xuất thông tin bằng Biểu thức chính quy (Regex)
"""

import re


def solve_hw03_exercise_1():
    s = 'My 2 favourite numbers are 8 and 25. My mobile is 0912203062'
    # Pattern \d+ khớp với một hoặc nhiều chữ số liên tiếp
    numbers = re.findall(r'\d+', s)
    return s, numbers


def solve_hw03_exercise_2():
    s = '''Hello from shubhamg199630@gmail.com to priya@yahoo.com about the meeting @2PM'''
    # Pattern tìm các địa chỉ email hợp lệ
    email_pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
    emails = re.findall(email_pattern, s)
    return s, emails


if __name__ == "__main__":
    print("=" * 65)
    print("KẾT QUẢ BÀI TẬP HW03")
    print("=" * 65)

    # Bài 1
    s1, nums = solve_hw03_exercise_1()
    print("\n[Bài 1]")
    print("Chuỗi đầu vào:", s1)
    print("Các số trích xuất được:", nums)

    # Bài 2
    s2, emails = solve_hw03_exercise_2()
    print("\n[Bài 2]")
    print("Chuỗi đầu vào:\n" + s2)
    print("Các email trích xuất được:", emails)
