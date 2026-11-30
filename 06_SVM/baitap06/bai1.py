import numpy as np

w1 = -0.831
w2 = -0.355
b = 4.820

mau_so = np.sqrt(w1 ** 2 + w2 ** 2)
do_rong_le = 2.0 / mau_so

ds_diem = [
    ("Điểm (3, 3)", 3.0, 3.0),
    ("Điểm (5, 4.5)", 5.0, 4.5),
    ("Vectơ hỗ trợ 1 (5.20, 4.22)", 5.20, 4.22),
    ("Vectơ hỗ trợ 2 (2.88, 4.02)", 2.88, 4.02),
    ("Vectơ hỗ trợ 3 (3.59, 2.36)", 3.59, 2.36),
]

for ten, x1, x2 in ds_diem:
    gia_tri_f = w1 * x1 + w2 * x2 + b
    khoang_cach = abs(gia_tri_f) / mau_so
    print(f"{ten:28s}: f(x) = {gia_tri_f:+.3f}, khoảng cách = {khoang_cach:.4f}")

print()
print(f"Độ rộng lề = {do_rong_le:.4f}, một nửa độ rộng lề = {do_rong_le / 2:.4f}")
print("Giải thích: Khoảng cách của cả ba vectơ hỗ trợ tới đường ranh giới đều xấp xỉ 1.1067, bằng đúng một nửa độ rộng lề (2.2134 / 2). Vì các vectơ hỗ trợ nằm đúng trên hai mép lề f(x) = 1 và f(x) = -1, nên khoảng cách từ chúng tới đường ranh giới f(x) = 0 bằng |+-1| / sqrt(w1^2 + w2^2), tức đúng bằng một nửa công thức độ rộng lề 2 / sqrt(w1^2 + w2^2).")
