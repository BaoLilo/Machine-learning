import numpy as np

w1 = -0.831
w2 = -0.355
b = 4.820

diem = np.array([[3.0, 3.0], [5.0, 4.5], [5.20, 4.22], [2.88, 4.02], [3.59, 2.36]])
mau_so = np.sqrt(w1**2 + w2**2)

for x1, x2 in diem:
    f_x = w1*x1 + w2*x2 + b
    kc = np.abs(f_x) / mau_so
    print(f"Diem ({x1}, {x2}): f(x) = {f_x:.3f}, khoang cach = {kc:.4f}")