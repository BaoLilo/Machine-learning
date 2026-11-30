import numpy as np

def relu(z):
    return np.maximum(0, z)

ds_x = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
], dtype=float)

print("x1 x2 | h1 h2 | y")
for x1, x2 in ds_x:
    h1 = relu(x1 - x2)
    h2 = relu(x2 - x1)
    y = h1 + h2
    print(f"{int(x1):2d} {int(x2):2d} | {int(h1):2d} {int(h2):2d} | {int(y)}")

print()
print("Giải thích: Khi x1 và x2 giống nhau ((0, 0) hoặc (1, 1)) thì x1 - x2 = 0 và x2 - x1 = 0 nên h1 = 0, h2 = 0 và y = 0. Khi (x1, x2) = (1, 0) thì h1 = max(0, 1) = 1 và h2 = max(0, -1) = 0 nên y = 1. Khi (x1, x2) = (0, 1) thì h1 = 0 và h2 = 1 nên y = 1. Nói cách khác, h1 + h2 chính là |x1 - x2|, khớp đúng bảng chân trị của phép toán XOR.")
