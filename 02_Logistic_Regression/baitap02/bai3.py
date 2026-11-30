import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("data/sinh_vien.csv")
X = df[["gio_on"]]
y = df["qua_mon"]

mo_hinh = LogisticRegression()
mo_hinh.fit(X, y)

w = float(mo_hinh.coef_[0][0])
b = float(mo_hinh.intercept_[0])

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def du_doan(gio):
    z = w * gio + b
    xac_suat = sigmoid(z)
    nhan = 1 if xac_suat >= 0.5 else 0
    print(f"Giờ ôn: {gio:5.2f} -> z = {z:7.4f}, xác suất = {xac_suat:.4f}, nhãn = {nhan}")

for gio in [3, 8, 12.89, 18, 26]:
    du_doan(gio)

print()
print("Giải thích: Với 12.89 giờ ôn, giá trị z = w * 12.89 + b xấp xỉ bằng 0 (-0.0015). Vì sigmoid(0) = 1 / (1 + e^0) = 0.5, nên xác suất qua môn tại mốc 12.89 giờ ra gần đúng 0.5 (0.4996).")
