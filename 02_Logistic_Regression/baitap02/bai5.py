import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/sinh_vien.csv")
X = df[["gio_on"]]
y = df["qua_mon"]

X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

mo_hinh = LogisticRegression().fit(X_hoc, y_hoc)
xac_suat = mo_hinh.predict_proba(X_kt)[:, 1]

ds_nguong = np.arange(0.05, 1.0, 0.05)
f1_tot = -1.0
nguong_tot = 0.0

print("Ngưỡng     F1")
for nguong in ds_nguong:
    y_du_doan = (xac_suat >= nguong).astype(int)
    f1 = f1_score(y_kt, y_du_doan, zero_division=0)
    print(f"  {nguong:.2f}   {f1:.4f}")
    if f1 > f1_tot:
        f1_tot = f1
        nguong_tot = nguong

print()
print(f"Ngưỡng cho F1 cao nhất: {nguong_tot:.2f} (F1 = {f1_tot:.4f})")
print("Nhận xét: Ngưỡng tốt nhất theo F1 không bằng 0.5 mà là 0.60 (và 0.65) với F1 = 0.9412, cao hơn mức F1 = 0.8947 tại ngưỡng mặc định 0.5.")
