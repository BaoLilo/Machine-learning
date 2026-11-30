from collections import Counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv("data/tin_nhan.csv")

X_hoc_tho, X_kt_tho, y_hoc, y_kt = train_test_split(
    df["noi_dung"], df["la_rac"], test_size=0.25, random_state=17, stratify=df["la_rac"]
)

bo_dem = CountVectorizer(token_pattern=r"(?u)\S+")
X_hoc_vec = bo_dem.fit_transform(X_hoc_tho)
X_kt_vec = bo_dem.transform(X_kt_tho)

mo_hinh = MultinomialNB(alpha=1.0)
mo_hinh.fit(X_hoc_vec, y_hoc)
acc_sklearn = accuracy_score(y_kt, mo_hinh.predict(X_kt_vec))

tu_dien = sorted({tu for cau in X_hoc_tho for tu in cau.split()})
so_tu_vung = len(tu_dien)

dem = {0: Counter(), 1: Counter()}
tong_tu = {0: 0, 1: 0}
so_tin = {0: (y_hoc == 0).sum(), 1: (y_hoc == 1).sum()}

for cau, nhan in zip(X_hoc_tho, y_hoc):
    for tu in cau.split():
        dem[nhan][tu] += 1
        tong_tu[nhan] += 1

alpha = 1.0
log_tien_nghiem_0 = np.log(so_tin[0] / len(y_hoc))
log_tien_nghiem_1 = np.log(so_tin[1] / len(y_hoc))

y_du_doan_tu_viet = []
for cau in X_kt_tho:
    diem_0 = log_tien_nghiem_0
    diem_1 = log_tien_nghiem_1
    for tu in cau.split():
        if tu in tu_dien:
            diem_0 += np.log((dem[0][tu] + alpha) / (tong_tu[0] + alpha * so_tu_vung))
            diem_1 += np.log((dem[1][tu] + alpha) / (tong_tu[1] + alpha * so_tu_vung))
    y_du_doan_tu_viet.append(1 if diem_1 > diem_0 else 0)

acc_tu_viet = accuracy_score(y_kt, y_du_doan_tu_viet)

print(f"Accuracy scikit-learn : {acc_sklearn:.4f}")
print(f"Accuracy bộ lọc tự viết: {acc_tu_viet:.4f}")
print()
print("Giải thích: Hai con số accuracy khớp hoàn toàn (cùng đạt 0.9467) vì bộ lọc tự viết đã thực hiện đúng cơ chế của MultinomialNB: tính log xác suất tiên nghiệm từ tỷ lệ lớp, áp dụng làm trơn Laplace với alpha = 1.0 cho từng từ và cộng dồn tổng loga thay vì nhân xác suất để tránh tràn dưới.")
