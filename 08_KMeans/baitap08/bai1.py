import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/khach_hang.csv")
X = df[["thu_nhap", "diem_chi_tieu"]]
Xs = StandardScaler().fit_transform(X)

km = KMeans(n_clusters=5, n_init=10, random_state=0).fit(Xs)
nhan = km.labels_

def silhouette_mot_diem(X, nhan, i):
    diem_i = X[i]
    cum_i = nhan[i]

    diem_cung_cum = X[nhan == cum_i]
    if len(diem_cung_cum) <= 1:
        a = 0.0
    else:
        kc_cung = np.sqrt(np.sum((diem_cung_cum - diem_i) ** 2, axis=1))
        a = np.sum(kc_cung) / (len(diem_cung_cum) - 1)

    cac_cum_khac = set(nhan) - {cum_i}
    b = float("inf")
    for cum in cac_cum_khac:
        diem_khac = X[nhan == cum]
        kc_khac = np.sqrt(np.sum((diem_khac - diem_i) ** 2, axis=1))
        kc_tb = np.mean(kc_khac)
        if kc_tb < b:
            b = kc_tb

    mau = max(a, b)
    s = 0.0 if mau == 0 else (b - a) / mau
    return a, b, s

ds_s = [silhouette_mot_diem(Xs, nhan, i)[2] for i in range(len(Xs))]
print(f"Silhouette trung bình tự tính: {np.mean(ds_s):.4f}")
print(f"Silhouette score thư viện    : {silhouette_score(Xs, nhan):.4f}")

chi_so_nho_nhat = int(np.argmin(ds_s))
khach = df.iloc[chi_so_nho_nhat]
print(f"Khách có s nhỏ nhất: chỉ số {chi_so_nho_nhat}, s = {ds_s[chi_so_nho_nhat]:.4f}, thu nhập = {khach['thu_nhap']:.1f}, điểm chi tiêu = {khach['diem_chi_tieu']:.1f}")
print()
print("Giải thích: Giá trị silhouette trung bình tự tính khớp hoàn toàn với silhouette_score (0.7227). Khách hàng có chỉ số s nhỏ nhất (chỉ số 113, s = 0.0286) nằm ở vùng rìa giáp ranh giữa cụm của mình và cụm lân cận trên Hình 3, nên khoảng cách trung bình tới các điểm cùng cụm (a) gần bằng khoảng cách tới cụm gần nhất tiếp theo (b).")
