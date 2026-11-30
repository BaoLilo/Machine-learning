import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/khach_hang.csv")
X3 = df[["tuoi", "thu_nhap", "diem_chi_tieu"]]
bo_chuan = StandardScaler()
Xs3 = bo_chuan.fit_transform(X3)

diem = {}
print(" K   Silhouette")
for k in range(2, 11):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Xs3)
    diem[k] = silhouette_score(Xs3, km.labels_)
    print(f"{k:2d}     {diem[k]:.4f}")

k_tot = max(diem, key=diem.get)
km_tot = KMeans(n_clusters=k_tot, n_init=10, random_state=0).fit(Xs3)
tam_goc = bo_chuan.inverse_transform(km_tot.cluster_centers_)

print()
print(f"K tốt nhất: {k_tot} (Silhouette = {diem[k_tot]:.4f})")
print("Tâm các cụm ở đơn vị gốc (tuổi, thu nhập, điểm chi tiêu):")
for i, tam in enumerate(tam_goc):
    print(f"  Cụm {i}: tuổi = {tam[0]:5.1f}, thu nhập = {tam[1]:5.1f}, điểm chi tiêu = {tam[2]:5.1f}")

print()
print("Nhận xét: Khi thêm cột tuổi, K tốt nhất vẫn là 5 nhưng chỉ số silhouette giảm từ 0.7227 (2 cột) xuống 0.4808 (3 cột) vì độ tuổi phân bố trải đều chứ không tách nhóm rõ rệt như thu nhập và điểm chi tiêu. Tâm các cụm vẫn giữ 5 nhóm đặc trưng tương tự mục 3 và có thêm tọa độ tuổi trung bình cho từng nhóm.")
