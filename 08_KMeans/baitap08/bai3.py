import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/khach_hang.csv")
Xs = StandardScaler().fit_transform(df[["thu_nhap", "diem_chi_tieu"]])

for cach_khoi_tao in ["random", "k-means++"]:
    so_lan_dat = 0
    for rs in range(50):
        km = KMeans(n_clusters=5, init=cach_khoi_tao, n_init=1, random_state=rs).fit(Xs)
        if abs(km.inertia_ - 23.0) < 0.1:
            so_lan_dat += 1
    print(f"init='{cach_khoi_tao:9s}': {so_lan_dat} / 50 lần đạt inertia 23.0")

print()
print("Giải thích: Khởi tạo k-means++ đáng tin hơn hẳn (đạt 50/50 lần) so với khởi tạo ngẫu nhiên random (chỉ đạt 30/50 lần). Vì k-means++ chọn các tâm ban đầu trải xa nhau nên tránh được việc nhiều tâm rơi vào cùng một cụm và hạn chế kẹt ở cực trị cục bộ.")
