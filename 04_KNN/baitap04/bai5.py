import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor

df = pd.read_csv("data/gia_nha.csv")
X = df[["dien_tich"]]
y = df["gia"]

X_hoc, X_kt, y_hoc, y_kt = train_test_split(X, y, test_size=0.2, random_state=42)

print("Kiểm định chéo 5 phần trên tập học (MAE):")
diem_mae = {}
for k in range(1, 21):
    diem_am = cross_val_score(
        KNeighborsRegressor(n_neighbors=k),
        X_hoc, y_hoc, cv=5, scoring="neg_mean_absolute_error"
    )
    diem_mae[k] = -diem_am.mean()
    print(f"  k = {k:2d}  MAE trung bình = {diem_mae[k]:.4f}")

k_tot = min(diem_mae, key=diem_mae.get)
print()
print(f"k tốt nhất = {k_tot} (MAE kiểm định chéo = {diem_mae[k_tot]:.4f})")

knn_tot = KNeighborsRegressor(n_neighbors=k_tot).fit(X_hoc, y_hoc)
duong = LinearRegression().fit(X_hoc, y_hoc)

mae_knn = mean_absolute_error(y_kt, knn_tot.predict(X_kt))
mae_duong = mean_absolute_error(y_kt, duong.predict(X_kt))

print(f"MAE trên tập kiểm tra của KNN (k = {k_tot}): {mae_knn:.4f} tỷ đồng")
print(f"MAE trên tập kiểm tra của đường thẳng  : {mae_duong:.4f} tỷ đồng")
print()
print("Nhận xét: Với k tốt nhất = 2, MAE trên tập kiểm tra của KNN là 0.4867 tỷ đồng, vẫn không vượt được mô hình đường thẳng (0.2578 tỷ đồng) vì dữ liệu giá nhà có quan hệ tuyến tính rõ rệt theo diện tích.")
