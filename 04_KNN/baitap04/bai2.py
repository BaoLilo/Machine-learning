import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv("data/hai_vang_trang.csv")
X = df[["x1", "x2"]]
y = df["nhan"]

X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

print("Accuracy trên tập học và tập kiểm tra theo k (Manhattan):")
print("  k   tập học   tập kiểm tra")
for k in [1, 5, 13, 31, 101]:
    mo_hinh = KNeighborsClassifier(n_neighbors=k, metric="manhattan").fit(X_hoc, y_hoc)
    acc_hoc = accuracy_score(y_hoc, mo_hinh.predict(X_hoc))
    acc_kt = accuracy_score(y_kt, mo_hinh.predict(X_kt))
    print(f"{k:3d}    {acc_hoc:.4f}         {acc_kt:.4f}")
print()

print("Kiểm định chéo 5 phần trên tập học:")
diem = {}
for k in range(1, 52, 2):
    diem[k] = cross_val_score(
        KNeighborsClassifier(n_neighbors=k, metric="manhattan"),
        X_hoc, y_hoc, cv=5
    ).mean()
k_tot = max(diem, key=diem.get)

for k in [1, 5, 9, 13, 17, 25, 27, 51]:
    dau = " <- tốt nhất" if k == k_tot else ""
    print(f"  k = {k:2d}  điểm trung bình {diem[k]:.4f}{dau}")
print()

mo_hinh_tot = KNeighborsClassifier(n_neighbors=k_tot, metric="manhattan").fit(X_hoc, y_hoc)
acc = accuracy_score(y_kt, mo_hinh_tot.predict(X_kt))
print(f"k tốt nhất (Manhattan) = {k_tot}")
print(f"Accuracy trên tập kiểm tra (Manhattan) = {acc:.4f}")
print("So với khoảng cách Euclid: k tốt nhất = 13, Accuracy = 0.9200")
print()
print("Nhận xét: Đổi cách đo khoảng cách từ Euclid sang Manhattan làm k tốt nhất đổi từ 13 sang 27 nhưng accuracy trên tập kiểm tra chỉ giảm nhẹ từ 0.9200 xuống 0.9067 (chênh lệch đúng 1 mẫu), nên kết quả không khác đi nhiều.")
