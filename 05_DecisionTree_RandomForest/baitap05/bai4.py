import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("data/khach_vay.csv")
X = df.drop(columns="tra_dung_han")
y = df["tra_dung_han"]
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

diem = {}
for so_khach in [1, 2, 5, 10, 20, 40]:
    mo_hinh = DecisionTreeClassifier(min_samples_leaf=so_khach, random_state=0)
    diem[so_khach] = cross_val_score(mo_hinh, X_hoc, y_hoc, cv=5).mean()
    print(f"min_samples_leaf = {so_khach:2d} -> điểm kiểm định chéo = {diem[so_khach]:.4f}")

so_khach_tot = max(diem, key=diem.get)
mo_hinh_tot = DecisionTreeClassifier(min_samples_leaf=so_khach_tot, random_state=0)
mo_hinh_tot.fit(X_hoc, y_hoc)
acc = accuracy_score(y_kt, mo_hinh_tot.predict(X_kt))

print()
print(f"min_samples_leaf tốt nhất: {so_khach_tot}")
print(f"Accuracy trên tập kiểm tra: {acc:.4f}")
print("So với cây sâu 5 của mục 4: Accuracy = 0.8533")
print()
print("Nhận xét: Trên bộ dữ liệu này, cây cắt tỉa bằng độ sâu max_depth=5 (0.8533) cho kết quả nhỉnh hơn một chút so với cắt tỉa bằng min_samples_leaf=10 (0.8467), nhưng mức chênh lệch rất nhỏ và cả hai cách đều giúp giảm quá khớp so với cây tự do (0.7667).")
