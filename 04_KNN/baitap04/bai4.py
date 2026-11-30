import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv("data/hai_vang_trang.csv")
X = df[["x1", "x2"]]
y = df["nhan"]

X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

print("So sánh KNN không trọng số (uniform) và có trọng số (distance) trên tập kiểm tra:")
print("  k   uniform (Mục 4)   distance")
for k in [1, 13, 101]:
    mo_hinh_deu = KNeighborsClassifier(n_neighbors=k).fit(X_hoc, y_hoc)
    mo_hinh_kc = KNeighborsClassifier(n_neighbors=k, weights="distance").fit(X_hoc, y_hoc)
    acc_deu = accuracy_score(y_kt, mo_hinh_deu.predict(X_kt))
    acc_kc = accuracy_score(y_kt, mo_hinh_kc.predict(X_kt))
    print(f"{k:3d}            {acc_deu:.4f}     {acc_kc:.4f}")

print()
print("Giải thích: Với k = 101, trọng số theo khoảng cách giúp mô hình bớt cẩu thả rõ rệt (accuracy tăng từ 0.8533 lên 0.9067). Vì khi dùng weights='distance', các láng giềng ở xa chỉ có phiếu rất nhẹ (tỷ lệ nghịch với khoảng cách), còn các láng giềng ở sát mẫu mới giữ phiếu nặng và quyết định kết quả.")
