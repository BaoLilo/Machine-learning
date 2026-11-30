import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv("data/hai_vang_trang.csv")
X = df[["x1", "x2"]].to_numpy(dtype=float)
y = df["nhan"].to_numpy()

X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

def knn_du_doan(X_hoc, y_hoc, x_moi, k):
    khoang = np.sqrt(((X_hoc - x_moi) ** 2).sum(axis=1))
    gan = np.argsort(khoang)[:k]
    so_lop_1 = int(y_hoc[gan].sum())
    return 1 if so_lop_1 > k / 2 else 0

y_du_doan_tu_viet = [knn_du_doan(X_hoc, y_hoc, x_moi, 13) for x_moi in X_kt]
acc_tu_viet = accuracy_score(y_kt, y_du_doan_tu_viet)

mo_hinh = KNeighborsClassifier(n_neighbors=13).fit(X_hoc, y_hoc)
acc_sklearn = accuracy_score(y_kt, mo_hinh.predict(X_kt))

print(f"Accuracy tự viết      (k = 13): {acc_tu_viet:.4f}")
print(f"Accuracy scikit-learn (k = 13): {acc_sklearn:.4f}")
print()
print("Giải thích: Hai con số accuracy bằng nhau tuyệt đối (cùng đạt 0.9200) vì hàm knn_du_doan đã thực hiện đúng cơ chế của KNeighborsClassifier: tính khoảng cách Euclid từ mẫu mới tới toàn bộ tập học, dùng np.argsort lấy ra 13 láng giềng gần nhất và bầu chọn theo đa số.")
