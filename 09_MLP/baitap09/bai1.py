import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

def relu(z):
    return np.maximum(0, z)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

df = pd.read_csv("data/xor.csv")
X = df[["x1", "x2"]]
y = df["nhan"]
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

mlp = MLPClassifier(hidden_layer_sizes=(8,), solver="lbfgs", max_iter=5000, random_state=0)
mlp.fit(X_hoc, y_hoc)

W1, W2 = mlp.coefs_[0], mlp.coefs_[1]
b1, b2 = mlp.intercepts_[0], mlp.intercepts_[1]

X_nam = X_kt.iloc[:5]
h = relu(X_nam.to_numpy() @ W1 + b1)
z_ra = h @ W2 + b2
p_tu_tinh = sigmoid(z_ra).ravel()

p_sklearn = mlp.predict_proba(X_nam)[:, 1]

print("So sánh xác suất lớp 1 cho 5 điểm đầu tập kiểm tra:")
for i in range(5):
    print(f"  Điểm {i + 1}: tự tính = {p_tu_tinh[i]:.6f}, scikit-learn = {p_sklearn[i]:.6f}")

print()
print("Giải thích: Kết quả tự tính bằng phép nhân ma trận với trọng số coefs_ và hệ số chặn intercepts_ qua hàm ReLU ở lớp ẩn và sigmoid ở lớp ra khớp hoàn toàn tới nhiều chữ số thập phân với predict_proba của scikit-learn. Điều này cho thấy quá trình dự đoán của mạng nơ-ron chỉ là chuỗi phép tính tuyến tính kết hợp hàm kích hoạt phi tuyến.")
