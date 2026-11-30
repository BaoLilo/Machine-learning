import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/hai_vang_trang.csv")
X = df[["x1", "x2"]]
y = df["nhan"]
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

print(f"{'Hàm kích hoạt':15s} {'Tập học':>10s} {'Tập kiểm tra':>14s}")
for ham in ["logistic", "tanh", "relu"]:
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(100, 100),
            activation=ham,
            alpha=1.0,
            solver="lbfgs",
            max_iter=2000,
            random_state=0,
        ),
    )
    mlp.fit(X_hoc, y_hoc)
    acc_hoc = accuracy_score(y_hoc, mlp.predict(X_hoc))
    acc_kt = accuracy_score(y_kt, mlp.predict(X_kt))
    print(f"{ham:15s} {acc_hoc:10.4f} {acc_kt:14.4f}")

print()
print("Nhận xét: Trên bộ hai vầng trăng với alpha = 1.0, hai hàm kích hoạt tanh và relu cùng cho kết quả tốt nhất trên tập kiểm tra (0.9067), cao hơn rõ rệt so với hàm logistic (0.8533) vì logistic dễ bị bão hòa đạo hàm ở hai đầu khi qua nhiều lớp ẩn.")
