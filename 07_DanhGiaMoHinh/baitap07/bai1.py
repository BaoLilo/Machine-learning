import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def danh_gia(y_that, y_doan):
    y_that = np.asarray(y_that)
    y_doan = np.asarray(y_doan)

    tp = np.sum((y_that == 1) & (y_doan == 1))
    fp = np.sum((y_that == 0) & (y_doan == 1))
    fn = np.sum((y_that == 1) & (y_doan == 0))
    tn = np.sum((y_that == 0) & (y_doan == 0))

    acc = (tp + tn) / len(y_that) if len(y_that) > 0 else 0.0
    pre = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * pre * rec / (pre + rec) if (pre + rec) > 0 else 0.0
    return acc, pre, rec, f1

df = pd.read_csv("data/sinh_vien_bo_hoc.csv")
X = df.drop(columns="bo_hoc")
y = df["bo_hoc"]
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

luoi = DummyClassifier(strategy="most_frequent").fit(X_hoc, y_hoc)
du_luoi = luoi.predict(X_kt)

lr = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_hoc, y_hoc)
du_lr = lr.predict(X_kt)

for ten, y_du in [("Mô hình lười", du_luoi), ("Hồi quy logistic", du_lr)]:
    acc, pre, rec, f1 = danh_gia(y_kt, y_du)
    acc_sk = accuracy_score(y_kt, y_du)
    pre_sk = precision_score(y_kt, y_du, zero_division=0)
    rec_sk = recall_score(y_kt, y_du, zero_division=0)
    f1_sk = f1_score(y_kt, y_du, zero_division=0)
    print(f"=== {ten} ===")
    print(f"  Tự viết     : Accuracy = {acc:.4f}, Precision = {pre:.4f}, Recall = {rec:.4f}, F1 = {f1:.4f}")
    print(f"  scikit-learn: Accuracy = {acc_sk:.4f}, Precision = {pre_sk:.4f}, Recall = {rec_sk:.4f}, F1 = {f1_sk:.4f}")

print()
print("Giải thích: Với mô hình lười, mọi mẫu đều bị đoán là lớp 0 (không bỏ học) nên TP = 0 và FP = 0, khiến mẫu số TP + FP = 0 nên precision không tính được theo công thức thông thường. Hàm danh_gia xử lý bằng cách kiểm tra mẫu số trước khi chia; nếu mẫu số bằng 0 thì trả về 0.0 để tránh lỗi chia cho 0, khớp hoàn toàn với tham số zero_division=0 của scikit-learn.")
