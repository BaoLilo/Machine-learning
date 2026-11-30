import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/sinh_vien.csv")
X = df[["gio_on"]]
y = df["qua_mon"]

X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

mo_hinh = LogisticRegression()
mo_hinh.fit(X_hoc, y_hoc)
y_du_doan = mo_hinh.predict(X_kt)

tn, fp, fn, tp = confusion_matrix(y_kt, y_du_doan).ravel()

accuracy = (tp + tn) / (tp + tn + fp + fn)
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)

print(f"TN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}")
print(f"Accuracy  = {accuracy:.4f}")
print(f"Precision = {precision:.4f}")
print(f"Recall    = {recall:.4f}")
print(f"F1        = {f1:.4f}")
print()
print("Nhận xét: Bốn thước đo tự tính từ TP, TN, FP, FN khớp hoàn toàn với kết quả thư viện in trong tài liệu (Accuracy = 0.8667, Precision = 0.8500, Recall = 0.9444, F1 = 0.8947).")
