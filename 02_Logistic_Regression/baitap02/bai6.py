import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/sinh_vien.csv")
X = df[["gio_on"]]
y = df["qua_mon"]

X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

mo_hinh = LogisticRegression().fit(X_hoc, y_hoc)
y_du_doan = mo_hinh.predict(X_kt)

pre_0 = precision_score(y_kt, y_du_doan, pos_label=0)
rec_0 = recall_score(y_kt, y_du_doan, pos_label=0)

pre_1 = precision_score(y_kt, y_du_doan, pos_label=1)
rec_1 = recall_score(y_kt, y_du_doan, pos_label=1)

print(f"Lớp 0 (rớt môn): Precision = {pre_0:.4f}, Recall = {rec_0:.4f}")
print(f"Lớp 1 (qua môn): Precision = {pre_1:.4f}, Recall = {rec_1:.4f}")
print()
print("Giải thích: Dù mô hình và dữ liệu không đổi, hai bộ số vẫn khác nhau vì khi đổi lớp dương sang lớp 0 (rớt môn), vai trò các ô trong ma trận nhầm lẫn bị hoán đổi: TP của lớp 0 là TN của lớp 1 (9 bạn), FP của lớp 0 là FN của lớp 1 (1 bạn), và FN của lớp 0 là FP của lớp 1 (3 bạn), khiến tử số và mẫu số của Precision và Recall thay đổi theo.")
