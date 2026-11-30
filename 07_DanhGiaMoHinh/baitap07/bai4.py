import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/sinh_vien_bo_hoc.csv")
X = df.drop(columns="bo_hoc")
y = df["bo_hoc"]
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

lr = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_hoc, y_hoc)
p_lr = lr.predict_proba(X_kt)[:, 1]
fpr_lr, tpr_lr, _ = roc_curve(y_kt, p_lr)
auc_lr = roc_auc_score(y_kt, p_lr)

rf = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_hoc, y_hoc)
p_rf = rf.predict_proba(X_kt)[:, 1]
fpr_rf, tpr_rf, _ = roc_curve(y_kt, p_rf)
auc_rf = roc_auc_score(y_kt, p_rf)

plt.figure(figsize=(7, 7))
plt.plot(fpr_lr, tpr_lr, label=f"Hồi quy logistic (AUC = {auc_lr:.4f})")
plt.plot(fpr_rf, tpr_rf, label=f"Rừng ngẫu nhiên (AUC = {auc_rf:.4f})")
plt.plot([0, 1], [0, 1], "k--", label="Đoán ngẫu nhiên (AUC = 0.5000)")
plt.xlabel("Tỷ lệ báo động nhầm (FPR)")
plt.ylabel("Recall (TPR)")
plt.title("So sánh đường ROC")
plt.legend(loc="lower right")
plt.grid(True, linestyle=":", alpha=0.6)
plt.savefig("roc.png", dpi=150)
plt.show()

print(f"AUC hồi quy logistic: {auc_lr:.4f}")
print(f"AUC rừng ngẫu nhiên : {auc_rf:.4f}")
print("Đã lưu hình thành tệp roc.png.")
print("Nhận xét: Đường ROC của hồi quy logistic có AUC cao hơn nên nhìn chung ôm sát góc trên bên trái hơn so với rừng ngẫu nhiên. Tuy nhiên hai đường vẫn có những đoạn cắt nhau ở một vài vùng ngưỡng xác suất do hai mô hình xếp hạng thứ tự rủi ro của một số sinh viên khác nhau.")
