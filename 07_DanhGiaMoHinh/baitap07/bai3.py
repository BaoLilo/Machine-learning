import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/sinh_vien_bo_hoc.csv")
X = df.drop(columns="bo_hoc")
y = df["bo_hoc"]
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

lr = make_pipeline(StandardScaler(), LogisticRegression())
xs_hoc = cross_val_predict(lr, X_hoc, y_hoc, cv=5, method="predict_proba")[:, 1]

cac_nguong = np.round(np.arange(0.01, 0.99, 0.01), 2)
nguong_hop_le = []
for nguong in cac_nguong:
    du_hoc = (xs_hoc >= nguong).astype(int)
    if recall_score(y_hoc, du_hoc, zero_division=0) >= 0.8:
        nguong_hop_le.append(nguong)

nguong_tot = max(nguong_hop_le)
print(f"Ngưỡng lớn nhất trên tập học đạt recall >= 0.8: {nguong_tot:.2f}")

lr.fit(X_hoc, y_hoc)
xs_kt = lr.predict_proba(X_kt)[:, 1]
du_kt = (xs_kt >= nguong_tot).astype(int)

so_bi_bao = int(du_kt.sum())
pre_kt = precision_score(y_kt, du_kt, zero_division=0)
rec_kt = recall_score(y_kt, du_kt, zero_division=0)

print(f"Số bạn bị báo nguy cơ trên tập kiểm tra: {so_bi_bao}")
print(f"Precision trên tập kiểm tra            : {pre_kt:.4f}")
print(f"Recall trên tập kiểm tra               : {rec_kt:.4f}")
print()
print("Nhận xét: Khi áp ngưỡng 0.17 chọn từ kiểm định chéo trên tập học sang tập kiểm tra, Recall đạt đúng 0.8000 (đáp ứng yêu cầu tìm ra ít nhất 80% số bạn bỏ học). Đổi lại, do hạ ngưỡng xuống thấp hơn 0.5 nên số bạn bị báo tăng lên 47 bạn và Precision giảm xuống còn 0.5106 vì xuất hiện thêm nhiều cảnh báo nhầm.")
