import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/gia_nha.csv")
X = df[["dien_tich"]]
y = df["gia"]
X_hoc, X_kt, y_hoc, y_kt = train_test_split(X, y, test_size=0.2, random_state=42)

mo_hinh = LinearRegression().fit(X_hoc, y_hoc)
y_du_doan = mo_hinh.predict(X_kt)

mae_goc = mean_absolute_error(y_kt, y_du_doan)
rmse_goc = np.sqrt(mean_squared_error(y_kt, y_du_doan))
r2_goc = r2_score(y_kt, y_du_doan)

y_du_doan_hong = y_du_doan.copy()
y_du_doan_hong[0] += 5.0

mae_moi = mean_absolute_error(y_kt, y_du_doan_hong)
rmse_moi = np.sqrt(mean_squared_error(y_kt, y_du_doan_hong))
r2_moi = r2_score(y_kt, y_du_doan_hong)

print(f"Ban đầu     -> MAE = {mae_goc:.4f}, RMSE = {rmse_goc:.4f}, R2 = {r2_goc:.4f}")
print(f"Sau khi hỏng -> MAE = {mae_moi:.4f}, RMSE = {rmse_moi:.4f}, R2 = {r2_moi:.4f}")
print()
print("Giải thích: Chỉ cần một căn bị đoán lệch thêm 5 tỷ đồng, RMSE tăng vọt và R2 sụt giảm rất mạnh, thay đổi nhiều hơn hẳn so với MAE. Lý do là RMSE bình phương từng sai số trước khi lấy trung bình rồi khai căn, nên sai số lớn 5 tỷ bị phóng đại thành 25, trong khi MAE chỉ cộng trị tuyệt đối tuyến tính rồi chia đều cho cả 12 căn.")
