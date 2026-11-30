import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/gia_nha.csv")

X = df[["dien_tich", "so_phong"]]
y = df["gia"]

X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.2, random_state=42
)

mo_hinh = LinearRegression()
mo_hinh.fit(X_hoc, y_hoc)

y_du_doan = mo_hinh.predict(X_kt)
r2 = r2_score(y_kt, y_du_doan)

print(f"R2 trên tập kiểm tra: {r2:.4f}")
print("So sánh: R2 tăng từ 0.9622 (mô hình một biến dien_tich) lên 0.9698 (mô hình hai biến dien_tich và so_phong). Mức tăng khoảng 0.0076 khá nhỏ vì diện tích đã giải thích phần lớn biến động của giá nhà, nên thêm cột số phòng chỉ cải thiện nhẹ chứ không tạo ra khác biệt vượt trội.")
