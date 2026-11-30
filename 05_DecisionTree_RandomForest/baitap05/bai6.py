import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

df = pd.read_csv("data/gia_nha.csv")
X = df[["dien_tich"]]
y = df["gia"]

X_hoc, X_kt, y_hoc, y_kt = train_test_split(X, y, test_size=0.2, random_state=42)

cay = DecisionTreeRegressor(max_depth=3, random_state=0)
cay.fit(X_hoc, y_hoc)

duong = LinearRegression()
duong.fit(X_hoc, y_hoc)

rung = RandomForestRegressor(n_estimators=200, random_state=0)
rung.fit(X_hoc, y_hoc)

mae_cay = mean_absolute_error(y_kt, cay.predict(X_kt))
mae_duong = mean_absolute_error(y_kt, duong.predict(X_kt))
mae_rung = mean_absolute_error(y_kt, rung.predict(X_kt))

print(f"MAE của cây sâu 3    : {mae_cay:.4f} tỷ đồng")
print(f"MAE của đường thẳng  : {mae_duong:.4f} tỷ đồng")
print(f"MAE của rừng 200 cây : {mae_rung:.4f} tỷ đồng")

can_moi = pd.DataFrame({"dien_tich": [250.0]})
gia_250 = rung.predict(can_moi)[0]
print(f"Giá dự đoán căn 250 m2 bằng rừng: {gia_250:.4f} tỷ đồng")
print()
print("Giải thích: Rừng ngẫu nhiên giảm MAE so với một cây đơn lẻ (0.4559 so với 0.5039) nhưng vẫn kém xa đường thẳng (0.2578). Rừng không ngoại suy được vì mỗi cây trong rừng chỉ trả về giá trung bình của các căn nằm trong lá ngoài cùng của tập học; căn 250 m2 vượt xa vùng dữ liệu học nên rơi vào lá ngoài cùng của mọi cây và bị chặn trần quanh mức 9.20 tỷ đồng.")
