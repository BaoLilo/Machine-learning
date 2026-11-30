import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/gia_nha.csv")
X = df[["dien_tich"]]
y = df["gia"]
X_hoc, X_kt, y_hoc, y_kt = train_test_split(X, y, test_size=0.2, random_state=42)

duong = LinearRegression().fit(X_hoc, y_hoc)
mae_duong = mean_absolute_error(y_kt, duong.predict(X_kt))

mlp = make_pipeline(
    StandardScaler(),
    MLPRegressor(hidden_layer_sizes=(20,), max_iter=5000, random_state=0),
).fit(X_hoc, y_hoc)
mae_mlp = mean_absolute_error(y_kt, mlp.predict(X_kt))

can_moi = pd.DataFrame({"dien_tich": [250.0]})
gia_duong = duong.predict(can_moi)[0]
gia_mlp = mlp.predict(can_moi)[0]

print(f"MAE trên tập kiểm tra của hồi quy tuyến tính: {mae_duong:.4f} tỷ đồng")
print(f"MAE trên tập kiểm tra của MLPRegressor      : {mae_mlp:.4f} tỷ đồng")
print(f"Dự đoán căn 250 m2 bằng hồi quy tuyến tính  : {gia_duong:.3f} tỷ đồng")
print(f"Dự đoán căn 250 m2 bằng MLPRegressor        : {gia_mlp:.3f} tỷ đồng")
print()
print("Nhận xét: Trên tập dữ liệu nhỏ và có quan hệ tuyến tính rõ như giá nhà, MLPRegressor thường có MAE cao hơn hồi quy tuyến tính. Với căn 250 m2 nằm xa vùng dữ liệu đã học (35.5 tới 117.5 m2), hồi quy tuyến tính ngoại suy đều đặn theo đúng đường thẳng đã khớp, còn mạng nơ-ron không ngoại suy ổn định và đáng tin bằng đường thẳng vì mạng ghép từ nhiều đoạn phi tuyến chỉ được khớp trong vùng dữ liệu học.")
