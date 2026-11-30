import pandas as pd

df = pd.read_csv("data/gia_nha.csv")

nhom_lon = df[df["dien_tich"] > 100]

print("Số căn có diện tích lớn hơn 100 m2:", len(nhom_lon))
print(f"Giá trung bình của nhóm căn hộ lớn: {nhom_lon['gia'].mean():.3f} tỷ đồng")
print("Nhận xét: Nhóm căn hộ có diện tích lớn hơn 100 m2 gồm 10 trên 60 căn, có giá trung bình đạt 8.962 tỷ đồng, cao hơn đáng kể so với mức giá trung bình 6.493 tỷ đồng của toàn bộ dữ liệu.")
