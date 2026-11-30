import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/gia_nha.csv")

plt.scatter(df["so_phong"], df["gia"])
plt.xlabel("Số phòng")
plt.ylabel("Giá (tỷ đồng)")
plt.title("Giá nhà theo số phòng")

plt.savefig("bai2.png", dpi=150)
plt.show()

print("Nhận xét: Số phòng và giá nhà có xu hướng đồng biến, số phòng càng nhiều thì mặt bằng giá bán căn hộ càng cao, dù cùng một số phòng vẫn có sự phân tán giá do khác biệt về diện tích và tuổi nhà.")
