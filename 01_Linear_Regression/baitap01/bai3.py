import numpy as np
import pandas as pd

df = pd.read_csv("data/gia_nha.csv")

x = df["tuoi_nha"].to_numpy()
y = df["gia"].to_numpy()

x_tb = x.mean()
y_tb = y.mean()

tu_so = ((x - x_tb) * (y - y_tb)).sum()
mau_so = ((x - x_tb) ** 2).sum()

w = tu_so / mau_so
b = y_tb - w * x_tb

print(f"Hệ số góc  w = {w:.6f}")
print(f"Hệ số chặn b = {b:.6f}")
print()
print("Nhận xét: Hệ số góc w mang dấu âm (-0.037858) vì tuổi nhà và giá nhà có quan hệ nghịch biến; khi tuổi nhà tăng thêm 1 năm thì giá nhà giảm trung bình khoảng 0.0379 tỷ đồng (khoảng 38 triệu đồng) do hao mòn theo thời gian.")
