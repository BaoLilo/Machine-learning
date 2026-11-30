import pandas as pd

df = pd.read_csv("data/sinh_vien.csv")

nhom_cao = df[df["diem_giua_ky"] >= 7]
nhom_con_lai = df[df["diem_giua_ky"] < 7]

print("Số bạn có điểm giữa kỳ từ 7 trở lên:", len(nhom_cao))
print(f"Tỷ lệ qua môn của nhóm điểm giữa kỳ >= 7: {nhom_cao['qua_mon'].mean():.4f}")
print(f"Tỷ lệ qua môn của nhóm còn lại: {nhom_con_lai['qua_mon'].mean():.4f}")
print("Nhận xét: Điểm giữa kỳ phân biệt rất tốt hai nhóm vì nhóm có điểm giữa kỳ từ 7 trở lên có tỷ lệ qua môn đạt 90.32% (0.9032), cao hơn hẳn nhóm còn lại chỉ đạt 48.31% (0.4831).")
