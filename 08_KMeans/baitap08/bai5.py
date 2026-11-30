import pandas as pd
from sklearn.cluster import DBSCAN

df = pd.read_csv("data/hai_vang_trang.csv")
X = df[["x1", "x2"]]

for e in [0.2, 0.3, 0.4]:
    db = DBSCAN(eps=e, min_samples=5).fit(X)
    so_cum = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
    so_nhieu = int((db.labels_ == -1).sum())
    print(f"eps = {e:.1f}: số cụm = {so_cum}, số điểm nhiễu (-1) = {so_nhieu}")

print()
print("Nhận xét: Với cả ba giá trị eps = 0.2, 0.3 và 0.4 (min_samples = 5), DBSCAN đều chỉ tìm được 1 cụm duy nhất (với số điểm nhiễu giảm dần từ 40 xuống 10 rồi còn 3), nên không có giá trị nào tách được hai vầng trăng tốt hơn K-Means trên bộ dữ liệu này. Lý do là dữ liệu hai_vang_trang.csv có độ nhiễu lớn khiến các điểm ở vùng giao nhau tạo thành cầu nối mật độ làm hai vầng trăng bị dính liền. Vai trò của eps là bán kính vùng lân cận: eps càng lớn thì càng ít điểm bị coi là nhiễu nhưng các cụm gần nhau càng dễ bị gộp làm một, còn eps quá nhỏ sẽ làm cụm bị vỡ vụn và sinh ra rất nhiều điểm nhiễu.")
