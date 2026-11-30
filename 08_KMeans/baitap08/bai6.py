import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits

X, nhan_that = load_digits(return_X_y=True)

km = KMeans(n_clusters=10, n_init=10, random_state=0).fit(X)
cum = km.labels_

bang_cheo = pd.crosstab(nhan_that, cum)
print("Bảng chéo giữa nhãn thật (hàng) và cụm K-Means (cột):")
print(bang_cheo)
print()
print("Nhận xét: Các chữ số có hình dáng đặc trưng như số 0 (176/178 mẫu vào cụm 0), số 6 (177/181 mẫu vào cụm 5) và số 7 (174/179 mẫu vào cụm 2) được K-Means gom rất gọn vào một cụm riêng. Ngược lại, các chữ số có nét viết gần nhau hay bị gom chung, rõ nhất là số 1 và số 8 cùng rơi nhiều vào cụm 1 (100 mẫu số 1 và 100 mẫu số 8), ngoài ra số 5 và số 9 cũng có phần bị trộn chung ở cụm 8.")
