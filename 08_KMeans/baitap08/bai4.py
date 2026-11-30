import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_sample_image

anh = load_sample_image("china.jpg")
diem = anh.reshape(-1, 3) / 255.0

rng = np.random.default_rng(0)
mau = diem[rng.choice(len(diem), 5000, replace=False)]

km = KMeans(n_clusters=16, n_init=4, random_state=0).fit(mau)
nhan = km.predict(diem)
anh_moi = km.cluster_centers_[nhan].reshape(anh.shape)

plt.imsave("anh_goc.png", anh / 255.0)
plt.imsave("anh_16_mau.png", anh_moi)

dl_goc = os.path.getsize("anh_goc.png") / 1024
dl_16 = os.path.getsize("anh_16_mau.png") / 1024
print(f"Ảnh mẫu china.jpg -> anh_goc.png: {dl_goc:.1f} KB, anh_16_mau.png: {dl_16:.1f} KB")

anh_2 = plt.imread("data/anh_mau.png")
if anh_2.ndim == 3 and anh_2.shape[2] == 4:
    anh_2 = anh_2[:, :, :3]
if anh_2.dtype == np.uint8 or anh_2.max() > 1.0:
    anh_2 = anh_2 / 255.0

diem_2 = anh_2.reshape(-1, 3)
so_mau_2 = min(5000, len(diem_2))
mau_2 = diem_2[rng.choice(len(diem_2), so_mau_2, replace=False)]

km_2 = KMeans(n_clusters=16, n_init=4, random_state=0).fit(mau_2)
nhan_2 = km_2.predict(diem_2)
anh_2_moi = np.clip(km_2.cluster_centers_[nhan_2].reshape(anh_2.shape), 0.0, 1.0)

plt.imsave("anh_mau_goc.png", anh_2)
plt.imsave("anh_mau_16_mau.png", anh_2_moi)

dl_2_goc = os.path.getsize("anh_mau_goc.png") / 1024
dl_2_16 = os.path.getsize("anh_mau_16_mau.png") / 1024
print(f"Ảnh thứ hai       -> anh_mau_goc.png: {dl_2_goc:.1f} KB, anh_mau_16_mau.png: {dl_2_16:.1f} KB")
print()
print("Nhận xét: Nén ảnh xuống còn 16 màu bằng K-Means giúp giảm dung lượng tệp PNG đi rất nhiều so với ảnh gốc vì bảng màu thu gọn mạnh giúp nén dữ liệu hiệu quả hơn, trong khi mắt thường vẫn nhìn rõ nội dung chính của ảnh. Với ảnh PNG có kênh alpha thứ tư, cần cắt lấy 3 kênh màu RGB trước khi phân cụm.")
