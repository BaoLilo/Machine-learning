import time
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

rng = np.random.default_rng(0)
X_moi = rng.random((1000, 2))

print(f"{'Số mẫu học':>12s} {'Thời gian fit (s)':>20s} {'Thời gian predict (s)':>24s}")
for n in [1000, 10000, 100000]:
    X_hoc = rng.random((n, 2))
    y_hoc = rng.integers(0, 2, size=n)

    mo_hinh = KNeighborsClassifier(n_neighbors=5, algorithm="brute")

    t0 = time.time()
    mo_hinh.fit(X_hoc, y_hoc)
    t_fit = time.time() - t0

    t0 = time.time()
    mo_hinh.predict(X_moi)
    t_du_doan = time.time() - t0

    print(f"{n:12d} {t_fit:20.6f} {t_du_doan:24.6f}")

print()
print("Giải thích: KNN được gọi là mô hình học lười vì ở bước .fit nó hầu như không tính toán gì mà chỉ lưu lại dữ liệu học nên chạy rất nhanh. Toàn bộ chi phí tính toán dồn sang bước .predict khi phải đo khoảng cách từ 1000 mẫu mới tới toàn bộ tập học, nên khi số mẫu học tăng lên thì thời gian dự đoán tăng rõ rệt.")
