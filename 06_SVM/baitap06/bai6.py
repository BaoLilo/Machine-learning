import time
from sklearn.datasets import make_classification
from sklearn.svm import LinearSVC, SVC

print(f"{'Số mẫu n':>10s} {'SVC (giây)':>14s} {'LinearSVC (giây)':>18s}")
for n in [2000, 5000, 10000, 20000]:
    X, y = make_classification(n_samples=n, n_features=20, random_state=0)

    t0 = time.time()
    SVC().fit(X, y)
    t_svc = time.time() - t0

    t0 = time.time()
    LinearSVC().fit(X, y)
    t_linear = time.time() - t0

    print(f"{n:10d} {t_svc:14.4f} {t_linear:18.4f}")

print()
print("Nhận xét: Khi số mẫu tăng gấp đôi (ví dụ từ 5000 lên 10000 hoặc từ 10000 lên 20000), thời gian huấn luyện của SVC tăng khoảng 3 đến 4 lần do độ phức tạp tính toán của SVM dùng kernel tăng theo khoảng bậc hai đến bậc ba theo số mẫu. Trong khi đó, thời gian huấn luyện của LinearSVC chỉ tăng khoảng 2 lần (tuyến tính theo số mẫu) nên nhanh hơn rất nhiều trên dữ liệu lớn.")
