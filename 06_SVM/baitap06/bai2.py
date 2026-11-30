import numpy as np
from sklearn.datasets import make_blobs
from sklearn.svm import SVC

X, y = make_blobs(
    n_samples=24, centers=[[2, 2], [6, 6]], cluster_std=0.9, random_state=0
)
y = 1 - y

svm_goc = SVC(kernel="linear", C=1000).fit(X, y)
print(f"Ban đầu      : w1 = {svm_goc.coef_[0][0]:.3f}, w2 = {svm_goc.coef_[0][1]:.3f}, b = {svm_goc.intercept_[0]:.3f}")

X_lan1 = np.vstack([X, [-1, -1]])
y_lan1 = np.append(y, 1)
svm_lan1 = SVC(kernel="linear", C=1000).fit(X_lan1, y_lan1)
print(f"Thêm (-1, -1): w1 = {svm_lan1.coef_[0][0]:.3f}, w2 = {svm_lan1.coef_[0][1]:.3f}, b = {svm_lan1.intercept_[0]:.3f}")

X_lan2 = np.vstack([X, [4.5, 4]])
y_lan2 = np.append(y, 1)
svm_lan2 = SVC(kernel="linear", C=1000).fit(X_lan2, y_lan2)
print(f"Thêm (4.5, 4): w1 = {svm_lan2.coef_[0][0]:.3f}, w2 = {svm_lan2.coef_[0][1]:.3f}, b = {svm_lan2.intercept_[0]:.3f}")

print()
print("Giải thích: Lần thêm điểm (-1, -1) không làm thay đổi đường ranh giới vì điểm này nằm sâu trong vùng lớp 1, cách rất xa hai mép lề nên không trở thành vectơ hỗ trợ. Ngược lại, lần thêm điểm (4.5, 4) làm đường ranh giới thay đổi vì điểm này nằm sát biên giữa hai lớp và lọt vào vùng lề cũ, buộc SVM phải chọn nó làm vectơ hỗ trợ mới và dịch chuyển đường ranh giới để tìm lề rộng nhất mới.")
