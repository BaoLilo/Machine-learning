import numpy as np
from sklearn.datasets import make_blobs
from sklearn.svm import SVC

X, y = make_blobs(n_samples=24, centers=[[2, 2], [6, 6]], cluster_std=0.9, random_state=0)
y = 1 - y

X1 = np.vstack([X, [-1, -1]])
y1 = np.append(y, 1)
svm1 = SVC(kernel="linear", C=1000).fit(X1, y1)
print(f"Them (-1, -1): w1 = {svm1.coef_[0][0]:.3f}, w2 = {svm1.coef_[0][1]:.3f}, b = {svm1.intercept_[0]:.3f}")

X2 = np.vstack([X, [4.5, 4]])
y2 = np.append(y, 1)
svm2 = SVC(kernel="linear", C=1000).fit(X2, y2)
print(f"Them (4.5, 4): w1 = {svm2.coef_[0][0]:.3f}, w2 = {svm2.coef_[0][1]:.3f}, b = {svm2.intercept_[0]:.3f}")