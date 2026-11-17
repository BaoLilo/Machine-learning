import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix

X, y = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=17, stratify=y)

svm = SVC(kernel="rbf").fit(X_tr, y_tr)
du_doan = svm.predict(X_te)

print("Bang nham lan:")
print(confusion_matrix(y_te, du_doan))

sai = np.flatnonzero(du_doan != y_te)
for i in sai:
    plt.imshow(X_te[i].reshape(8, 8), cmap="gray_r")
    plt.title(f"That {y_te[i]}, doan {du_doan[i]}")
    plt.savefig(f"sai_{i}.png")