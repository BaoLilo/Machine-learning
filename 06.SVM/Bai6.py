import time
from sklearn.datasets import make_classification
from sklearn.svm import SVC, LinearSVC

for n in [2000, 5000, 10000, 20000]:
    X, y = make_classification(n_samples=n, n_features=20, random_state=0)
    
    t0 = time.time()
    SVC().fit(X, y)
    t1 = time.time()
    
    t2 = time.time()
    LinearSVC().fit(X, y)
    t3 = time.time()
    
    print(f"n = {n}: SVC het {t1 - t0:.4f} s, LinearSVC het {t3 - t2:.4f} s")