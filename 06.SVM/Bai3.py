import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("data/hai_vang_trang.csv")
X = df[["x1", "x2"]]
y = df["nhan"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=17, stratify=y)

for d in [2, 3, 4]:
    luoi = {"svc__C": [0.1, 1, 10, 100]}
    tim = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="poly", degree=d)), luoi, cv=5)
    tim.fit(X_tr, y_tr)
    print(f"Bac {d}: {tim.best_params_}, diem = {tim.best_score_:.4f}")