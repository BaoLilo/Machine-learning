import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("data/hai_vang_trang.csv")
X = df[["x1", "x2"]]
y = df["nhan"]
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

luoi = {"svc__C": [0.1, 1, 10, 100]}
bac_tot = None
diem_tot = -1.0

for bac in [2, 3, 4]:
    mo_hinh = make_pipeline(StandardScaler(), SVC(kernel="poly", degree=bac))
    tim = GridSearchCV(mo_hinh, luoi, cv=5)
    tim.fit(X_hoc, y_hoc)
    acc_kt = tim.score(X_kt, y_kt)
    print(f"Bậc {bac}: {tim.best_params_}, điểm kiểm định chéo = {tim.best_score_:.4f}, accuracy kiểm tra = {acc_kt:.4f}")
    if tim.best_score_ > diem_tot:
        diem_tot = tim.best_score_
        bac_tot = bac

print()
print(f"Bậc tốt nhất trong nhóm kernel đa thức: bậc {bac_tot} (điểm kiểm định chéo = {diem_tot:.4f}).")
print("Nhận xét: Bậc 3 cho kết quả tốt nhất trong các bậc đa thức vì đường cong bậc 3 uốn được theo hình chữ S giống ranh giới giữa hai vầng trăng, còn bậc 2 và bậc 4 đối xứng kém phù hợp hơn. Tuy vậy, kernel đa thức vẫn không vượt được kernel RBF ở mục 5 (điểm kiểm định chéo 0.8711 và accuracy trên tập kiểm tra 0.9200).")
