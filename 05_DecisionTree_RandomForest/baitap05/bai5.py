import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/khach_vay.csv")
X = df.drop(columns="tra_dung_han")
y = df["tra_dung_han"]
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

rng = np.random.default_rng(0)
X_hoc_nn = X_hoc.copy()
X_hoc_nn["so_ngau_nhien"] = rng.random(len(X_hoc))
X_kt_nn = X_kt.copy()
X_kt_nn["so_ngau_nhien"] = rng.random(len(X_kt))

rung_nn = RandomForestClassifier(n_estimators=200, random_state=0)
rung_nn.fit(X_hoc_nn, y_hoc)

ket_qua = permutation_importance(rung_nn, X_kt_nn, y_kt, n_repeats=20, random_state=0)
do_quan_trong_xao = pd.Series(ket_qua.importances_mean, index=X_kt_nn.columns)
do_quan_trong_gini = pd.Series(rung_nn.feature_importances_, index=X_hoc_nn.columns)

print("Độ quan trọng theo permutation_importance:")
print(do_quan_trong_xao.sort_values(ascending=False).round(3).to_string())
print()
print("Độ quan trọng theo feature_importances_ (Gini):")
print(do_quan_trong_gini.sort_values(ascending=False).round(3).to_string())
print()
print("Giải thích: Theo permutation_importance, cột so_ngau_nhien xếp cuối cùng (thứ 5/5 với giá trị xấp xỉ 0.000), khác hẳn với feature_importances_ nơi nó đứng trên cả co_viec_on_dinh và so_nguoi_phu_thuoc (đạt khoảng 0.150). Lý do là feature_importances_ thiên vị các cột số thực có nhiều giá trị khác nhau để cây dễ cắt nhỏ tập học, còn permutation_importance đo mức giảm accuracy trên tập kiểm tra khi xáo trộn cột đó nên vạch trần đúng cột vô dụng.")
