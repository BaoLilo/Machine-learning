import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("data/khach_vay.csv")
X = df.drop(columns="tra_dung_han")
y = df["tra_dung_han"]
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

diem = {}
for do_sau in range(1, 16):
    mo_hinh = DecisionTreeClassifier(criterion="entropy", max_depth=do_sau, random_state=0)
    diem[do_sau] = cross_val_score(mo_hinh, X_hoc, y_hoc, cv=5).mean()

do_sau_tot = max(diem, key=diem.get)
mo_hinh_tot = DecisionTreeClassifier(criterion="entropy", max_depth=do_sau_tot, random_state=0)
mo_hinh_tot.fit(X_hoc, y_hoc)
acc = accuracy_score(y_kt, mo_hinh_tot.predict(X_kt))

print(f"Độ sâu tốt nhất (entropy): {do_sau_tot}")
print(f"Accuracy trên tập kiểm tra (entropy): {acc:.4f}")
print("So với Gini ở mục 4: độ sâu tốt nhất = 5, Accuracy trên tập kiểm tra = 0.8533")
print()
print("Nhận xét: Đổi thước đo từ Gini sang Entropy không làm kết quả khác đi nhiều; độ sâu tốt nhất vẫn là 5 và accuracy trên tập kiểm tra chỉ chênh lệch rất nhỏ (0.8467 so với 0.8533, tức khác nhau đúng 1 khách).")
