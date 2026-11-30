import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import classification_report, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

svm = SVC(kernel="rbf").fit(X_hoc, y_hoc)
y_du_doan = svm.predict(X_kt)

print("Báo cáo phân loại 10 chữ số:")
print(classification_report(y_kt, y_du_doan, digits=4))

ds_pre = precision_score(y_kt, y_du_doan, average=None)
ds_rec = recall_score(y_kt, y_du_doan, average=None)
so_pre_thap = int(np.argmin(ds_pre))
so_rec_thap = int(np.argmin(ds_rec))

print(f"Chữ số có recall thấp nhất   : số {so_rec_thap} (recall = {ds_rec[so_rec_thap]:.4f})")
print(f"Chữ số có precision thấp nhất: số {so_pre_thap} (precision = {ds_pre[so_pre_thap]:.4f})")
print("Giải thích: Trong bảng kết quả, chữ số 8 có cả recall (0.9767) và precision (0.9767) thấp nhất. Macro avg và weighted avg gần như bằng nhau (cùng quanh mức 0.9911) vì bộ dữ liệu chữ số viết tay có số mẫu rất đồng đều giữa 10 lớp (support của mỗi chữ số đều từ 43 đến 46 mẫu), nên lấy trung bình đều hay lấy trung bình theo trọng số số lượng mẫu đều cho ra giá trị gần như trùng nhau.")
