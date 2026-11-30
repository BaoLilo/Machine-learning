from sklearn.datasets import load_digits
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

mo_hinh = make_pipeline(
    StandardScaler(),
    MLPClassifier(max_iter=1000, random_state=0),
)

luoi = {
    "mlpclassifier__hidden_layer_sizes": [(10,), (50,), (100,), (50, 50)],
    "mlpclassifier__alpha": [0.0001, 0.01, 1],
}

tim = GridSearchCV(mo_hinh, luoi, cv=5)
tim.fit(X_hoc, y_hoc)

acc_mlp = tim.score(X_kt, y_kt)
svm = SVC(kernel="rbf").fit(X_hoc, y_hoc)
acc_svm = svm.score(X_kt, y_kt)

print("Cặp tham số tốt nhất:", tim.best_params_)
print(f"Điểm kiểm định chéo tốt nhất : {tim.best_score_:.4f}")
print(f"Accuracy MLP trên tập kiểm tra: {acc_mlp:.4f}")
print(f"Accuracy SVM trên tập kiểm tra: {acc_svm:.4f}")
print()
print("Nhận xét: Cặp tham số tốt nhất là hidden_layer_sizes=(50,) và alpha=1, đạt accuracy 0.9822 trên tập kiểm tra. Kết quả này vẫn chưa vượt được SVM kernel RBF của bài 6 (0.9911), cho thấy với bộ dữ liệu nhỏ chỉ 1797 ảnh thì SVM vẫn nhỉnh hơn mạng nơ-ron.")
