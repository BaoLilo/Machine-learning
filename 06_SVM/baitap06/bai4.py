import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.svm import SVC

df = pd.read_csv("data/hai_vang_trang.csv")
X = df[["x1", "x2"]]
y = df["nhan"]
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

luoi = {"C": [3, 10, 30], "gamma": [0.3, 1, 3]}
tim = GridSearchCV(SVC(kernel="rbf"), luoi, cv=5)
tim.fit(X_hoc, y_hoc)

bang = pd.DataFrame(tim.cv_results_["params"])
bang["diem"] = tim.cv_results_["mean_test_score"]
print("Điểm kiểm định chéo (hàng là C, cột là gamma):")
print(bang.pivot(index="C", columns="gamma", values="diem").round(4).to_string())
print()

acc_kt = tim.score(X_kt, y_kt)
print("Cặp tham số tốt nhất:", tim.best_params_)
print(f"Điểm kiểm định chéo tốt nhất: {tim.best_score_:.4f} (mục 5 là 0.8711)")
print(f"Accuracy trên tập kiểm tra  : {acc_kt:.4f} (mục 5 là 0.9200)")
print()
print("Nhận xét: Việc dò lưới mịn quanh cặp tốt nhất (C = 10, gamma = 1) có thể làm điểm kiểm định chéo nhích lên rất ít hoặc giữ nguyên, trong khi accuracy trên tập kiểm tra thường không đổi đáng kể. Điều này cho thấy dò lưới theo bậc 10 ở bước đầu đã đủ tìm ra vùng tham số tốt, còn dò quá mịn tốn nhiều thời gian tính toán nhưng lợi ích thực tế mang lại không lớn.")
