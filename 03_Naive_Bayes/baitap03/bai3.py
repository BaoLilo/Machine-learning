import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv("data/tin_nhan.csv")

bo_dem = CountVectorizer(token_pattern=r"(?u)\S+")
X = bo_dem.fit_transform(df["noi_dung"])
y = df["la_rac"]

X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

print(f"{'alpha':>7s} {'Accuracy':>10s} {'Precision':>10s} {'Recall':>10s}")
for alpha in [0.001, 0.1, 1.0, 10.0, 100.0]:
    mo_hinh = MultinomialNB(alpha=alpha)
    mo_hinh.fit(X_hoc, y_hoc)
    y_du_doan = mo_hinh.predict(X_kt)
    acc = accuracy_score(y_kt, y_du_doan)
    pre = precision_score(y_kt, y_du_doan, zero_division=0)
    rec = recall_score(y_kt, y_du_doan, zero_division=0)
    print(f"{alpha:7.3f} {acc:10.4f} {pre:10.4f} {rec:10.4f}")

print()
print("Nhận xét: Khi alpha quá lớn, tham số làm trơn lấn át số đếm thực tế của các từ, kéo xác suất mọi từ trong hai lớp xích lại gần nhau về mức 1/V khiến bằng chứng từ nội dung tin nhắn bị xóa nhòa và mô hình chỉ còn dựa vào xác suất tiên nghiệm để đoán về lớp đa số.")
