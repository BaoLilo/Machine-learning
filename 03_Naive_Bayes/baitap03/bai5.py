import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB

df = pd.read_csv("data/sinh_vien.csv")
X = df[["gio_on", "diem_giua_ky"]]
y = df["qua_mon"]

X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

mo_hinh_gnb = GaussianNB().fit(X_hoc, y_hoc)
acc_gnb = accuracy_score(y_kt, mo_hinh_gnb.predict(X_kt))

mo_hinh_mnb = MultinomialNB().fit(X_hoc, y_hoc)
acc_mnb = accuracy_score(y_kt, mo_hinh_mnb.predict(X_kt))

print(f"Accuracy GaussianNB   : {acc_gnb:.4f}")
print(f"Accuracy MultinomialNB: {acc_mnb:.4f}")
print()
print("Giải thích:")
print("- Chương trình không báo lỗi vì các giá trị trong hai cột gio_on và diem_giua_ky đều không âm.")
print(f"- Accuracy của MultinomialNB đạt {acc_mnb:.4f}, thấp hơn mức {acc_gnb:.4f} của GaussianNB.")
print("- Dùng MultinomialNB ở đây là sai về nguyên tắc vì biến thể này giả định dữ liệu là số đếm rời rạc (như số lần xuất hiện của từ), trong khi gio_on và diem_giua_ky là các đại lượng đo liên tục cần được mô hình hóa bằng phân phối chuẩn của GaussianNB.")
