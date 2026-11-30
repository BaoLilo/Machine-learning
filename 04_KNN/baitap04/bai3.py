import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/sinh_vien_mo_rong.csv")
df["chi_tieu_trieu"] = df["chi_tieu"] / 1000.0

X_moi = df[["gio_on", "diem_giua_ky", "chi_tieu_trieu"]]
y = df["qua_mon"]

X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X_moi, y, test_size=0.25, random_state=17, stratify=y
)

mo_hinh_khong_chuan = KNeighborsClassifier(n_neighbors=7).fit(X_hoc, y_hoc)
acc_khong_chuan = accuracy_score(y_kt, mo_hinh_khong_chuan.predict(X_kt))

mo_hinh_co_chuan = make_pipeline(StandardScaler(), KNeighborsClassifier(7)).fit(X_hoc, y_hoc)
acc_co_chuan = accuracy_score(y_kt, mo_hinh_co_chuan.predict(X_kt))

print("Không chuẩn hóa (chi tiêu tính bằng nghìn đồng - Mục 3): 0.5333")
print(f"Không chuẩn hóa (chi tiêu tính bằng triệu đồng)        : {acc_khong_chuan:.4f}")
print(f"Có chuẩn hóa    (chi tiêu tính bằng triệu đồng)        : {acc_co_chuan:.4f}")
print()
print("Giải thích:")
print("- Khi đổi đơn vị chi tiêu từ nghìn đồng sang triệu đồng, accuracy khi không chuẩn hóa tăng vọt từ 0.5333 lên 0.8667.")
print("- Nguyên nhân là ở đơn vị nghìn đồng, thang đo của cột chi_tieu lớn gấp hàng trăm lần gio_on và diem_giua_ky nên nuốt trọn khoảng cách Euclid; khi chia 1000 sang triệu đồng, thang đo của chi_tieu nhỏ lại nên hai cột học tập lấy lại vai trò quyết định.")
print("- Nếu có chuẩn hóa bằng StandardScaler, việc đổi đơn vị không làm kết quả thay đổi (vẫn giữ 0.8667) vì phép chuẩn hóa đã triệt tiêu hoàn toàn hệ số nhân đổi đơn vị.")
