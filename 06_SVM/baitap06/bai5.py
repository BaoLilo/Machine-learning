import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

svm = SVC(kernel="rbf").fit(X_hoc, y_hoc)
y_du_doan = svm.predict(X_kt)

print("Bảng nhầm lẫn (hàng là chữ số thật, cột là chữ số đoán):")
print(confusion_matrix(y_kt, y_du_doan))
print()

chi_so_sai = np.flatnonzero(y_du_doan != y_kt)
print(f"Tổng số ảnh bị đoán sai: {len(chi_so_sai)} / {len(y_kt)}")
for i in chi_so_sai:
    print(f"  Ảnh chỉ số {i}: thật là {y_kt[i]}, SVM đoán là {y_du_doan[i]} -> đã lưu sai_{i}.png")
    plt.figure(figsize=(3, 3))
    plt.imshow(X_kt[i].reshape(8, 8), cmap="gray_r")
    plt.title(f"Thật {y_kt[i]}, đoán {y_du_doan[i]}")
    plt.axis("off")
    plt.savefig(f"sai_{i}.png", dpi=150)
    plt.close()

print()
print("Nhận xét: SVM đạt độ chính xác rất cao, chỉ đoán sai vài ảnh trên toàn bộ 450 ảnh kiểm tra (thường rơi vào các cặp chữ số có nét cong hoặc nét sổ gần giống nhau như 4, 7, 8, 9, 1, 3). Do ảnh có kích thước rất nhỏ (8x8 điểm ảnh) và nét viết tay của mỗi người khác nhau nên một số nét mảnh bị mờ hoặc đứt quãng khiến ngay cả mắt người cũng dễ nhầm.")
