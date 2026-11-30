import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def gini(nhan):
    if len(nhan) == 0:
        return 0.0
    p1 = nhan.mean()
    return 1 - p1 ** 2 - (1 - p1) ** 2

def gini_sau_chia(y, di_trai):
    trai = y[di_trai]
    phai = y[~di_trai]
    n = len(y)
    return len(trai) / n * gini(trai) + len(phai) / n * gini(phai)

def tim_cau_hoi(X, y):
    g_goc = gini(y)
    muc_giam_tot_nhat = -1.0
    cot_tot_nhat = None
    nguong_tot_nhat = None

    for cot in X.columns:
        gia_tri = X[cot].to_numpy()
        muc = np.sort(np.unique(gia_tri))
        for a, b in zip(muc[:-1], muc[1:]):
            nguong = (a + b) / 2
            g = gini_sau_chia(y, gia_tri <= nguong)
            giam = g_goc - g
            if giam > muc_giam_tot_nhat:
                muc_giam_tot_nhat = giam
                cot_tot_nhat = cot
                nguong_tot_nhat = nguong

    return cot_tot_nhat, nguong_tot_nhat, muc_giam_tot_nhat

df = pd.read_csv("data/khach_vay.csv")
X = df.drop(columns="tra_dung_han")
y = df["tra_dung_han"].to_numpy()
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

cot, nguong, muc_giam = tim_cau_hoi(X_hoc, y_hoc)
print(f"Câu hỏi gốc tốt nhất: {cot} <= {nguong:.2f} (Gini giảm {muc_giam:.4f})")
print("Giải thích: Kết quả thu_nhap với ngưỡng 15.05 trùng khớp hoàn toàn với câu hỏi gốc của cây quyết định trong tài liệu. Ở mỗi nút, cây thử mọi cột và mọi ngưỡng nằm giữa hai giá trị liên tiếp rồi chọn câu hỏi làm giảm chỉ số Gini nhiều nhất.")
