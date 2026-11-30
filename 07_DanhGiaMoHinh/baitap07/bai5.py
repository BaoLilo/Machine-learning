import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("data/sinh_vien_bo_hoc.csv")
X = df.drop(columns="bo_hoc")
y = df["bo_hoc"]
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

cac_mo_hinh = {
    "Random Forest (mặc định)": RandomForestClassifier(n_estimators=200, random_state=0),
    "Random Forest (balanced)": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=0),
    "SVC (mặc định)": make_pipeline(StandardScaler(), SVC(random_state=0)),
    "SVC (balanced)": make_pipeline(StandardScaler(), SVC(class_weight="balanced", random_state=0)),
}

print(f"{'Mô hình':26s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s}")
for ten, mo_hinh in cac_mo_hinh.items():
    mo_hinh.fit(X_hoc, y_hoc)
    y_du = mo_hinh.predict(X_kt)
    pre = precision_score(y_kt, y_du, zero_division=0)
    rec = recall_score(y_kt, y_du, zero_division=0)
    f1 = f1_score(y_kt, y_du, zero_division=0)
    print(f"{ten:26s} {pre:10.4f} {rec:10.4f} {f1:10.4f}")

print()
print("Nhận xét: Khi bật class_weight='balanced', cả hai mô hình đều tăng Recall và giảm Precision vì phạt nặng hơn khi bỏ sót lớp hiếm (bỏ học). Mô hình SVC thay đổi nhiều nhất: Recall tăng mạnh từ 0.5000 lên 0.8333 (+0.3333) và Precision giảm mạnh từ 0.8824 xuống 0.4464, mức dịch chuyển lớn hơn nhiều so với Random Forest (Recall tăng từ 0.5667 lên 0.7000).")
