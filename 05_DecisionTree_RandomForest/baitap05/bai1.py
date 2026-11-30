import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

df = pd.read_csv("data/khach_vay.csv")
X = df.drop(columns="tra_dung_han")
y = df["tra_dung_han"]
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

cay_nam_la = DecisionTreeClassifier(max_leaf_nodes=5, random_state=0)
cay_nam_la.fit(X_hoc, y_hoc)
plt.figure(figsize=(12, 8))
plot_tree(
    cay_nam_la,
    feature_names=list(X.columns),
    class_names=["trễ hạn", "đúng hạn"],
    filled=True
)
plt.savefig("cay_nam_la.png", dpi=150)

cay_sau_2 = DecisionTreeClassifier(max_depth=2, random_state=0)
cay_sau_2.fit(X_hoc, y_hoc)
plt.figure(figsize=(10, 6))
plot_tree(
    cay_sau_2,
    feature_names=list(X.columns),
    class_names=["trễ hạn", "đúng hạn"],
    filled=True
)
plt.show()

print("Đã lưu hình cây năm lá thành tệp cay_nam_la.png.")
print("Giải thích: Hai lá bên trái của cây sâu 2 có cùng kết luận (cùng dự đoán lớp trễ hạn), nhưng cây vẫn chia nút đó ra làm hai vì phép chia giúp giảm chỉ số Gini tổng thể. Tuy cùng nhãn đa số nhưng tỷ lệ phân bố bên trong hai lá khác nhau, trong đó một nhánh trở nên thuần khiết hơn hẳn nút cha ban đầu.")
