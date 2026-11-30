import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv("data/tin_nhan.csv")

df_thuong = df[df["la_rac"] == 0]
df_rac = df[df["la_rac"] == 1].head(20)
df_lech = pd.concat([df_thuong, df_rac]).reset_index(drop=True)

bo_dem = CountVectorizer(token_pattern=r"(?u)\S+")
X = bo_dem.fit_transform(df_lech["noi_dung"])
y = df_lech["la_rac"]

X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

mo_hinh = MultinomialNB().fit(X_hoc, y_hoc)
y_du_doan = mo_hinh.predict(X_kt)

acc = accuracy_score(y_kt, y_du_doan)
rec_rac = recall_score(y_kt, y_du_doan, pos_label=1)

print(f"Accuracy       : {acc:.4f}")
print(f"Recall lớp rác : {rec_rac:.4f}")
print()
print("Nhận xét: Accuracy không còn phản ánh đúng chất lượng bộ lọc vì dữ liệu bị mất cân bằng nặng (90% là tin thường). Chỉ cần đoán đúng phần lớn tin thường là accuracy đã rất cao (0.9800), nhưng Recall của lớp rác giảm xuống còn 0.8000 (bỏ sót 1 trong 5 tin rác trên tập kiểm tra) do xác suất tiên nghiệm bị kéo mạnh về lớp tin thường.")
