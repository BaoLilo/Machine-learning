import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv("data/tin_nhan.csv")

bo_dem = CountVectorizer(token_pattern=r"(?u)\S+")
X = bo_dem.fit_transform(df["noi_dung"])
y = df["la_rac"]

mo_hinh = MultinomialNB()
mo_hinh.fit(X, y)

ds_tu = bo_dem.get_feature_names_out()
hieu = mo_hinh.feature_log_prob_[1] - mo_hinh.feature_log_prob_[0]

bang_tu = pd.DataFrame({"tu": ds_tu, "hieu": hieu})

print("5 từ tố cáo tin rác mạnh nhất:")
for _, dong in bang_tu.sort_values("hieu", ascending=False).head(5).iterrows():
    print(f"  {dong['tu']:10s}: {dong['hieu']:+.4f}")

print()
print("5 từ cho thấy tin thường mạnh nhất:")
for _, dong in bang_tu.sort_values("hieu", ascending=True).head(5).iterrows():
    print(f"  {dong['tu']:10s}: {dong['hieu']:+.4f}")
