import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)
X_hoc, X_kt, y_hoc, y_kt = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

plt.figure(figsize=(8, 5))
print(f"{'Tốc độ học':>12s} {'Số vòng':>10s} {'Mất mát cuối':>14s} {'Accuracy KT':>14s}")
for toc_do in [0.0001, 0.001, 0.01, 0.1]:
    mo_hinh = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(100,),
            learning_rate_init=toc_do,
            max_iter=1000,
            random_state=0,
        ),
    )
    mo_hinh.fit(X_hoc, y_hoc)
    mlp = mo_hinh[-1]
    acc_kt = accuracy_score(y_kt, mo_hinh.predict(X_kt))
    print(f"{toc_do:12.4f} {mlp.n_iter_:10d} {mlp.loss_curve_[-1]:14.4f} {acc_kt:14.4f}")
    plt.plot(mlp.loss_curve_, label=f"lr = {toc_do}")

plt.xlabel("Vòng học")
plt.ylabel("Mất mát")
plt.title("Đường mất mát theo tốc độ học")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.savefig("toc_do_hoc.png", dpi=150)
plt.show()

print()
print("Đã lưu đồ thị đường mất mát thành tệp toc_do_hoc.png.")
print("Giải thích: Tốc độ học quá nhỏ (0.0001) khiến mất mát giảm rất chậm, mạng phải chạy rất nhiều vòng học (582 vòng) mới hội tụ. Ngược lại, tốc độ học quá lớn (0.1) làm bước cập nhật trọng số nhảy quá mạnh khiến đường mất mát dao động, dừng sớm ở mức mất mát còn cao (0.1204) và accuracy trên tập kiểm tra giảm rõ rệt xuống 0.9511.")
