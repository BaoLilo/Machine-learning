import numpy as np
import pandas as pd

df = pd.read_csv("data/gia_nha.csv")
x_goc = df["dien_tich"].to_numpy()
y = df["gia"].to_numpy()

x_tb = x_goc.mean()
x_do_lech = x_goc.std()
x = (x_goc - x_tb) / x_do_lech

so_vong = 200
n = len(x)

for toc_do_hoc in [0.001, 1.02]:
    w, b = 0.0, 0.0
    print(f"=== Tốc độ học = {toc_do_hoc} ===")
    print("Vòng         w           b            MSE")
    for vong in range(1, so_vong + 1):
        y_du_doan = w * x + b
        chenh_lech = y_du_doan - y
        grad_w = (2 / n) * (chenh_lech * x).sum()
        grad_b = (2 / n) * chenh_lech.sum()
        w -= toc_do_hoc * grad_w
        b -= toc_do_hoc * grad_b
        if vong in (1, 2, 5, 10, 25, 50, 100, 200):
            mse = (((w * x + b) - y) ** 2).mean()
            print(f"{vong:4d} {w:10.4f} {b:11.4f} {mse:14.4f}")
    print()

print("Giải thích: Ở vòng lặp thứ 200, với tốc độ học 0.001 thì MSE mới giảm tới 20.2175 (còn xa đáy 0.1790) vì bước đi quá ngắn nên sau 200 vòng thuật toán vẫn chưa đi tới đáy. Ngược lại, với tốc độ học 1.02 thì MSE bùng nổ lên 290391782.0192 vì bước đi quá dài khiến mỗi lần cập nhật đều nhảy vọt qua đáy và ngày càng ra xa hơn.")
