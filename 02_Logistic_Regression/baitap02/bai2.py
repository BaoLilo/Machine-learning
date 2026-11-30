import matplotlib.pyplot as plt
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

z = np.linspace(-8, 8, 200)
gia_tri = sigmoid(z)

plt.plot(z, gia_tri)
plt.axhline(0.5, color="gray", linestyle="--")
plt.axvline(0, color="gray", linestyle="--")
plt.xlabel("z")
plt.ylabel("sigmoid(z)")
plt.title("Đồ thị hàm sigmoid")

plt.savefig("sigmoid.png", dpi=150)
plt.show()
print("Đã lưu đồ thị hàm sigmoid thành tệp sigmoid.png.")
