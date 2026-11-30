w = 0.078367
b = 0.401752

def du_doan_gia(dien_tich):
    if dien_tich < 35.5 or dien_tich > 117.5:
        print(f"Cảnh báo: Diện tích {dien_tich} m2 nằm ngoài khoảng dữ liệu đã học (35.5 tới 117.5 m2).")
    return w * dien_tich + b

for dien_tich in [60, 80, 200]:
    gia_du_doan = du_doan_gia(dien_tich)
    print(f"Căn {dien_tich} m2 được dự đoán: {gia_du_doan:.3f} tỷ đồng")
