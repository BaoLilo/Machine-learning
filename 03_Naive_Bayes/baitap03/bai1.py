def bayes_ba_nhanh(tien_nghiem, kha_nang):
    mau_so = sum(t * k for t, k in zip(tien_nghiem, kha_nang))
    return [(t * k) / mau_so for t, k in zip(tien_nghiem, kha_nang)]

nhom = ["Học đều", "Học dồn", "Ít học"]
tien_nghiem = [0.50, 0.30, 0.20]
kha_nang = [0.95, 0.70, 0.30]

hau_nghiem = bayes_ba_nhanh(tien_nghiem, kha_nang)

for ten, xac_suat in zip(nhom, hau_nghiem):
    print(f"Xác suất bạn đó thuộc nhóm {ten:7s}: {xac_suat:.4f}")

print()
print(f"Tổng ba xác suất: {sum(hau_nghiem):.4f}")
print("Nhận xét: Tổng ba xác suất hậu nghiệm bằng đúng 1.0000. Bạn đã qua môn có khả năng cao nhất thuộc nhóm Học đều (63.76%) vì nhóm này vừa chiếm tỷ lệ đông nhất vừa có tỷ lệ qua môn cao nhất.")
