# BÁO CÁO THỰC HÀNH HỌC MÁY ỨNG DỤNG

Kho lưu trữ mã nguồn và kết quả các bài thực hành môn **Học máy ứng dụng (Applied Machine Learning)**, gồm đầy đủ 9 buổi thực hành (54 bài tập) đã được chuẩn hóa theo đúng yêu cầu từng bài lab.

## 1. Thông tin sinh viên &amp; Học phần

- **Họ và tên:** Châu Gia Bảo
- **Mã số sinh viên:** 2474802010021
- **Khóa:** K30 (Niên khóa 2024 - 2028)
- **Khoa:** Công nghệ Thông tin - Trường Đại học Văn Lang
- **Giảng viên hướng dẫn:** ThS. Nguyễn Thái Anh
- **Năm học:** 2026 - 2027

## 2. Danh sách các bài thực hành

| Lab | Thư mục | Chủ đề | Dữ liệu sử dụng |
| :-- | :-- | :-- | :-- |
| Lab 01 | `01_Linear_Regression` | Hồi quy tuyến tính | `data/gia_nha.csv` |
| Lab 02 | `02_Logistic_Regression` | Hồi quy logistic | `data/sinh_vien.csv` |
| Lab 03 | `03_Naive_Bayes` | Naive Bayes | `data/sinh_vien.csv`, `data/tin_nhan.csv` |
| Lab 04 | `04_KNN` | K láng giềng gần nhất (KNN) | `data/gia_nha.csv`, `data/hai_vang_trang.csv`, `data/sinh_vien_mo_rong.csv` |
| Lab 05 | `05_DecisionTree_RandomForest` | Cây quyết định &amp; Rừng ngẫu nhiên | `data/gia_nha.csv`, `data/khach_vay.csv` |
| Lab 06 | `06_SVM` | Máy vectơ hỗ trợ (SVM) | `data/hai_vang_trang.csv`, `load_digits` |
| Lab 07 | `07_DanhGiaMoHinh` | Đánh giá mô hình | `data/sinh_vien_bo_hoc.csv`, `data/gia_nha.csv`, `load_digits` |
| Lab 08 | `08_KMeans` | Phân cụm K-Means &amp; DBSCAN | `data/khach_hang.csv`, `data/hai_vang_trang.csv`, `data/anh_mau.png`, `load_digits` |
| Lab 09 | `09_MLP` | Mạng nơ-ron nhiều lớp (MLP) | `data/xor.csv`, `data/hai_vang_trang.csv`, `data/gia_nha.csv`, `data/sinh_vien_mo_rong.csv`, `load_digits` |

## 3. Cấu trúc thư mục

```text
Machine-learning/
├── README.md
├── 01_Linear_Regression/
│   ├── data/
│   │   └── gia_nha.csv
│   ├── baitap01/
│   │   └── bai1.py ... bai6.py
│   └── bai2.png
├── 02_Logistic_Regression/
│   ├── data/
│   │   └── sinh_vien.csv
│   ├── baitap02/
│   │   └── bai1.py ... bai6.py
│   └── sigmoid.png
├── 03_Naive_Bayes/
│   ├── data/
│   │   ├── sinh_vien.csv
│   │   └── tin_nhan.csv
│   └── baitap03/
│       └── bai1.py ... bai6.py
├── 04_KNN/
│   ├── data/
│   │   ├── gia_nha.csv
│   │   ├── hai_vang_trang.csv
│   │   └── sinh_vien_mo_rong.csv
│   └── baitap04/
│       └── bai1.py ... bai6.py
├── 05_DecisionTree_RandomForest/
│   ├── data/
│   │   ├── gia_nha.csv
│   │   └── khach_vay.csv
│   ├── baitap05/
│   │   └── bai1.py ... bai6.py
│   └── cay_nam_la.png
├── 06_SVM/
│   ├── data/
│   │   └── hai_vang_trang.csv
│   ├── baitap06/
│   │   └── bai1.py ... bai6.py
│   └── sai_*.png
├── 07_DanhGiaMoHinh/
│   ├── data/
│   │   ├── gia_nha.csv
│   │   └── sinh_vien_bo_hoc.csv
│   ├── baitap07/
│   │   └── bai1.py ... bai6.py
│   └── roc.png
├── 08_KMeans/
│   ├── data/
│   │   ├── anh_mau.png
│   │   ├── hai_vang_trang.csv
│   │   └── khach_hang.csv
│   ├── baitap08/
│   │   └── bai1.py ... bai6.py
│   ├── anh_goc.png
│   ├── anh_16_mau.png
│   ├── anh_mau_goc.png
│   └── anh_mau_16_mau.png
└── 09_MLP/
    ├── data/
    │   ├── gia_nha.csv
    │   ├── hai_vang_trang.csv
    │   ├── sinh_vien_mo_rong.csv
    │   └── xor.csv
    ├── baitap09/
    │   └── bai1.py ... bai6.py
    └── toc_do_hoc.png
```

## 4. Hướng dẫn chạy mã nguồn

### Yêu cầu môi trường
- Python 3.9+
- Các thư viện: `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `pillow`

Cài đặt nhanh các thư viện cần thiết:

```bash
pip install numpy pandas matplotlib scikit-learn pillow
```

### Quy tắc chạy từng bài
Luôn đứng tại **thư mục gốc của từng bài lab** (không `cd` vào `baitap0X`) để đường dẫn tương đối `data/...` hoạt động đúng:

```bash
cd 01_Linear_Regression
python3 baitap01/bai1.py
```

Tương tự cho các lab từ `02_Logistic_Regression` đến `09_MLP` với lệnh `python3 baitap0X/baiY.py`.
