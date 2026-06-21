# 🍱 Canteen AI — Nhận Diện Khay Cơm Căng Tin

Hệ thống nhận diện món ăn tự động trong căng tin sử dụng **CNN (TensorFlow/Keras)** kết hợp **YOLOv8** để phát hiện và tính tiền các món ăn trên khay cơm theo thời gian thực.

---

## 📋 Tổng Quan

Hệ thống chụp ảnh khay cơm qua webcam, nhận diện từng ô món ăn, và tự động tính tổng tiền. Gồm 2 module chính:

- **CNN Model** (`MODEL.h5`): Phân loại 16 món ăn căng tin
- **YOLO Detectors** (`bestca.pt`, `besttrung.pt`): Phát hiện cá trong canh chua và đếm số lượng trứng để tính giá chính xác

---

## 🍽️ Danh Sách Món Ăn Được Nhận Diện (16 class)

| Món | Giá |
|-----|-----|
| 🍚 Cơm trắng | 10.000 ₫ |
| 🫘 Đậu hũ sốt cà | 25.000 ₫ |
| 🐟 Cá hú kho | 30.000 ₫ |
| 🥩 Thịt kho trứng | 30.000 ₫ |
| 🍖 Thịt kho | 25.000 ₫ |
| 🍲 Canh chua có cá | 25.000 ₫ |
| 🥣 Canh chua không cá | 10.000 ₫ |
| 🥓 Sườn nướng | 30.000 ₫ |
| 🥬 Canh rau cải thảo | 7.000 ₫ |
| 🌿 Canh rau muống | 7.000 ₫ |
| 🥕 Rau xào củ sắn | 10.000 ₫ |
| 🫛 Rau xào đậu đũa | 10.000 ₫ |
| 🫛 Rau xào đậu que | 10.000 ₫ |
| 🥦 Rau xào Lagim | 10.000 ₫ |
| 🍳 Trứng chiên | 25.000 ₫ |
| 🍳 Trứng chiên thịt | 25.000 ₫ |

> **Lưu ý tính giá trứng:** Với món trứng chiên, giá nhân theo số lượng trứng (×1, ×2…). Với thịt kho trứng, mỗi trứng thêm tính +6.000 ₫/quả.

---

## 📁 Dataset

Dataset ảnh các món ăn căng tin được lưu trên Google Drive:

🔗 **[Tải Dataset tại đây](https://drive.google.com/drive/folders/1eWacwrtepUfNnmJokSxg3skwSdRPTLEy?usp=drive_link)**

Dataset bao gồm ảnh chụp thực tế từ căng tin, được chia theo từng thư mục tương ứng với tên món ăn (16 class).

---

## 🏋️ Training

Model được train trên **Google Colab** sử dụng GPU.

- Framework: TensorFlow / Keras
- Input size: 224×224 px
- Output: 16 class softmax
- File model đã train: `MODEL.h5`

---

## 🛠️ Cài Đặt

### Yêu cầu

- Python 3.8+
- Webcam (nếu dùng camera live)

### Cài thư viện

```bash
pip install opencv-python pillow tensorflow numpy
```

Nếu muốn dùng thêm module YOLO phát hiện cá và trứng:

```bash
pip install ultralytics
```

---

## 🚀 Chạy Ứng Dụng

```bash
python GUI_FINAL.py
```

---

## 📂 Cấu Trúc File

```
.
├── GUI_FINAL.py       # Giao diện chính
├── MODEL.h5           # CNN model đã train (16 class)
├── bestca.pt          # YOLO model phát hiện cá (optional)
├── besttrung.pt       # YOLO model đếm trứng (optional)
└── README.md
```

> `bestca.pt` và `besttrung.pt` là optional. Nếu không có, ứng dụng vẫn chạy được bằng CNN model.

---

## 🖥️ Hướng Dẫn Sử Dụng

1. **Load Model**: Nhấn `🧠 Load Model` → chọn file `MODEL.h5`
2. **Mở Camera**: Chọn camera index (0, 1, 2…) → nhấn `▶ Start`
3. **Chụp ảnh**: Đặt khay cơm vào khung → nhấn `📷 Chụp`
4. **Scan khay**: Nhấn `🔍 SCAN KHAY` để nhận diện và tính tiền
5. **Hiệu chỉnh vị trí ô** (nếu lệch): Kéo thanh trượt X/Y/Scale bên dưới camera → nhấn `💾 Lưu hiệu chỉnh`
6. **Xuất báo cáo thời gian**: Nhấn `📊 Xuất báo cáo` để xem thống kê tốc độ xử lý

Nếu chưa có model, ứng dụng tự động chạy ở **Demo Mode** (kết quả ngẫu nhiên để test giao diện).

---

## ⏱️ Đo Hiệu Năng

Hệ thống tự động đo và log thời gian xử lý từng bước:

| Bước | Mô tả |
|------|--------|
| Tiền xử lý | Resize, normalize ảnh |
| CNN Inference | Phân loại món ăn |
| YOLO Inference | Phát hiện cá / đếm trứng |
| Hậu xử lý | Vẽ bounding box, tính giá |
| **Tổng** | **End-to-end** |

Nhấn `📊 Xuất báo cáo` để lưu thống kê trung bình / min / max ra file `.txt`.
