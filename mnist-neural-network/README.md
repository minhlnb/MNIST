# MNIST Digit Recognition with ANN

## Cài đặt

```bash
pip install -r requirements.txt
```

## Sử dụng

### 1. Train model
```bash
cd src
python train.py
```

### 2. Test với MNIST dataset
```bash
python test.py
```

### 3. Test với ảnh tự vẽ

#### Cách 1: Vẽ trực tiếp bằng chuột
```bash
python create_test_image.py
# Vẽ chữ số → nhấn 's' để lưu → nhấn 'q' để thoát
python predict_custom.py
```

#### Cách 2: Sử dụng ảnh có sẵn
```bash
python predict_custom.py path/to/your/digit_image.png
```

**Lưu ý về ảnh:**
- Ảnh nên có nền trắng, chữ đen (hoặc ngược lại)
- Chữ số chiếm phần lớn ảnh
- Format: PNG, JPG, hoặc bất kỳ format ảnh nào

### 4. Chạy Keras version (đơn giản)
```bash
cd ..
python mnist_ann.py
```

## Cấu trúc project

```
mnist-neural-network/
├── src/
│   ├── model.py              # Định nghĩa ANN
│   ├── train.py              # Train model
│   ├── test.py               # Test với MNIST
│   ├── predict_custom.py     # Dự đoán ảnh tự thêm
│   └── create_test_image.py  # Vẽ ảnh test
├── data/
│   ├── MNIST/                # MNIST dataset (tự động tải)
│   └── custom_test/          # Ảnh test của bạn
├── models/
│   └── mnist_ann.pth         # Model đã train
└── evaluation/
    └── *.png                 # Kết quả đánh giá
```