import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from model import ANN
import os

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model
model = ANN().to(device)
model.load_state_dict(torch.load('../models/mnist_ann.pth'))
model.eval()

def preprocess_image(image_path):
    """
    Tiền xử lý ảnh để phù hợp với MNIST format:
    - Chuyển sang grayscale
    - Resize về 28x28
    - Đảo màu (nếu cần - MNIST có nền đen, chữ trắng)
    - Chuẩn hóa
    """
    # Đọc ảnh
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        raise ValueError(f"Không thể đọc ảnh: {image_path}")
    
    # Resize về 28x28
    img = cv2.resize(img, (28, 28))
    
    # Đảo màu nếu nền trắng (MNIST cần nền đen, chữ trắng)
    if np.mean(img) > 127:
        img = 255 - img
    
    # Chuẩn hóa về [0, 1]
    img = img.astype('float32') / 255.0
    
    # Áp dụng cùng normalization như MNIST
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    img_tensor = transform(img).unsqueeze(0)  # Thêm batch dimension
    
    return img_tensor, img

def predict_digit(image_path):
    """Dự đoán chữ số từ ảnh"""
    # Tiền xử lý
    img_tensor, img_original = preprocess_image(image_path)
    
    # Dự đoán
    with torch.no_grad():
        img_tensor = img_tensor.to(device)
        output = model(img_tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted_digit = output.argmax(1).item()
        confidence = probabilities[0][predicted_digit].item() * 100
    
    return predicted_digit, confidence, img_original, probabilities[0].cpu().numpy()

def predict_and_visualize(image_path):
    """Dự đoán và hiển thị kết quả"""
    predicted, confidence, img, probs = predict_digit(image_path)
    
    # Tạo visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Hiển thị ảnh
    ax1.imshow(img, cmap='gray')
    ax1.set_title(f'Predicted: {predicted}\nConfidence: {confidence:.2f}%', fontsize=14)
    ax1.axis('off')
    
    # Hiển thị xác suất cho tất cả các số
    ax2.bar(range(10), probs * 100)
    ax2.set_xlabel('Digit')
    ax2.set_ylabel('Probability (%)')
    ax2.set_title('Prediction Probabilities')
    ax2.set_xticks(range(10))
    
    plt.tight_layout()
    
    # Lưu kết quả
    output_path = os.path.join('../evaluation', f'custom_pred_{os.path.basename(image_path)}')
    plt.savefig(output_path, bbox_inches='tight')
    print(f"Saved prediction to {output_path}")
    plt.show()
    
    return predicted, confidence

# Test với một ảnh
if __name__ == "__main__":
    # Ví dụ sử dụng
    test_image = "../data/custom_test/my_digit.png"
    
    if os.path.exists(test_image):
        predicted, confidence = predict_and_visualize(test_image)
        print(f"\nPrediction: {predicted}")
        print(f"Confidence: {confidence:.2f}%")
    else:
        print(f"Vui lòng tạo thư mục '../data/custom_test/' và thêm ảnh 'my_digit.png' để test")
        print("\nHoặc chạy:")
        print("python predict_custom.py path/to/your/image.png")
