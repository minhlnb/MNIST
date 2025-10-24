import cv2
import numpy as np
import os

# Tạo canvas trắng
canvas = np.ones((280, 280), dtype=np.uint8) * 255
drawing = False

def draw(event, x, y, flags, param):
    global drawing
    
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            cv2.circle(canvas, (x, y), 15, 0, -1)  # Vẽ đen
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False

print("Hướng dẫn:")
print("- Vẽ chữ số bằng chuột")
print("- Nhấn 's' để lưu ảnh")
print("- Nhấn 'c' để xóa và vẽ lại")
print("- Nhấn 'q' để thoát")

cv2.namedWindow('Draw Digit')
cv2.setMouseCallback('Draw Digit', draw)

while True:
    cv2.imshow('Draw Digit', canvas)
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('s'):
        # Lưu ảnh
        os.makedirs('../data/custom_test', exist_ok=True)
        output_path = '../data/custom_test/my_digit.png'
        cv2.imwrite(output_path, canvas)
        print(f"Đã lưu ảnh vào: {output_path}")
        print("Chạy: python predict_custom.py để dự đoán")
        
    elif key == ord('c'):
        # Xóa canvas
        canvas[:] = 255
        
    elif key == ord('q'):
        break

cv2.destroyAllWindows()
