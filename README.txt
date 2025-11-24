Facial Recognition – Real & Fake Face Detection Using CNN + Constraint
Filtering Algorithm

Overview: This project detects real vs fake (spoof) faces using a
Convolutional Neural Network (CNN) and a Constraint Filtering Algorithm.
Fake faces include printed photos, mobile screen replays, and deepfake
videos.

Features: - Face detection (OpenCV/MTCNN) - CNN classification -
Constraint Filtering Algorithm - Training & evaluation pipeline - Works
for both images and videos

Dataset Structure: dataset/ train/ real/ fake/ val/ real/ fake/ test/
real/ fake/

Preprocessing Steps: 1. Detect face 2. Crop to 224x224 3. Normalize
pixels 4. Apply augmentations 5. Convert video into frame sequences

CNN Architecture: - 4 convolution blocks - Global average pooling -
Dense + dropout - Softmax output - Adam optimizer

Constraint Filtering Algorithm: Checks: - Temporal consistency - Motion
using optical flow - Texture analysis - Optional depth/RPPG

Training Command: python train_cnn.py –data dataset/train –val
dataset/val –epochs 50

Image Detection: python detect_image.py –image img.jpg –model
best_model.h5

Video/Webcam Detection: python detect_stream.py –model best_model.h5
–source 0

Evaluation Metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC

Requirements: Python 3.8+, TensorFlow/PyTorch, OpenCV, NumPy,
scikit-learn, scikit-image, MTCNN

Folder Structure: project/ ├── README.md ├── train_cnn.py ├──
detect_stream.py ├── detect_image.py ├── constraint_filtering.py ├──
models/ ├── dataset/ └── utils/

License: MIT License
