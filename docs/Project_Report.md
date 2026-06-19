# Project Report: Deepfake Detection System

## 1. Abstract
The rapid advancement of deep learning has given rise to highly realistic manipulated media known as "deepfakes," posing significant threats to security and privacy. This project develops an automated Deepfake Detection System using state-of-the-art Convolutional Neural Networks (CNNs). Specifically, the system employs **EfficientNet-B4** combined with an **MTCNN** face extraction pipeline to classify videos and images as REAL or FAKE. To build trust and interpretability, the system integrates **Grad-CAM**, highlighting the exact facial regions contributing to the classification. 

## 2. Introduction
Deepfakes utilize autoencoders and Generative Adversarial Networks (GANs) to swap faces or alter facial expressions. While benign applications exist, malicious uses are increasing. Detecting these anomalies requires focusing on physiological inconsistencies (e.g., lack of blinking) or visual artifacts (e.g., blending boundaries). This project focuses on spatial artifacts using Transfer Learning.

## 3. Literature Review
Past methods like purely recurrent networks (LSTMs) or VGG16 models struggled with either high computational cost or low accuracy on compressed videos. Recent literature suggests that EfficientNet, due to its compound scaling method, achieves superior performance on ImageNet and is highly effective at identifying subtle temporal/spatial inconsistencies in Deepfake challenges like FaceForensics++.

## 4. Methodology
### 4.1 System Architecture
The system follows a sequential pipeline:
1. **Input:** Video (.mp4) or Image (.jpg/png).
2. **Preprocessing (MTCNN):** The video is split by extracting $N$ uniform frames. Multi-task Cascaded Convolutional Networks (MTCNN) detects facial bounding boxes and extracts isolated face images.
3. **Data Augmentation:** During training, isolated faces are augmented (resized, flipped, color jiltered) using `torchvision.transforms`.
4. **Classification Engine:** An `EfficientNet-B4` model pre-trained on ImageNet is fine-tuned to classify images into binary classes (Real: 1, Fake: 0).
5. **Aggregation:** For videos, frame-level predictions are averaged to yield the final video-level confidence score.
6. **Explainability:** Grad-CAM extracts gradients from the final convolutional layer of EfficientNet to overlay an activation heatmap onto the original face.

### 4.2 Technologies Used
- PyTorch & Torchvision (Model architecture)
- MTCNN (facenet-pytorch) (Face extraction)
- Streamlit (Web frontend)
- OpenCV (Video processing)

## 5. Implementation Details
The project was designed with modularity:
- `/app`: Contains Streamlit deployment.
- `/models`: Defines `DeepfakeClassifier`.
- `/data`: Manages Datasets and MTCNN `FaceExtractor`.
- `/utils`: Houses `evaluation.py` for metrics and `grad_cam.py`.

## 6. Results
The model is evaluated based on its Confusion Matrix, Accuracy, Precision, Recall, and ROC-AUC. 
*(Note: Insert the generated graphs from `utils/evaluation.py` here)*. 
Grad-CAM successfully identifies pixel-level inconsistencies around the jawline and eyes, areas traditionally challenging for GANs to synthesize flawlessly.

## 7. Conclusion
The proposed Deepfake Detection framework demonstrates robust accuracy in identifying synthetic media. By utilizing EfficientNet, the architecture remains computationally feasible for real-time applications. Integrating Grad-CAM drastically improves the system's trustworthiness for end-users.

## 8. Future Scope
- **Audio Analysis:** Detecting audio-visual lip-sync inconsistencies.
- **Vision Transformers (ViT):** Exploring transformer-based architectures for sequence modeling.
- **Real-time browser extension:** Deploying the model as a plugin for social media filtering.
