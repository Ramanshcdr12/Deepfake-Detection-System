# Deepfake Detection - Viva Preparation Guide

This document contains the most frequently asked questions during a B.Tech Final Year project evaluation regarding Deepfake Detection. Use this to prepare!

### Q1: What is the objective of this project?
**Answer:** The objective is to build an automated Deepfake Detection System that can accurately classify videos or images as REAL or FAKE. Furthermore, using Grad-CAM, the system provides visual explainability (heatmaps) to show *why* a particular decision was made, bridging the gap between accuracy and interpretability.

### Q2: Why did you choose EfficientNet-B4 over standard architectures like ResNet50 or VGG16?
**Answer:** EfficientNet uniformly scales network depth, width, and resolution using a compound coefficient. As a result, EfficientNet-B4 provides state-of-the-art accuracy (superior to ResNet50) while having significantly fewer parameters and requiring less computational power. This makes inference on videos much faster.

### Q3: How do you handle videos since CNNs typically operate on images?
**Answer:** We process videos by extracting a uniform sequence of frames (e.g., 10 frames per video). For each frame, we use MTCNN to detect and crop the face. The CNN then predicts the probability of the face being fake frame-by-frame, and we implement an aggregation logic (averaging probabilities) to output the final video-level decision.

### Q4: Explain the role of MTCNN in your pipeline.
**Answer:** MTCNN (Multi-task Cascaded Convolutional Networks) is used for facial detection and alignment. Before we feed an image to our EfficientNet model, we must remove irrelevant background noise. MTCNN detects the bounding box of the face and crops it, ensuring our model focuses purely on facial artifacts rather than background inconsistencies.

### Q5: What is Grad-CAM, and why is it in your project?
**Answer:** Grad-CAM (Gradient-weighted Class Activation Mapping) is an explainability technique. It uses the gradients of any target concept (like the 'FAKE' class) flowing into the final convolutional layer to produce a coarse localization map. It highlights the important regions in the image. In deepfakes, it usually highlights the boundaries of the face, eyes, or mouth where synthetic blending artifacts are present.

### Q6: What datasets are suitable for this training?
**Answer:** We designed the pipeline to accept datasets like **FaceForensics++** or **Celeb-DF**. These datasets contain thousands of real videos and their manipulated counterparts generated using algorithms like Deepfakes, Face2Face, and FaceSwap.

### Q7: What evaluation metrics are you using and why?
**Answer:** 
- **Accuracy:** Overall correctness.
- **Precision/Recall:** More important than accuracy because False Negatives (labeling a fake video as real) can be highly dangerous.
- **F1-Score:** Harmonic mean of Precision and Recall.
- **ROC Curve:** Evaluates the trade-off between True Positive Rate and False Positive Rate across different threshold configurations.

### Q8: How is this deployment-ready?
**Answer:** The project is deployed using Streamlit, providing an intuitive dashboard. It accepts real-time inputs (image/video), processes them using our optimized pipeline, and displays the result with confidence scores and Grad-CAM explainability, proving it is robust and user-friendly.
