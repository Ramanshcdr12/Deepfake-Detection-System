import cv2
import torch
import numpy as np
from facenet_pytorch import MTCNN
from PIL import Image

class FaceExtractor:
    def __init__(self, image_size=224, margin=5, device='cpu'):
        """
        Initializes the MTCNN face extractor.
        Margin is reduced to 5 to avoid grabbing confusing background pixels.
        """
        self.image_size = image_size
        self.margin = margin
        self.device = torch.device('cuda' if torch.cuda.is_available() and device == 'cuda' else 'cpu')
        # MTCNN for face detection
        self.mtcnn = MTCNN(
            image_size=image_size,
            margin=margin,
            keep_all=False, # We only want the most prominent face
            device=self.device,
            post_process=False # We handle normalization via torchvision later
        )

    def extract_face_from_image(self, image):
        """
        Extracts face from a single image (PIL Image or Numpy array).
        Returns the cropped PIL Image.
        """
        if isinstance(image, np.ndarray):
            # Convert BGR (OpenCV) to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_pil = Image.fromarray(image_rgb)
        else:
            image_pil = image.convert('RGB')

        # Detect face
        face_tensor = self.mtcnn(image_pil)
        if face_tensor is not None:
            # MTCNN returns CHW tensor, convert back to HWC PIL Image
            face_img = face_tensor.permute(1, 2, 0).byte().cpu().numpy()
            return Image.fromarray(face_img)
        return None

    def extract_face_with_metadata(self, image):
        """
        Detects the most prominent face and returns a resized crop plus the crop
        box in original-image coordinates. This lets the forensic visualizer map
        reconstruction anomalies back onto the uploaded image.
        """
        if isinstance(image, np.ndarray):
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_pil = Image.fromarray(image_rgb)
        else:
            image_pil = image.convert('RGB')

        boxes, _ = self.mtcnn.detect(image_pil)
        if boxes is None or len(boxes) == 0:
            return None, None

        width, height = image_pil.size
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        x1, y1, x2, y2 = boxes[int(np.argmax(areas))]

        pad = max(self.margin, int(0.04 * max(x2 - x1, y2 - y1)))
        x1 = max(0, int(np.floor(x1)) - pad)
        y1 = max(0, int(np.floor(y1)) - pad)
        x2 = min(width, int(np.ceil(x2)) + pad)
        y2 = min(height, int(np.ceil(y2)) + pad)

        face = image_pil.crop((x1, y1, x2, y2)).resize((self.image_size, self.image_size))
        metadata = {
            "box": [x1, y1, x2, y2],
            "imageSize": [width, height],
            "faceSize": [self.image_size, self.image_size],
        }
        return face, metadata

    def extract_frames_from_video(self, video_path, num_frames=10):
        """
        Extracts uniformly distributed frames from a video.
        """
        cap = cv2.VideoCapture(video_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count < 1:
            cap.release()
            return []

        # Calculate step size to get 'num_frames' frames uniformly
        step = max(1, frame_count // num_frames)
        
        frames = []
        count = 0
        success, frame = cap.read()
        
        while success and len(frames) < num_frames:
            if count % step == 0:
                frames.append(frame)
            success, frame = cap.read()
            count += 1
            
        cap.release()
        return frames

    def process_video(self, video_path, num_frames=10):
        """
        Extracts 'num_frames' frames from a video and detects faces.
        Returns a list of cropped face Images (PIL).
        """
        frames = self.extract_frames_from_video(video_path, num_frames)
        faces = []
        for frame in frames:
            face = self.extract_face_from_image(frame)
            if face is not None:
                faces.append(face)
        return faces

if __name__ == "__main__":
    # Test script locally
    # extractor = FaceExtractor()
    # faces = extractor.process_video('path_to_video.mp4', num_frames=5)
    # print(f"Extracted {len(faces)} faces.")
    pass
