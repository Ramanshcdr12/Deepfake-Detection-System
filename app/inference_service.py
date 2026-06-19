import base64
import io
import json
import os
import tempfile
from typing import Dict, Optional

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

from data.preprocess import FaceExtractor
from models.autoencoder import ConvolutionalAutoencoder
from models.cnn_model import DeepfakeClassifier
from utils.anomaly_localization import analyze_reconstruction
from utils.grad_cam import get_grad_cam_image


class InferenceService:
    """Model-backed inference service used by both UI and API layers."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_config = self._load_model_config()
        self.model = self._load_model()
        self.autoencoder, self.autoencoder_ready = self._load_autoencoder()
        self.extractor = FaceExtractor()
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
        self.ae_transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ]
        )
        self.threshold = self._load_threshold()
        self.temperature = self._load_temperature()

    def _load_model(self):
        model = DeepfakeClassifier(
            model_name=self.model_config["backbone"],
            pretrained=False,
            num_classes=1,
            hidden_dim=self.model_config["hidden_dim"],
            dropout_head=self.model_config["dropout_head"],
            dropout_mid=self.model_config["dropout_mid"],
        )

        weights_path = "models/weights/best_model_fake_recall.pth"
        compatibility_path = "models/weights/best_model_bce.pth"
        fallback_path = "models/weights/efficientnet_b4_deepfake.pth"

        if os.path.exists(weights_path):
            model.load_state_dict(torch.load(weights_path, map_location=self.device))
        elif os.path.exists(compatibility_path):
            if not self.model_config.get("fake_positive_head", False):
                raise RuntimeError(
                    "Existing best_model_bce.pth was trained with the old REAL-positive label mapping. "
                    "Retrain with train.py to create best_model_fake_recall.pth before using inference."
                )
            model.load_state_dict(torch.load(compatibility_path, map_location=self.device))
        elif os.path.exists(fallback_path):
            state_dict = torch.load(fallback_path, map_location=self.device)
            try:
                model.load_state_dict(state_dict)
            except RuntimeError as exc:
                raise RuntimeError(
                    "Legacy weights were found but are incompatible with the current one-logit FAKE-positive head."
                ) from exc
        else:
            raise FileNotFoundError("No model weights were found in models/weights.")

        model.to(self.device)
        model.eval()
        return model

    def _load_autoencoder(self):
        model = ConvolutionalAutoencoder()
        weights_path = "models/weights/autoencoder_real_faces.pth"
        if os.path.exists(weights_path):
            state_dict = torch.load(weights_path, map_location=self.device)
            if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()
            return model, True

        model.to(self.device)
        model.eval()
        return model, False

    def _load_model_config(self):
        default_config = {
            "backbone": "efficientnet_b4",
            "hidden_dim": 512,
            "dropout_head": 0.35,
            "dropout_mid": 0.25,
        }
        threshold_path = "models/metrics/best_threshold.json"
        if os.path.exists(threshold_path):
            try:
                with open(threshold_path, "r", encoding="utf-8") as handle:
                    metadata = json.load(handle)
                return {
                    "backbone": metadata.get("backbone", default_config["backbone"]),
                    "hidden_dim": int(metadata.get("hidden_dim", default_config["hidden_dim"])),
                    "dropout_head": float(metadata.get("dropout_head", default_config["dropout_head"])),
                    "dropout_mid": float(metadata.get("dropout_mid", default_config["dropout_mid"])),
                    "fake_positive_head": metadata.get("label_mapping", {}).get("FAKE") == 1,
                }
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass
        default_config["fake_positive_head"] = False
        return default_config

    def _load_threshold(self):
        threshold_path = "models/metrics/best_threshold.json"
        if os.path.exists(threshold_path):
            try:
                with open(threshold_path, "r", encoding="utf-8") as handle:
                    tuned_threshold = float(json.load(handle).get("threshold", 0.5))
                # The saved threshold was optimized for extreme fake recall, which
                # can label normal real faces as fake. Use a conservative floor for
                # the public forensic app and retrain/recalibrate to lower it safely.
                return max(0.5, tuned_threshold)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass
        return 0.5

    def _load_temperature(self):
        threshold_path = "models/metrics/best_threshold.json"
        if os.path.exists(threshold_path):
            try:
                with open(threshold_path, "r", encoding="utf-8") as handle:
                    return float(json.load(handle).get("temperature", 1.0))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass
        return 1.0

    def _sigmoid_with_temperature(self, output):
        return torch.sigmoid(output / max(self.temperature, 1e-3))

    def analyze_image_bytes(self, file_bytes: bytes) -> Dict:
        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        face_pil, face_metadata = self.extractor.extract_face_with_metadata(image)
        if face_pil is None:
            face_pil = self.extractor.extract_face_from_image(image)
        if face_pil is None:
            raise ValueError("No face detected in the uploaded image.")

        input_tensor = self.transform(face_pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(input_tensor)
            classifier_probability = self._sigmoid_with_temperature(output).item()

        forensic_payload = self._run_autoencoder_forensics(face_pil, face_metadata)
        probability = self._fuse_forensic_probability(
            classifier_probability,
            forensic_payload["anomalyScore"],
            len(forensic_payload.get("regions", [])),
        )

        result = self._build_result(
            probability=probability,
            source="Autoencoder forensic image analysis",
            summary_real="The uploaded face stayed below the tuned fake-risk threshold and reconstruction residuals are limited.",
            summary_fake="The uploaded face crossed the tuned fake-risk threshold; suspicious regions are derived from autoencoder reconstruction error.",
        )
        if not self.autoencoder_ready:
            result["summary"] = (
                result["summary"]
                + " Autoencoder weights are not trained yet, so reconstruction visuals are shown as a deterministic preview and do not change the final verdict."
            )
        result["classifierFakeProbability"] = round(classifier_probability * 100, 2)
        result["forensicAnalysis"] = forensic_payload
        result["explainabilityImage"] = self._generate_grad_cam(face_pil, input_tensor)
        return result

    def analyze_video_bytes(self, file_bytes: bytes, filename: str, num_frames: int = 12) -> Dict:
        suffix = os.path.splitext(filename)[1] or ".mp4"
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_file.write(file_bytes)
                temp_path = temp_file.name

            faces = self.extractor.process_video(temp_path, num_frames=num_frames)
            if not faces:
                raise ValueError("No faces were detected in the uploaded video.")

            tensor_faces = [self.transform(face) for face in faces]
            video_tensor = torch.stack(tensor_faces).unsqueeze(0).to(self.device)

            with torch.no_grad():
                output = self.model.forward_video(video_tensor)
                probability = self._sigmoid_with_temperature(output).item()

            result = self._build_result(
                probability=probability,
                source=f"{len(faces)} frames analyzed",
                summary_real="The sampled video frames stayed below the tuned fake-risk threshold.",
                summary_fake="The sampled video frames crossed the tuned fake-risk threshold.",
            )
            result["explainabilityImage"] = self._generate_grad_cam(
                faces[0],
                tensor_faces[0].unsqueeze(0).to(self.device),
            )
            return result
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    def _build_result(self, probability: float, source: str, summary_real: str, summary_fake: str) -> Dict:
        fake_probability = probability
        pred_class = 1 if fake_probability >= self.threshold else 0
        label = "FAKE" if pred_class == 1 else "REAL"
        confidence = (fake_probability if pred_class == 1 else (1.0 - fake_probability)) * 100

        return {
            "prediction": label,
            "confidence": round(confidence, 2),
            "fakeProbability": round(fake_probability * 100, 2),
            "realProbability": round((1.0 - fake_probability) * 100, 2),
            "summary": summary_real if label == "REAL" else summary_fake,
            "source": source,
            "threshold": self.threshold,
        }

    def _fuse_forensic_probability(self, classifier_probability: float, anomaly_score: float, region_count: int) -> float:
        if not self.autoencoder_ready:
            return float(np.clip(classifier_probability, 0.0, 0.995))

        anomaly_probability = np.clip((anomaly_score - 0.28) / 0.46, 0.0, 1.0)
        region_boost = min(region_count, 4) * 0.035
        ae_weight = 0.38
        fused = (1.0 - ae_weight) * classifier_probability + ae_weight * anomaly_probability + region_boost
        return float(np.clip(fused, 0.0, 0.995))

    def _run_autoencoder_forensics(self, face_pil: Image.Image, face_metadata: Optional[Dict]) -> Dict:
        original_face = np.array(face_pil.resize((224, 224))).astype(np.uint8)
        input_tensor = self.ae_transform(face_pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if self.autoencoder_ready:
                reconstructed = self.autoencoder(input_tensor).squeeze(0).detach().cpu()
                reconstructed_face = (reconstructed.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
                reconstruction_mode = "trained_convolutional_autoencoder"
            else:
                reconstructed_face = self._classical_reconstruction_proxy(original_face)
                reconstruction_mode = "untrained_autoencoder_fallback"

        forensic_payload = analyze_reconstruction(
            original_face=original_face,
            reconstructed_face=reconstructed_face,
            face_metadata=face_metadata,
        )
        forensic_payload["reconstructionMode"] = reconstruction_mode
        forensic_payload["autoencoderWeightsLoaded"] = self.autoencoder_ready
        return forensic_payload

    def _classical_reconstruction_proxy(self, original_face: np.ndarray) -> np.ndarray:
        """
        Conservative fallback used before real-face autoencoder weights are trained.
        It is intentionally smooth and deterministic, never random, so residuals still
        come from pixel reconstruction differences during demos.
        """
        import cv2

        smooth = cv2.bilateralFilter(original_face, d=9, sigmaColor=42, sigmaSpace=42)
        smooth = cv2.GaussianBlur(smooth, (3, 3), 0)
        return smooth

    def _generate_grad_cam(self, face_pil: Image.Image, input_tensor: torch.Tensor) -> Optional[str]:
        try:
            face_np_resized = np.array(face_pil.resize((224, 224)))
            grad_cam_img, _ = get_grad_cam_image(self.model, input_tensor, face_np_resized)
            grad_cam_pil = Image.fromarray(grad_cam_img)
            buffer = io.BytesIO()
            grad_cam_pil.save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
            return f"data:image/png;base64,{encoded}"
        except Exception:
            return None
