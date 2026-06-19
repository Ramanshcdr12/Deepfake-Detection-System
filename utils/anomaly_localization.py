import base64
import io
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw


@dataclass
class ForensicMaps:
    original_face: np.ndarray
    reconstructed_face: np.ndarray
    error_map: np.ndarray
    normalized_error: np.ndarray
    high_mask: np.ndarray
    medium_mask: np.ndarray
    regions: List[Dict]
    anomaly_score: float


def image_to_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def np_rgb_to_base64(array: np.ndarray) -> str:
    return image_to_base64(Image.fromarray(np.clip(array, 0, 255).astype(np.uint8)))


def robust_normalize(error_map: np.ndarray) -> np.ndarray:
    low = float(np.percentile(error_map, 5))
    high = float(np.percentile(error_map, 99.2))
    if high <= low:
        return np.zeros_like(error_map, dtype=np.float32)
    normalized = (error_map - low) / (high - low)
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


def build_masks(normalized_error: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    smoothed = cv2.GaussianBlur(normalized_error, (0, 0), sigmaX=1.6, sigmaY=1.6)
    high_threshold = max(0.58, float(np.percentile(smoothed, 94)))
    medium_threshold = max(0.36, float(np.percentile(smoothed, 86)))

    high_mask = (smoothed >= high_threshold).astype(np.uint8) * 255
    medium_mask = (smoothed >= medium_threshold).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    high_mask = cv2.morphologyEx(high_mask, cv2.MORPH_OPEN, kernel)
    high_mask = cv2.morphologyEx(high_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    medium_mask = cv2.morphologyEx(medium_mask, cv2.MORPH_OPEN, kernel)
    medium_mask = cv2.morphologyEx(medium_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return high_mask, medium_mask, high_threshold, medium_threshold


def extract_regions(normalized_error: np.ndarray, high_mask: np.ndarray, medium_mask: np.ndarray) -> List[Dict]:
    regions = []
    height, width = normalized_error.shape
    min_area = max(35, int(height * width * 0.0025))

    combined = np.maximum(high_mask, medium_mask)
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        epsilon = 0.015 * cv2.arcLength(contour, True)
        contour = cv2.approxPolyDP(contour, epsilon, True)
        x, y, w, h = cv2.boundingRect(contour)
        region_error = normalized_error[y : y + h, x : x + w]
        mask = np.zeros_like(normalized_error, dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=-1)
        masked_scores = normalized_error[mask > 0]
        if masked_scores.size == 0:
            continue

        mean_score = float(np.mean(masked_scores))
        peak_score = float(np.max(masked_scores))
        severity = "high" if peak_score >= 0.72 or mean_score >= 0.52 else "medium"
        fake_probability = float(np.clip(0.18 + peak_score * 0.72 + mean_score * 0.18, 0.0, 0.99))
        regions.append(
            {
                "id": len(regions) + 1,
                "bbox": [int(x), int(y), int(w), int(h)],
                "center": [int(x + w / 2), int(y + h / 2)],
                "radius": int(max(w, h) / 2),
                "area": int(area),
                "severity": severity,
                "meanScore": round(mean_score, 4),
                "peakScore": round(peak_score, 4),
                "fakeProbability": round(fake_probability * 100, 2),
                "realProbability": round((1.0 - fake_probability) * 100, 2),
                "confidence": round(min(99.0, 45.0 + peak_score * 50.0), 2),
            }
        )

    regions.sort(key=lambda item: (item["severity"] == "high", item["peakScore"], item["area"]), reverse=True)
    return regions[:10]


def make_heatmap(original_face: np.ndarray, normalized_error: np.ndarray) -> np.ndarray:
    heat = cv2.applyColorMap((normalized_error * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(original_face, 0.58, heat, 0.42, 0)


def make_error_image(normalized_error: np.ndarray) -> np.ndarray:
    error = cv2.applyColorMap((normalized_error * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    return cv2.cvtColor(error, cv2.COLOR_BGR2RGB)


def make_circled_image(original_face: np.ndarray, regions: List[Dict]) -> np.ndarray:
    image = Image.fromarray(original_face.copy())
    draw = ImageDraw.Draw(image, "RGBA")
    for region in regions:
        x, y, w, h = region["bbox"]
        color = (255, 43, 77, 240) if region["severity"] == "high" else (255, 211, 77, 230)
        fill = (255, 43, 77, 36) if region["severity"] == "high" else (255, 211, 77, 30)
        pad = 4
        draw.rounded_rectangle((x - pad, y - pad, x + w + pad, y + h + pad), radius=10, outline=color, width=3, fill=fill)
        cx, cy = region["center"]
        radius = max(8, region["radius"] + 4)
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=color, width=2)
    return np.array(image)


def downsample_map(normalized_error: np.ndarray, size: int = 28) -> List[List[float]]:
    small = cv2.resize(normalized_error, (size, size), interpolation=cv2.INTER_AREA)
    return np.round(small, 4).tolist()


def analyze_reconstruction(
    original_face: np.ndarray,
    reconstructed_face: np.ndarray,
    face_metadata: Optional[Dict] = None,
) -> Dict:
    residual = np.abs(original_face.astype(np.float32) / 255.0 - reconstructed_face.astype(np.float32) / 255.0)
    error_map = residual.mean(axis=2)
    normalized_error = robust_normalize(error_map)
    high_mask, medium_mask, _, _ = build_masks(normalized_error)
    regions = extract_regions(normalized_error, high_mask, medium_mask)
    top_scores = np.sort(normalized_error.reshape(-1))[-max(1, normalized_error.size // 20) :]
    anomaly_score = float(np.clip(np.mean(top_scores), 0.0, 1.0))

    maps = ForensicMaps(
        original_face=original_face,
        reconstructed_face=reconstructed_face,
        error_map=error_map,
        normalized_error=normalized_error,
        high_mask=high_mask,
        medium_mask=medium_mask,
        regions=regions,
        anomaly_score=anomaly_score,
    )

    payload = {
        "originalFace": np_rgb_to_base64(maps.original_face),
        "reconstructedImage": np_rgb_to_base64(maps.reconstructed_face),
        "errorMapImage": np_rgb_to_base64(make_error_image(maps.normalized_error)),
        "anomalyOverlayImage": np_rgb_to_base64(make_heatmap(maps.original_face, maps.normalized_error)),
        "circledAnalysisImage": np_rgb_to_base64(make_circled_image(maps.original_face, maps.regions)),
        "anomalyMap": downsample_map(maps.normalized_error),
        "regions": maps.regions,
        "anomalyScore": round(anomaly_score, 4),
        "meanReconstructionError": round(float(np.mean(maps.error_map)), 6),
        "peakReconstructionError": round(float(np.max(maps.error_map)), 6),
    }
    if face_metadata:
        payload["faceMetadata"] = face_metadata
    return payload
