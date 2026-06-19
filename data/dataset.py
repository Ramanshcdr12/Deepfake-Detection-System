from typing import List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

try:
    import albumentations as A
except ImportError:
    A = None

try:
    from .preprocess import FaceExtractor
except ImportError:
    from preprocess import FaceExtractor


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class AlbumentationsTensorTransform:
    def __init__(self, is_train=True):
        self.is_train = is_train
        self.normalize = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

        if A is None:
            self.pipeline = None
            self.fallback = self._build_torchvision_fallback(is_train)
            return

        if is_train:
            self.pipeline = A.Compose(
                [
                    A.Resize(256, 256),
                    A.RandomResizedCrop(size=(224, 224), scale=(0.85, 1.0), ratio=(0.95, 1.05), p=1.0),
                    A.HorizontalFlip(p=0.5),
                    A.OneOf(
                        [
                            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                            A.MotionBlur(blur_limit=(3, 5), p=1.0),
                            A.MedianBlur(blur_limit=3, p=1.0),
                        ],
                        p=0.25,
                    ),
                    A.ImageCompression(quality_range=(45, 95), p=0.35),
                    A.Downscale(scale_range=(0.55, 0.9), p=0.25),
                    A.GaussNoise(std_range=(0.02, 0.12), p=0.25),
                    A.RandomBrightnessContrast(brightness_limit=0.18, contrast_limit=0.18, p=0.45),
                    A.HueSaturationValue(hue_shift_limit=6, sat_shift_limit=10, val_shift_limit=8, p=0.15),
                ]
            )
        else:
            self.pipeline = A.Compose([A.Resize(224, 224)])
        self.fallback = None

    def _build_torchvision_fallback(self, is_train):
        if is_train:
            return transforms.Compose(
                [
                    transforms.Resize((256, 256)),
                    transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomApply(
                        [transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.04)],
                        p=0.6,
                    ),
                    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.2),
                    transforms.ToTensor(),
                    transforms.RandomApply([transforms.Lambda(lambda tensor: torch.clamp(tensor + torch.randn_like(tensor) * 0.025, 0.0, 1.0))], p=0.25),
                    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ]
            )
        return transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def __call__(self, image):
        if self.pipeline is None:
            return self.fallback(image)

        image_np = np.array(image)
        transformed = self.pipeline(image=image_np)["image"]
        return self.normalize(Image.fromarray(transformed))


class DeepfakeDataset(Dataset):
    def __init__(
        self,
        data_list,
        labels_dict=None,
        transform=None,
        num_frames=10,
        is_video=True,
        face_only=True,
        return_path=False,
    ):
        self.data_list = data_list
        self.labels_dict = labels_dict or {}
        self.transform = transform
        self.num_frames = num_frames
        self.is_video = is_video
        self.face_only = face_only
        self.return_path = return_path
        self.extractor = FaceExtractor()
        self.default_transform = AlbumentationsTensorTransform(is_train=False)

    def __len__(self):
        return len(self.data_list)

    def _load_image_face(self, file_path):
        image = Image.open(file_path).convert("RGB")
        if not self.face_only:
            return image.resize((224, 224))

        face = self.extractor.extract_face_from_image(image)
        return face if face is not None else image.resize((224, 224))

    def _load_video_faces(self, file_path) -> List[Image.Image]:
        frames = self.extractor.extract_frames_from_video(file_path, num_frames=self.num_frames)
        if not frames:
            return [Image.new("RGB", (224, 224), color="black")] * self.num_frames

        processed_frames = []
        for frame in frames:
            if self.face_only:
                face = self.extractor.extract_face_from_image(frame)
                if face is not None:
                    processed_frames.append(face)
                    continue

            frame_rgb = frame[:, :, ::-1] if isinstance(frame, np.ndarray) else frame
            processed_frames.append(Image.fromarray(frame_rgb).resize((224, 224)))

        while len(processed_frames) < self.num_frames:
            processed_frames.append(processed_frames[-1].copy())

        return processed_frames[: self.num_frames]

    def __getitem__(self, idx):
        file_path = self.data_list[idx]
        label = float(self.labels_dict.get(file_path, 0.0))

        if self.is_video:
            items = self._load_video_faces(file_path)
        else:
            items = [self._load_image_face(file_path)]

        transform = self.transform if self.transform is not None else self.default_transform
        tensor_items = [transform(item) for item in items]
        sample = torch.stack(tensor_items)

        if not self.is_video:
            sample = sample.squeeze(0)

        label_tensor = torch.tensor(label, dtype=torch.float32)
        if self.return_path:
            return sample, label_tensor, file_path
        return sample, label_tensor


def get_transforms(is_train=True):
    return AlbumentationsTensorTransform(is_train=is_train)
