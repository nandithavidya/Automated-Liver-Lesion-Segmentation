import cv2
import numpy as np
import torch

IMAGE_SIZE = (256, 256)


def read_grayscale_image(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    return image


def preprocess_image(image):
    """Resize, normalize to [0, 1], and create a [1, 1, H, W] tensor."""
    resized = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32)
    normalized = (normalized - normalized.min()) / (
        normalized.max() - normalized.min() + 1e-8
    )
    tensor = torch.from_numpy(normalized[None, None, :, :]).float()
    return normalized, tensor


def preprocess_mask(mask):
    resized = cv2.resize(mask, IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)
    binary = (resized > 0).astype(np.float32)
    return torch.from_numpy(binary[None, :, :]).float()
