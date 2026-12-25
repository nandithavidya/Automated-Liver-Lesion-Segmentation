from pathlib import Path
import cv2
import torch
from torch.utils.data import Dataset
from .preprocessing import IMAGE_SIZE

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


class CTDataset(Dataset):
    """Loads paired 2D CT slices and binary masks with matching file stems."""

    def __init__(self, image_dir, mask_dir):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        if not self.image_dir.is_dir() or not self.mask_dir.is_dir():
            raise FileNotFoundError("Both image and mask directories must exist.")

        images = {p.stem: p for p in self.image_dir.iterdir()
                  if p.suffix.lower() in VALID_EXTENSIONS}
        masks = {p.stem: p for p in self.mask_dir.iterdir()
                 if p.suffix.lower() in VALID_EXTENSIONS}
        common = sorted(set(images) & set(masks))
        if not common:
            raise ValueError(
                "No paired files found. Image and mask files must share the same filename stem."
            )
        self.pairs = [(images[name], masks[name]) for name in common]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise ValueError(f"Unable to read pair: {image_path.name}")

        image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)

        image = image.astype("float32")
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        mask = (mask > 0).astype("float32")

        return (
            torch.from_numpy(image[None, :, :]),
            torch.from_numpy(mask[None, :, :]),
        )
