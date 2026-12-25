import cv2
import numpy as np


def clean_mask(probability, threshold=0.8, kernel_size=7):
    mask = (probability > threshold).astype(np.uint8)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == largest).astype(np.uint8)
    return mask


def make_overlay(image_norm, mask, alpha=0.4):
    image_uint8 = np.clip(image_norm * 255, 0, 255).astype(np.uint8)
    base = cv2.cvtColor(image_uint8, cv2.COLOR_GRAY2BGR)
    heat = cv2.applyColorMap((mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(base, 1.0, heat, alpha, 0)
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
