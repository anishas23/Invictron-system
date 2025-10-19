# src/1_segment.py
import cv2
import numpy as np
from utils import load_image, save_mask
import os

# Load your satellite image
image_path = os.path.join("data", "image.jpg")
image = load_image(image_path)

# Simulated segmentation (for testing)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
_, mask = cv2.threshold(gray, 150, 1, cv2.THRESH_BINARY_INV)  # roads/objects = 1

# Save binary mask
save_mask(mask, os.path.join("data", "mask.png"))
print("✅ Segmentation done! Saved as mask.png")
