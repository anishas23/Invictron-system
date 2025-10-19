# src/2_to_grid.py
import numpy as np
import cv2
import os

mask_path = os.path.join("data", "mask.png")
mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

# Threshold again to ensure binary (0 = obstacle, 1 = drivable)
grid = (mask > 128).astype(np.uint8)

np.save(os.path.join("data", "grid.npy"), grid)
print("✅ Grid saved as grid.npy")
