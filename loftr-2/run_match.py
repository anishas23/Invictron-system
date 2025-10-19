import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'LoFTR'))

import cv2
import torch
import numpy as np
from torchvision import transforms
from src.loftr import LoFTR, default_cfg

# ----- Load and preprocess two images -----
def load_image_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    assert img is not None, f"Image not found at {path}"
    img = cv2.resize(img, (640, 480))  # Resize for consistent input size
    return img

img0 = load_image_gray("images/image0.jpg")
img1 = load_image_gray("images/image1.jpg")

to_tensor = transforms.ToTensor()
batch = {
    'image0': to_tensor(img0)[None],
    'image1': to_tensor(img1)[None],
}

# ----- Load LoFTR model -----
matcher = LoFTR(config=default_cfg)
matcher.load_state_dict(torch.load("weights/indoor_ds.ckpt", map_location=torch.device('cpu'))['state_dict'])
matcher = matcher.eval()

# ----- Run inference -----
with torch.no_grad():
    matcher(batch)
    mkpts0 = batch['mkpts0_f'].numpy()
    mkpts1 = batch['mkpts1_f'].numpy()

# ----- Draw matches -----
def draw_matches(img0, img1, mkpts0, mkpts1):
    img0_color = cv2.cvtColor(img0, cv2.COLOR_GRAY2BGR)
    img1_color = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    h0, w0 = img0.shape
    h1, w1 = img1.shape
    out_img = np.zeros((max(h0, h1), w0 + w1, 3), dtype=np.uint8)
    out_img[:h0, :w0] = img0_color
    out_img[:h1, w0:] = img1_color

    for pt0, pt1 in zip(mkpts0, mkpts1):
        pt0 = tuple(np.round(pt0).astype(int))
        pt1 = tuple(np.round(pt1).astype(int) + np.array([w0, 0]))
        color = tuple(np.random.randint(0, 255, size=3).tolist())
        cv2.line(out_img, pt0, pt1, color, 1)
        cv2.circle(out_img, pt0, 3, color, -1)
        cv2.circle(out_img, pt1, 3, color, -1)

    return out_img

result = draw_matches(img0, img1, mkpts0, mkpts1)
cv2.imshow("LoFTR Matches", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
