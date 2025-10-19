# src/utils.py
import cv2
import numpy as np

def load_image(path, resize=(512, 512)):
    img = cv2.imread(path)
    img = cv2.resize(img, resize)
    return img

def save_mask(mask, path):
    cv2.imwrite(path, (mask * 255).astype(np.uint8))

def show_overlay(image, path, color=(0, 0, 255)):
    for y, x in path:
        image[y, x] = color
    return image
