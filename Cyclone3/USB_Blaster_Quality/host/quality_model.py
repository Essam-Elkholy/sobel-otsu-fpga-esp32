"""Integer reference for the two streaming 3x3 windows, including their spatial offset."""
import cv2
import numpy as np
from hw_model import otsu_hw

def gradients(gray):
    gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
    ax, ay = np.abs(gx), np.abs(gy)
    directions = np.where(5*ay <= 2*ax, 0, np.where(5*ax <= 2*ay, 1,
                          np.where((gx < 0) != (gy < 0), 2, 3)))
    mag = np.zeros_like(ax)
    mag[2:,2:] = (ax+ay)[1:-1,1:-1]
    dr = np.zeros_like(ax)
    dr[2:,2:] = directions[1:-1,1:-1]
    center = mag[1:-1,1:-1]
    direction = dr[1:-1,1:-1]
    before = np.choose(direction,[mag[1:-1,:-2],mag[:-2,1:-1],mag[:-2,2:],mag[:-2,:-2]])
    after = np.choose(direction,[mag[1:-1,2:],mag[2:,1:-1],mag[2:,:-2],mag[2:,2:]])
    strength = np.zeros_like(gray)
    strength[2:,2:] = np.minimum(center//4,255)
    thin = strength.copy()
    thin[2:,2:] *= (center>before) & (center>=after)
    return thin, strength

def reference(gray, previous=40):
    thin, magnitude = gradients(gray)
    threshold = otsu_hw(thin, previous)
    return np.uint8(thin > threshold)*255, magnitude, threshold
