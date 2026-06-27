"""
Anime and cartoon stylization filters using bilateral filtering,
edge detection, color curves, and sharpening.
"""

import cv2
import numpy as np

# Bilateral Filter constants
BILATERAL_D = 5
BILATERAL_SIGMA_COLOR = 50
BILATERAL_SIGMA_SPACE = 50

# Contrast and Brightness constants
CONTRAST_ALPHA = 1.05
BRIGHTNESS_BETA = 5

# Saturation constants
SATURATION_FACTOR = 1.25

# Edge detection constants
CANNY_THRESHOLD1 = 50
CANNY_THRESHOLD2 = 120
EDGE_ALPHA = 0.25
EDGE_COLOR_BGR = (20, 20, 20)  # Subtle dark grey line

# Unsharp mask constants
SHARPEN_AMOUNT = 0.5
SHARPEN_KERNEL_SIZE = (5, 5)
SHARPEN_SIGMA = 1.0

class AnimeFilter:
    """
    Applies an anime-style filter to a webcam video frame.
    Processes color grading, bilateral smoothing, Canny edge detection,
    and sharpening.
    """
    
    def __init__(self) -> None:
        """
        Initializes the anime filter and precomputes the color grading lookup table.
        """
        self.lut = self._precompute_color_lut()
        
    def _precompute_color_lut(self) -> np.ndarray:
        """
        Precomputes the 3-channel color grading lookup table (LUT) for speed.
        """
        lut_b = np.arange(256, dtype=np.uint8)
        lut_g = np.arange(256, dtype=np.uint8)
        lut_r = np.arange(256, dtype=np.uint8)
        
        for i in range(256):
            # Midtone warm boost
            if 64 <= i <= 192:
                lut_r[i] = min(255, int(i + 8 * np.sin(np.pi * (i - 64) / 128)))
                lut_g[i] = min(255, int(i + 4 * np.sin(np.pi * (i - 64) / 128)))
                lut_b[i] = max(0, int(i - 4 * np.sin(np.pi * (i - 64) / 128)))
            
            # Cool highlights boost
            if i > 192:
                lut_b[i] = min(255, int(i + 6 * ((i - 192) / 63.0)))
                lut_r[i] = max(0, int(i - 3 * ((i - 192) / 63.0)))
                
            # Cool shadows boost
            if i < 64:
                lut_b[i] = min(255, int(i + 4 * ((64 - i) / 64.0)))
                lut_r[i] = max(0, int(i - 2 * ((64 - i) / 64.0)))
                
        return np.dstack((lut_b, lut_g, lut_r))
        
    def apply_bilateral_smoothing(self, frame: np.ndarray) -> np.ndarray:
        """
        Applies a bilateral filter to smooth skin tones while preserving edges.
        """
        return cv2.bilateralFilter(
            frame, 
            d=BILATERAL_D, 
            sigmaColor=BILATERAL_SIGMA_COLOR, 
            sigmaSpace=BILATERAL_SIGMA_SPACE
        )
        
    def apply_color_grading(self, frame: np.ndarray) -> np.ndarray:
        """
        Applies the precomputed color grading lookup table to BGR channels.
        """
        return cv2.LUT(frame, self.lut)
        
    def adjust_contrast_brightness(self, frame: np.ndarray) -> np.ndarray:
        """
        Increases contrast and brightness using scaling and offset.
        """
        return cv2.convertScaleAbs(
            frame, 
            alpha=CONTRAST_ALPHA, 
            beta=BRIGHTNESS_BETA
        )
        
    def boost_saturation(self, frame: np.ndarray) -> np.ndarray:
        """
        Boosts saturation in HSV space.
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        s = np.clip(s * SATURATION_FACTOR, 0, 255).astype(np.uint8)
        hsv = cv2.merge([h, s, v])
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
    def apply_unsharp_mask(self, frame: np.ndarray) -> np.ndarray:
        """
        Sharpens the image using an unsharp mask.
        """
        blurred = cv2.GaussianBlur(
            frame, 
            SHARPEN_KERNEL_SIZE, 
            SHARPEN_SIGMA
        )
        # weight: original * (1 + amount) + blurred * (-amount)
        alpha = 1.0 + SHARPEN_AMOUNT
        beta = -SHARPEN_AMOUNT
        return cv2.addWeighted(frame, alpha, blurred, beta, 0)
        
    def overlay_canny_edges(self, frame: np.ndarray) -> np.ndarray:
        """
        Detects structural edges using Canny and blends them back into the frame.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.medianBlur(gray, 3)
        edges = cv2.Canny(
            gray_blur, 
            threshold1=CANNY_THRESHOLD1, 
            threshold2=CANNY_THRESHOLD2
        )
        
        # Create a float edge weight mask [0.0, EDGE_ALPHA] for blending
        edge_mask = (edges.astype(np.float32) / 255.0) * EDGE_ALPHA
        edge_mask = np.expand_dims(edge_mask, axis=2)
        
        # Color vector for edge pixels
        edge_color = np.array(EDGE_COLOR_BGR, dtype=np.float32)
        
        # Alpha blending: output = frame * (1 - mask) + color * mask
        blended = frame.astype(np.float32) * (1.0 - edge_mask) + edge_color * edge_mask
        return blended.astype(np.uint8)
        
    def process(self, frame: np.ndarray) -> np.ndarray:
        """
        Runs the full anime filter pipeline on a frame.
        """
        # Step 1: Smooth skin with bilateral filter
        smoothed = self.apply_bilateral_smoothing(frame)
        
        # Step 2: Apply color grading lookup table
        graded = self.apply_color_grading(smoothed)
        
        # Step 3: Enhance saturation
        saturated = self.boost_saturation(graded)
        
        # Step 4: Adjust contrast and brightness
        brightened = self.adjust_contrast_brightness(saturated)
        
        # Step 5: Sharpen with unsharp mask
        sharpened = self.apply_unsharp_mask(brightened)
        
        # Step 6: Overlay fine Canny outlines
        final = self.overlay_canny_edges(sharpened)
        
        return final
