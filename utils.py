"""
Utility functions for real-time video operations, image resizing, 
and file management.
"""

import os
import time
from typing import Tuple
import cv2
import numpy as np

def resize_to_fit(image: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    """
    Resizes an image to fit a target size while maintaining aspect ratio,
    padding any empty space with black.
    
    Args:
        image: Input OpenCV BGR image (H, W, C).
        target_width: Desired output width.
        target_height: Desired output height.
        
    Returns:
        Padded and resized image of shape (target_height, target_width, C).
    """
    h, w = image.shape[:2]
    scale_w = target_width / w
    scale_h = target_height / h
    scale = min(scale_w, scale_h)
    
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Create black canvas
    if len(image.shape) == 3:
        canvas = np.zeros((target_height, target_width, image.shape[2]), dtype=np.uint8)
    else:
        canvas = np.zeros((target_height, target_width), dtype=np.uint8)
        
    # Center the resized image on the canvas
    x_offset = (target_width - new_w) // 2
    y_offset = (target_height - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    
    return canvas

def resize_to_fill(image: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    """
    Resizes and crops an image to fill a target width and height exactly,
    maintaining aspect ratio without borders.
    
    Args:
        image: Input OpenCV BGR image (H, W, C).
        target_width: Desired output width.
        target_height: Desired output height.
        
    Returns:
        Cropped and resized image of shape (target_height, target_width, C).
    """
    h, w = image.shape[:2]
    scale_w = target_width / w
    scale_h = target_height / h
    scale = max(scale_w, scale_h)
    
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Crop central region
    start_x = (new_w - target_width) // 2
    start_y = (new_h - target_height) // 2
    
    return resized[start_y:start_y + target_height, start_x:start_x + target_width]

def save_frame(frame: np.ndarray, base_dir: str = "captures") -> Tuple[bool, str]:
    """
    Saves a given frame as a PNG image with a timestamped filename.
    
    Args:
        frame: OpenCV image array.
        base_dir: Directory where the image will be saved.
        
    Returns:
        Tuple containing a success boolean and the path to the saved file.
    """
    try:
        os.makedirs(base_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"anime_filter_{timestamp}.png"
        filepath = os.path.join(base_dir, filename)
        
        success = cv2.imwrite(filepath, frame)
        return bool(success), filepath
    except Exception as e:
        print(f"Error saving frame: {e}")
        return False, ""
