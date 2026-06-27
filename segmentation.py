"""
Person segmentation module using MediaPipe ImageSegmenter (Tasks API).
Includes mask smoothing, morphological cleaning, and temporal stabilization.
"""

import os
import urllib.request
from typing import Optional
import cv2
import mediapipe as mp
import numpy as np

# Import modern tasks API classes
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

class SelfieSegmenter:
    """
    Handles MediaPipe Image Segmenter, applying morphology,
    Gaussian blurring, and temporal smoothing to produce a clean alpha mask.
    """
    
    # Constants for mask processing
    THRESHOLD = 0.5
    MORPH_KERNEL_SIZE = 5
    GAUSSIAN_BLUR_SIZE = (15, 15)
    GAUSSIAN_SIGMA = 5.0
    TEMPORAL_ALPHA = 0.6  # Weight for current frame (0.0 to 1.0)
    
    MODEL_URLS = {
        0: "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
        1: "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite"
    }
    
    MODEL_FILENAMES = {
        0: "selfie_segmenter.tflite",
        1: "selfie_segmenter_landscape.tflite"
    }
    
    def __init__(self, model_selection: int = 0, assets_dir: str = "assets") -> None:
        """
        Initializes the MediaPipe Selfie Segmentation model.
        Downloads the model file if not already present.
        
        Args:
            model_selection: 0 for general model (faster), 1 for landscape (slower).
            assets_dir: Directory where the model file is stored.
        """
        os.makedirs(assets_dir, exist_ok=True)
        
        filename = self.MODEL_FILENAMES.get(model_selection, self.MODEL_FILENAMES[0])
        self.model_path = os.path.join(assets_dir, filename)
        
        # Download model if not exists
        if not os.path.exists(self.model_path):
            url = self.MODEL_URLS.get(model_selection, self.MODEL_URLS[0])
            self._download_model(url, self.model_path)
            
        # Create segmenter options
        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=self.model_path),
            running_mode=vision.RunningMode.IMAGE,
            output_category_mask=True
        )
        
        self.segmenter = vision.ImageSegmenter.create_from_options(options)
        self.prev_mask: Optional[np.ndarray] = None
        self.morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.MORPH_KERNEL_SIZE, self.MORPH_KERNEL_SIZE)
        )
        
    def _download_model(self, url: str, dest_path: str) -> None:
        """
        Downloads a MediaPipe segmenter model file from Google's CDN.
        """
        print(f"Model file '{dest_path}' not found.")
        print(f"Downloading from Google CDN: {url}")
        try:
            # Download using urllib
            urllib.request.urlretrieve(url, dest_path)
            print("Model download completed successfully.")
        except Exception as e:
            print(f"Error downloading MediaPipe model: {e}")
            raise RuntimeError(f"Could not download segmenter model from {url}. Check internet connection.") from e
            
    def get_mask(self, frame: np.ndarray) -> np.ndarray:
        """
        Computes a smoothed, temporally stable, feathered alpha mask (0.0 to 1.0)
        isolating the person from the background.
        
        Args:
            frame: Input BGR image from webcam.
            
        Returns:
            A single-channel float32 mask of the same width and height, values [0.0, 1.0].
        """
        h, w = frame.shape[:2]
        
        # MediaPipe Tasks API takes an mp.Image. It expects RGB representation.
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        try:
            segmentation_result = self.segmenter.segment(mp_image)
            # Retrieve category mask (0 for background, >0 for person)
            category_mask = segmentation_result.category_mask.numpy_view()
            
            # In selfie segmenter model, category index 0 is the person, index 1 is background
            binary_mask = (category_mask == 0).astype(np.uint8) * 255
        except Exception as e:
            print(f"Warning: MediaPipe segmentation failed: {e}")
            # Fallback to full foreground if segmenter fails
            return np.ones((h, w), dtype=np.float32)
            
        # Morphological operations to remove noise and fill holes
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, self.morph_kernel)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, self.morph_kernel)
        
        # Convert back to float [0.0, 1.0]
        current_mask = binary_mask.astype(np.float32) / 255.0
        
        # Temporal smoothing to reduce flicker
        if self.prev_mask is None or self.prev_mask.shape != current_mask.shape:
            self.prev_mask = current_mask
        else:
            self.prev_mask = (self.TEMPORAL_ALPHA * current_mask + 
                              (1.0 - self.TEMPORAL_ALPHA) * self.prev_mask)
            
        # Gaussian Blur on mask edges to feather/smooth
        smoothed_mask = cv2.GaussianBlur(
            self.prev_mask, self.GAUSSIAN_BLUR_SIZE, self.GAUSSIAN_SIGMA
        )
        
        return smoothed_mask
        
    def reset(self) -> None:
        """
        Resets the temporal history to prevent ghosting when camera resets.
        """
        self.prev_mask = None
        
    def close(self) -> None:
        """
        Closes the MediaPipe Segmenter resource.
        """
        self.segmenter.close()
