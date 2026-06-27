"""
Background management module.
Loads background images, handles scaling, cycles through options,
and blends foreground/background using segmentation masks.
"""

import os
from typing import List, Optional, Tuple
import cv2
import numpy as np
from utils import resize_to_fill

# Default fallback background color (BGR)
DEFAULT_FALLBACK_COLOR = (45, 30, 30)  # Dark warm BGR plum

class BackgroundManager:
    """
    Manages loading, cycling, and resizing of background images,
    and handles alpha-blending of foreground frames using segmentation masks.
    """
    
    DEFAULT_ASSETS_DIR = "assets"
    SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    
    def __init__(self, assets_dir: str = DEFAULT_ASSETS_DIR) -> None:
        """
        Initializes the background manager and scans the assets directory.
        """
        self.assets_dir = assets_dir
        self.background_files: List[str] = []
        self.current_idx = 0
        self.cached_bg: Optional[np.ndarray] = None
        self.cached_bg_float: Optional[np.ndarray] = None
        self.target_size: Tuple[int, int] = (0, 0)  # (width, height)
        
        self.scan_assets()
        
    def scan_assets(self) -> None:
        """
        Scans the assets directory for supported image files.
        """
        if not os.path.exists(self.assets_dir):
            print(f"Warning: Assets directory '{self.assets_dir}' not found.")
            return
            
        try:
            files = os.listdir(self.assets_dir)
            self.background_files = [
                os.path.join(self.assets_dir, f)
                for f in files
                if f.lower().endswith(self.SUPPORTED_EXTENSIONS)
            ]
            self.background_files.sort()
            print(f"Found {len(self.background_files)} backgrounds in '{self.assets_dir}'.")
        except Exception as e:
            print(f"Error scanning assets directory: {e}")
            
    def cycle_background(self) -> None:
        """
        Cycles to the next background image in the list.
        """
        if not self.background_files:
            return
        self.current_idx = (self.current_idx + 1) % len(self.background_files)
        # Clear cache to force reload and resize on the next blend
        self.cached_bg = None
        self.cached_bg_float = None
        print(f"Switched to background: {os.path.basename(self.background_files[self.current_idx])}")
        
    def reset_to_default(self) -> None:
        """
        Resets the background selection to the first available image.
        """
        self.current_idx = 0
        self.cached_bg = None
        self.cached_bg_float = None
        
    def _load_current_bg(self) -> np.ndarray:
        """
        Loads the currently selected background image.
        Falls back to solid color if loading fails or no files are available.
        """
        if not self.background_files:
            return self._create_fallback_bg()
            
        bg_path = self.background_files[self.current_idx]
        try:
            img = cv2.imread(bg_path)
            if img is not None:
                return img
            print(f"Warning: Failed to load background image '{bg_path}'.")
        except Exception as e:
            print(f"Error loading background image '{bg_path}': {e}")
            
        return self._create_fallback_bg()
        
    def _create_fallback_bg(self) -> np.ndarray:
        """
        Creates a simple solid-color background image to use as fallback.
        """
        w, h = self.target_size if self.target_size != (0, 0) else (1280, 720)
        fallback = np.zeros((h, w, 3), dtype=np.uint8)
        fallback[:] = DEFAULT_FALLBACK_COLOR
        return fallback
        
    def _get_resized_bg(self, target_width: int, target_height: int) -> np.ndarray:
        """
        Retrieves the resized background image, using caching where possible.
        """
        if (self.cached_bg is not None and 
            self.target_size == (target_width, target_height)):
            return self.cached_bg
            
        self.target_size = (target_width, target_height)
        raw_bg = self._load_current_bg()
        
        # Resize to fill the screen exactly
        resized = resize_to_fill(raw_bg, target_width, target_height)
        self.cached_bg = resized
        self.cached_bg_float = resized.astype(np.float32)
        return self.cached_bg
        
    def blend(self, foreground: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Blends a foreground frame with the active background using the mask.
        
        Args:
            foreground: Stylized OpenCV BGR frame (H, W, C).
            mask: Single-channel float32 mask [0.0, 1.0] (H, W).
            
        Returns:
            Blended output BGR frame (H, W, C).
        """
        h, w = foreground.shape[:2]
        self._get_resized_bg(w, h)
        
        # Performance optimization: pre-expanded dimensions
        mask_3d = np.expand_dims(mask, axis=2)
        
        fg_float = foreground.astype(np.float32)
        bg_float = self.cached_bg_float
        
        # Alpha blend formula: out = fg * mask + bg * (1 - mask)
        blended = fg_float * mask_3d + bg_float * (1.0 - mask_3d)
        
        return blended.astype(np.uint8)
