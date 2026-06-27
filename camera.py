"""
Webcam management module for capturing live video frames and estimating FPS.
"""

import time
from typing import Optional, Tuple
import cv2
import numpy as np

class WebcamCapture:
    """
    Manages the connection, frame reading, and FPS calculation for a webcam.
    """
    
    DEFAULT_CAMERA_INDEX = 0
    DEFAULT_WIDTH = 1280
    DEFAULT_HEIGHT = 720
    
    def __init__(self, camera_index: int = DEFAULT_CAMERA_INDEX, 
                 width: int = DEFAULT_WIDTH, 
                 height: int = DEFAULT_HEIGHT) -> None:
        """
        Initializes the webcam reader with desired options.
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.cap: Optional[cv2.VideoCapture] = None
        
        # FPS Tracking variables
        self.prev_time = 0.0
        self.fps = 0.0
        
    def __enter__(self) -> 'WebcamCapture':
        """
        Context manager enter method. Opens the camera.
        """
        self.open()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """
        Context manager exit method. Releases the camera.
        """
        self.release()
        
    def open(self) -> bool:
        """
        Opens the webcam and configures properties.
        """
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            print(f"Error: Camera index {self.camera_index} could not be opened.")
            return False
            
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        
        # Verify actual camera width/height configured
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        self.prev_time = time.perf_counter()
        return True
        
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Reads a frame from the webcam.
        
        Returns:
            Tuple: (success_boolean, BGR frame image array or None)
        """
        if self.cap is None or not self.cap.isOpened():
            return False, None
            
        success, frame = self.cap.read()
        if not success or frame is None:
            return False, None
            
        # Update FPS
        curr_time = time.perf_counter()
        delta = curr_time - self.prev_time
        if delta > 0.0:
            current_fps = 1.0 / delta
            # Smooth FPS using a moving average
            self.fps = 0.9 * self.fps + 0.1 * current_fps
        self.prev_time = curr_time
        
        return True, frame
        
    def get_fps(self) -> float:
        """
        Returns the current estimated frames per second (FPS).
        """
        return self.fps
        
    def release(self) -> None:
        """
        Releases the webcam hardware resource.
        """
        if self.cap is not None:
            if self.cap.isOpened():
                self.cap.release()
            self.cap = None
