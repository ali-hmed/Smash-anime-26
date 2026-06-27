"""
Face and hand landmark tracking module.
Uses MediaPipe FaceLandmarker and HandLandmarker Tasks API.
Provides high-performance, neon-glowing cyber-style visual overlays and a virtual drawing pen.
"""

import os
import urllib.request
from typing import List, Optional, Tuple
import cv2
import mediapipe as mp
import numpy as np

# Import tasks API classes
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import FaceLandmarksConnections
from mediapipe.tasks.python.vision import HandLandmarksConnections

class TrackingManager:
    """
    Manages Face Mesh and Hand tracking models, runs detection on frames,
    renders glowing neon outlines, and implements a virtual pinch-to-draw pen.
    """
    
    FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    
    FACE_MODEL_NAME = "face_landmarker.task"
    HAND_MODEL_NAME = "hand_landmarker.task"
    
    # Stylization Constants (BGR)
    TESSELATION_COLOR = (120, 100, 20)      # Soft dark teal/blue
    CONTOUR_GLOW_COLOR = (180, 105, 255)     # Magenta/Pink neon aura
    CONTOUR_CORE_COLOR = (240, 220, 255)     # Near-white pink core
    
    HAND_GLOW_COLOR = (255, 180, 100)        # Neon Cyan aura
    HAND_CORE_COLOR = (255, 240, 220)        # Near-white cyan core
    
    # Paint constants
    PAINT_GLOW_COLOR = (50, 255, 255)        # Glowing neon yellow ink
    PAINT_CORE_COLOR = (220, 255, 255)       # Bright white-yellow paint core
    PINCH_THRESHOLD = 30                     # Max distance in pixels for pinch trigger
    
    def __init__(self, assets_dir: str = "assets") -> None:
        """
        Initializes the tracking manager. Models are lazy-loaded when needed.
        """
        self.assets_dir = assets_dir
        self.face_model_path = os.path.join(assets_dir, self.FACE_MODEL_NAME)
        self.hand_model_path = os.path.join(assets_dir, self.HAND_MODEL_NAME)
        
        self.face_landmarker: Optional[vision.FaceLandmarker] = None
        self.hand_landmarker: Optional[vision.HandLandmarker] = None
        self.is_loaded = False
        
        # Virtual Paint state
        self.drawing_strokes: List[List[Tuple[int, int]]] = []
        self.current_stroke: List[Tuple[int, int]] = []
        
    def _download_file(self, url: str, dest_path: str) -> None:
        """
        Downloads a model task file from Google storage.
        """
        print(f"Downloading tracking model from Google CDN to {dest_path}...")
        try:
            urllib.request.urlretrieve(url, dest_path)
            print("Download completed successfully.")
        except Exception as e:
            print(f"Error downloading tracking model: {e}")
            raise RuntimeError(f"Could not download model from {url}") from e
            
    def load_models(self) -> None:
        """
        Downloads (if missing) and instantiates the Face and Hand landmarker models.
        """
        if self.is_loaded:
            return
            
        os.makedirs(self.assets_dir, exist_ok=True)
        
        # Download if missing
        if not os.path.exists(self.face_model_path):
            self._download_file(self.FACE_MODEL_URL, self.face_model_path)
        if not os.path.exists(self.hand_model_path):
            self._download_file(self.HAND_MODEL_URL, self.hand_model_path)
            
        print("Loading Face Landmarker model...")
        face_options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.face_model_path),
            running_mode=vision.RunningMode.IMAGE,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1
        )
        self.face_landmarker = vision.FaceLandmarker.create_from_options(face_options)
        
        print("Loading Hand Landmarker model...")
        hand_options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.hand_model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2
        )
        self.hand_landmarker = vision.HandLandmarker.create_from_options(hand_options)
        
        self.is_loaded = True
        print("Tracking models loaded successfully.")
        
    def clear_drawing(self) -> None:
        """
        Clears all virtual paint strokes.
        """
        self.drawing_strokes.clear()
        self.current_stroke.clear()
        print("Drawing canvas cleared.")
        
    def process_and_draw(self, frame: np.ndarray) -> np.ndarray:
        """
        Detects landmarks, draws neon overlays, and processes virtual painting.
        
        Args:
            frame: Input BGR frame.
            
        Returns:
            Frame with tracking and drawing overlays drawn.
        """
        if not self.is_loaded:
            self.load_models()
            
        h, w = frame.shape[:2]
        
        # Convert to MediaPipe Image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Run detection
        face_result = self.face_landmarker.detect(mp_image)
        hand_result = self.hand_landmarker.detect(mp_image)
        
        # Canvases for skeletal tracking glow
        glow_canvas = np.zeros_like(frame, dtype=np.uint8)
        core_canvas = np.zeros_like(frame, dtype=np.uint8)
        
        # Canvases for painting glow
        paint_glow = np.zeros_like(frame, dtype=np.uint8)
        paint_core = np.zeros_like(frame, dtype=np.uint8)
        
        # 1. Process Virtual Drawing Gestures
        if hand_result.hand_landmarks:
            primary_hand = hand_result.hand_landmarks[0]
            thumb_tip = primary_hand[4]
            index_tip = primary_hand[8]
            
            x_t, y_t = int(thumb_tip.x * w), int(thumb_tip.y * h)
            x_i, y_i = int(index_tip.x * w), int(index_tip.y * h)
            
            dist = np.hypot(x_t - x_i, y_t - y_i)
            is_pinching = dist < self.PINCH_THRESHOLD
            
            if is_pinching:
                # Add point to current drawing stroke
                self.current_stroke.append((x_i, y_i))
            else:
                # Finalize stroke if user stops pinching
                if self.current_stroke:
                    self.drawing_strokes.append(self.current_stroke.copy())
                    self.current_stroke.clear()
        else:
            # Finalize stroke if hand is completely lost
            if self.current_stroke:
                self.drawing_strokes.append(self.current_stroke.copy())
                self.current_stroke.clear()
                
        # 2. Draw Face Mesh
        if face_result.face_landmarks:
            for landmarks in face_result.face_landmarks:
                # Thin tesselation lines (no core)
                for conn in FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION:
                    pt1 = landmarks[conn.start]
                    pt2 = landmarks[conn.end]
                    x1, y1 = int(pt1.x * w), int(pt1.y * h)
                    x2, y2 = int(pt2.x * w), int(pt2.y * h)
                    cv2.line(glow_canvas, (x1, y1), (x2, y2), self.TESSELATION_COLOR, 1, cv2.LINE_AA)
                    
                # Thicker glowing contours
                for conn in FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS:
                    pt1 = landmarks[conn.start]
                    pt2 = landmarks[conn.end]
                    x1, y1 = int(pt1.x * w), int(pt1.y * h)
                    x2, y2 = int(pt2.x * w), int(pt2.y * h)
                    cv2.line(glow_canvas, (x1, y1), (x2, y2), self.CONTOUR_GLOW_COLOR, 3, cv2.LINE_AA)
                    cv2.line(core_canvas, (x1, y1), (x2, y2), self.CONTOUR_CORE_COLOR, 1, cv2.LINE_AA)
                    
        # 3. Draw Hand Skeletal Landmarks
        if hand_result.hand_landmarks:
            for landmarks in hand_result.hand_landmarks:
                for conn in HandLandmarksConnections.HAND_CONNECTIONS:
                    pt1 = landmarks[conn.start]
                    pt2 = landmarks[conn.end]
                    x1, y1 = int(pt1.x * w), int(pt1.y * h)
                    x2, y2 = int(pt2.x * w), int(pt2.y * h)
                    cv2.line(glow_canvas, (x1, y1), (x2, y2), self.HAND_GLOW_COLOR, 4, cv2.LINE_AA)
                    cv2.line(core_canvas, (x1, y1), (x2, y2), self.HAND_CORE_COLOR, 1, cv2.LINE_AA)
                    
        # 4. Render Drawing strokes onto canvases
        for stroke in self.drawing_strokes:
            for idx in range(len(stroke) - 1):
                cv2.line(paint_glow, stroke[idx], stroke[idx + 1], self.PAINT_GLOW_COLOR, 6, cv2.LINE_AA)
                cv2.line(paint_core, stroke[idx], stroke[idx + 1], self.PAINT_CORE_COLOR, 2, cv2.LINE_AA)
                
        if len(self.current_stroke) > 1:
            for idx in range(len(self.current_stroke) - 1):
                cv2.line(paint_glow, self.current_stroke[idx], self.current_stroke[idx + 1], self.PAINT_GLOW_COLOR, 6, cv2.LINE_AA)
                cv2.line(paint_core, self.current_stroke[idx], self.current_stroke[idx + 1], self.PAINT_CORE_COLOR, 2, cv2.LINE_AA)
                
        # 5. Apply glows and compositing
        # Skeletal tracking blur
        blurred_glow = cv2.GaussianBlur(glow_canvas, (9, 9), 0)
        # Painting blur
        blurred_paint = cv2.GaussianBlur(paint_glow, (15, 15), 0)
        
        # Blend onto base frame
        temp = cv2.add(frame, blurred_glow)
        temp = cv2.add(temp, core_canvas)
        temp = cv2.add(temp, blurred_paint)
        final_frame = cv2.add(temp, paint_core)
        
        # 6. Draw interactive hover cursors directly on final BGR frame (no blur)
        if hand_result.hand_landmarks:
            primary_hand = hand_result.hand_landmarks[0]
            thumb_tip = primary_hand[4]
            index_tip = primary_hand[8]
            x_t, y_t = int(thumb_tip.x * w), int(thumb_tip.y * h)
            x_i, y_i = int(index_tip.x * w), int(index_tip.y * h)
            
            dist = np.hypot(x_t - x_i, y_t - y_i)
            is_pinching = dist < self.PINCH_THRESHOLD
            
            if is_pinching:
                # Red center active dot
                cv2.circle(final_frame, (x_i, y_i), 6, (100, 100, 255), -1, cv2.LINE_AA)
                cv2.circle(final_frame, (x_i, y_i), 2, (255, 255, 255), -1)
            else:
                # Concentric hover ring
                cv2.circle(final_frame, (x_i, y_i), 8, (255, 200, 100), 1, cv2.LINE_AA)
                cv2.circle(final_frame, (x_i, y_i), 2, (255, 255, 255), -1)
                
        return final_frame
        
    def close(self) -> None:
        """
        Releases landmarker resources.
        """
        if self.face_landmarker:
            self.face_landmarker.close()
        if self.hand_landmarker:
            self.hand_landmarker.close()
