"""
Entry point for the Real-Time Anime Webcam Filter application.
Orchestrates capture, segmentation, background replacement, filtering, tracking, and GUI.
"""

import os
import sys
import time
import cv2
import numpy as np

from camera import WebcamCapture
from segmentation import SelfieSegmenter
from filters import AnimeFilter
from background import BackgroundManager
from tracking import TrackingManager
from utils import save_frame

# Window configuration
WINDOW_NAME = "Anime Webcam Filter"

def draw_hud(frame: np.ndarray, fps: float, filter_enabled: bool, tracking_enabled: bool, bg_name: str) -> None:
    """
    Draws a modern, semi-transparent HUD overlay on the top and bottom of the frame.
    """
    h, w = frame.shape[:2]
    
    # HUD Panel size configuration
    hud_h = 100
    hud_w = 400
    hud_w = min(hud_w, w - 20)
    
    # Create translucent panel copy
    overlay = frame.copy()
    
    # 1. Top status panel
    cv2.rectangle(overlay, (10, 10), (10 + hud_w, 10 + hud_h), (25, 20, 20), -1)
    
    # 2. Bottom keyboard shortcut guide panel
    shortcuts_h = 30
    cv2.rectangle(overlay, (10, h - 10 - shortcuts_h), (w - 10, h - 10), (20, 15, 15), -1)
    
    # Alpha blend translucent panels onto frame
    alpha = 0.65
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
    
    # Render texts
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    color_white = (240, 240, 240)
    thickness = 1
    
    # Application Title
    cv2.putText(frame, "ANIME WEBCAM FILTER", (20, 32), font, 0.5, (100, 210, 255), 2, cv2.LINE_AA)
    
    # Frame Rate
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 52), font, font_scale, color_white, thickness, cv2.LINE_AA)
    
    # Filter state
    filter_status = "ENABLED" if filter_enabled else "DISABLED"
    status_color = (100, 255, 100) if filter_enabled else (100, 100, 255)
    cv2.putText(frame, "Filter: ", (20, 72), font, font_scale, color_white, thickness, cv2.LINE_AA)
    cv2.putText(frame, filter_status, (80, 72), font, font_scale, status_color, thickness, cv2.LINE_AA)
    
    # Tracking state
    tracking_status = "ENABLED" if tracking_enabled else "DISABLED"
    tracking_color = (100, 255, 100) if tracking_enabled else (100, 100, 255)
    cv2.putText(frame, "Mesh Tracking: ", (160, 72), font, font_scale, color_white, thickness, cv2.LINE_AA)
    cv2.putText(frame, tracking_status, (270, 72), font, font_scale, tracking_color, thickness, cv2.LINE_AA)
    
    # Background source
    cv2.putText(frame, f"Background: {bg_name}", (20, 92), font, font_scale, color_white, thickness, cv2.LINE_AA)
    
    # Footer shortcuts
    shortcuts_text = "[Q] Quit  |  [F] Filter  |  [M] Mesh  |  [C] Clear Paint  |  [B] Background  |  [S] Screenshot  |  [R] Reset"
    (tw, th), _ = cv2.getTextSize(shortcuts_text, font, 0.4, 1)
    tx = max(20, (w - tw) // 2)
    ty = h - 10 - (shortcuts_h - th) // 2
    cv2.putText(frame, shortcuts_text, (tx, ty), font, 0.4, (200, 200, 200), 1, cv2.LINE_AA)

def main() -> None:
    """
    Main orchestration loop. Initializes subcomponents and executes real-time pipeline.
    """
    print("Initializing components...")
    
    # Initialize classes
    camera = WebcamCapture()
    segmenter = SelfieSegmenter()
    anime_filter = AnimeFilter()
    bg_manager = BackgroundManager()
    tracking_manager = TrackingManager()
    
    if not camera.open():
        print("\nCRITICAL ERROR: Failed to open default webcam.")
        print("Please check that:")
        print("1. A webcam is connected to your system.")
        print("2. No other applications are currently using the webcam.")
        segmenter.close()
        sys.exit(1)
        
    print(f"Webcam opened successfully. Resolution: {camera.width}x{camera.height}")
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    
    # Control flags
    filter_enabled = True
    tracking_enabled = False
    notification_text = ""
    notification_expiry = 0.0
    
    # Main capture and processing loop
    try:
        while True:
            # Capture frame
            success, raw_frame = camera.read_frame()
            if not success or raw_frame is None:
                print("Warning: Dropped camera frame. Skipping...")
                continue
                
            # Flip frame horizontally for natural selfie view
            raw_frame = cv2.flip(raw_frame, 1)
            
            # Segment person to acquire alpha mask
            mask = segmenter.get_mask(raw_frame)
            
            # Process foreground
            if filter_enabled:
                processed_fg = anime_filter.process(raw_frame)
            else:
                processed_fg = raw_frame
                
            # Blend foreground person onto virtual background
            output_frame = bg_manager.blend(processed_fg, mask)
            
            # Apply tracking overlay if enabled
            if tracking_enabled:
                output_frame = tracking_manager.process_and_draw(output_frame)
            
            # Get details for HUD display
            fps = camera.get_fps()
            if bg_manager.background_files:
                bg_name = os.path.basename(bg_manager.background_files[bg_manager.current_idx])
            else:
                bg_name = "Solid Color (Fallback)"
                
            # Render HUD elements
            draw_hud(output_frame, fps, filter_enabled, tracking_enabled, bg_name)
            
            # Draw persistent on-screen notifications if active
            current_time = time.perf_counter()
            if current_time < notification_expiry:
                font = cv2.FONT_HERSHEY_SIMPLEX
                (nw, nh), _ = cv2.getTextSize(notification_text, font, 0.45, 1)
                nx = (output_frame.shape[1] - nw) // 2
                ny = 150
                cv2.rectangle(output_frame, (nx - 10, ny - 20), (nx + nw + 10, ny + 10), (10, 45, 10), -1)
                cv2.putText(output_frame, notification_text, (nx, ny), font, 0.45, (100, 255, 100), 1, cv2.LINE_AA)
                
            # Display final frame
            cv2.imshow(WINDOW_NAME, output_frame)
            
            # Keyboard interaction
            key = cv2.waitKey(1) & 0xFF
            
            # Exit program
            if key in (ord('q'), ord('Q'), 27):  # 'q' or ESC
                break
                
            # Toggle filter
            elif key in (ord('f'), ord('F')):
                filter_enabled = not filter_enabled
                notification_text = f"Filter: {'ON' if filter_enabled else 'OFF'}"
                notification_expiry = current_time + 1.5
                
            # Toggle tracking mesh
            elif key in (ord('m'), ord('M')):
                tracking_enabled = not tracking_enabled
                notification_text = f"Mesh Tracking: {'ON' if tracking_enabled else 'OFF'}"
                notification_expiry = current_time + 1.5
                if tracking_enabled:
                    print("Loading tracking models (this may take a few seconds on first toggle)...")
                
            # Clear drawing canvas
            elif key in (ord('c'), ord('C')):
                tracking_manager.clear_drawing()
                notification_text = "Paint Cleared"
                notification_expiry = current_time + 1.5
                
            # Cycle background image
            elif key in (ord('b'), ord('B')):
                bg_manager.cycle_background()
                bg_name_short = (
                    os.path.basename(bg_manager.background_files[bg_manager.current_idx])
                    if bg_manager.background_files else "Solid Fallback"
                )
                notification_text = f"Background: {bg_name_short}"
                notification_expiry = current_time + 2.0
                
            # Screenshot / Save frame
            elif key in (ord('s'), ord('S')):
                # Create clean snapshot without HUD
                if filter_enabled:
                    snapshot_fg = anime_filter.process(raw_frame)
                else:
                    snapshot_fg = raw_frame
                snapshot = bg_manager.blend(snapshot_fg, mask)
                
                # Overlay tracking and drawing if active
                if tracking_enabled:
                    snapshot = tracking_manager.process_and_draw(snapshot)
                
                success, filepath = save_frame(snapshot)
                if success:
                    notification_text = f"Saved: {os.path.basename(filepath)}"
                    print(f"Saved snapshot to: {filepath}")
                else:
                    notification_text = "Error saving frame!"
                notification_expiry = current_time + 3.0
                
            # Reset defaults
            elif key in (ord('r'), ord('R')):
                filter_enabled = True
                tracking_enabled = False
                bg_manager.reset_to_default()
                segmenter.reset()
                tracking_manager.clear_drawing()
                notification_text = "Settings Reset"
                notification_expiry = current_time + 1.5
                print("Reset to default settings.")
                
    except Exception as e:
        print(f"\nAn unexpected exception occurred: {e}")
    finally:
        # Cleanup
        print("Cleaning up resources...")
        camera.release()
        segmenter.close()
        tracking_manager.close()
        cv2.destroyAllWindows()
        print("Application exited cleanly.")

if __name__ == "__main__":
    main()
