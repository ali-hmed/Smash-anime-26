# Real-Time Anime Webcam Filter

A modular, beginner-friendly desktop application written in Python that applies a real-time anime-inspired aesthetic filter to your webcam video feed while dynamically replacing your background. Built using OpenCV, MediaPipe Selfie Segmentation, and NumPy, it is optimized to run locally at 20–40 FPS on standard laptops without heavy AI dependencies (no Stable Diffusion, GANs, or GPU-bound models).

Now includes real-time cybernetic Face Mesh and Hand landmark tracking!

---

## 🛠️ Installation & Setup

1. **Clone or navigate** to the project directory:
   ```bash
   cd Smash-anime-26
   ```

2. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *(Supports Python 3.8+ up to Python 3.14.2+)*

---

## 🚀 How to Run

Launch the application using Python:
```bash
python main.py
```
Upon running, a window titled **"Anime Webcam Filter"** will open showing your webcam stream. Press **Q** or **ESC** inside the window to exit cleanly.

---

## 📂 Project Structure

```
Smash-anime-26/
├── main.py              # Entry point — orchestrates camera capture, CV pipelines, GUI, and event handlers
├── camera.py            # Captures frames from default camera, handles drops, and calculates smoothed FPS
├── segmentation.py      # Extracts the subject's mask using MediaPipe, applies morph cleanups & edge blur
├── filters.py           # Custom anime color-grading, skin bilateral filter, sharpening, and outline overlay
├── background.py        # Manages virtual backgrounds (scans directory, scales, caches, and blends)
├── tracking.py          # Tracks face mesh & hand landmarks, rendering neon-glowing overlay lines
├── utils.py             # Shared helpers (aspect-ratio resizing and timestamped frame-saving)
├── requirements.txt     # List of external Python library dependencies
└── assets/              
    ├── anime_background.jpg # Default generated anime-style background illustration
    ├── selfie_segmenter.tflite # Auto-downloaded person segmentation model
    ├── face_landmarker.task   # Auto-downloaded face mesh model (loaded on toggle)
    └── hand_landmarker.task   # Auto-downloaded hand skeleton model (loaded on toggle)
```

---

## 🔬 How It Works

### 1. Person Segmentation (`segmentation.py`)
- **Isolation**: Leverages **MediaPipe Selfie Segmentation**, which uses a lightweight neural network to output a probability mask of the person in real time.
- **Denoising**: Thresholds the mask and applies morphological opening (to discard small background noise dots) and closing (to patch small holes in the subject) using a circular structure element.
- **Anti-Flicker (Temporal Smoothing)**: Blends the current mask with the previous frame's mask using an exponential moving average (\(\alpha = 0.6\)). This prevents boundary jumping and flickering.
- **Feathering**: Runs a Gaussian Blur over the smoothed mask to soften boundaries, allowing the subject to blend seamlessly into virtual backgrounds.

### 2. Background Replacement (`background.py`)
- **Dynamic Assets**: Scans the `assets/` folder for `.jpg`, `.jpeg`, `.png`, and `.webp` images.
- **Aspect Scaling**: Resizes and clips the chosen background image to exactly fill the webcam's resolution, preserving aspect ratio.
- **Vectorized Blending**: Combines the stylized subject and virtual background using NumPy array broadcasting:
  \[
  I_{\text{out}} = I_{\text{stylized}} \times M + I_{\text{background}} \times (1 - M)
  \]
  To maintain a high frame rate, the background is loaded and cached in memory as a `float32` array to avoid repetitive conversions.

### 3. Anime Filter (`filters.py`)
Applied exclusively to the segmented person:
- **Skin Smoothing**: Applies a `cv2.bilateralFilter` which blurs out high-frequency texture noise (like pores or blemishes) while strictly retaining structural edges.
- **Vibrant Colors**: Boosts saturation by 25% in the HSV color space, rendering the scene in bright, pop colors.
- **Contrast & Brightness**: Increases contrast by 5% and boosts overall brightness slightly to resemble clean studio lighting.
- **Unsharp Masking**: Sharpens fine structures by subtracting a Gaussian-blurred version of the frame from itself.
- **Color Grading**: Employs a custom precomputed Lookup Table (LUT). Using smooth sine-wave interpolation, it applies cool tones to shadows/highlights (representing sky reflections) and warm tones to midtones (representing ambient sunlight).
- **Ink Outlines**: Runs a Canny edge detector on a median-blurred grayscale map, then alpha-blends these outlines onto the final image to mimic hand-drawn ink strokes.

### 4. Cybernetic Landmark Tracking (`tracking.py`)
- **Dual-Model Inference**: Employs **MediaPipe Face Landmarker** (478 3D landmarks) and **Hand Landmarker** (21 landmarks per hand) to detect your expressions and gestures.
- **Glowing Neon Rendering**: Draws connections (Tesselation, Contours, and Hand skeletons) onto a blank canvas, blurs it with a Gaussian kernel to form a soft glowing neon "aura", and then redraws a thin white core on top. The result is composited back onto the frame to achieve a high-end sci-fi/digital anime overlay.

---

## ⌨️ Keyboard Controls

Interact with the app while the window is active:

| Key | Action | Description |
|:---:|:---|:---|
| **Q** / **ESC** | **Quit** | Releases camera and exits the program cleanly. |
| **F** | **Toggle Filter** | Toggles the anime color and outline filter ON/OFF. |
| **M** | **Toggle Mesh** | Toggles the Face Mesh and Hand Skeleton tracking ON/OFF. *(Lazy-loads on first toggle)* |
| **B** | **Cycle Background** | Cycles through all images stored inside the `assets/` directory. |
| **S** | **Save Frame** | Saves a clean snapshot (without HUD elements) into a `captures/` folder. |
| **R** | **Reset Settings** | Re-enables the filter, disables tracking, selects the first background, and resets caches. |

---

## ⚠️ Known Limitations

1. **First-time Toggle Delay**: The first time you press `M`, the application downloads the face and hand landmarker files from Google's CDN. This can take a few seconds depending on your internet connection.
2. **Lighting & Silhouette Quality**: MediaPipe's segmentation performance depends on contrast. In dim settings or low-contrast backgrounds, mask boundaries might lose accuracy.
3. **Webcam Lock**: Only one application can access the webcam at a time. If another app (e.g., Zoom, Teams) is using it, the application will exit with an error.
4. **CPU Bounds**: Bilateral filtering on very high resolutions (e.g. 1080p+) can be CPU intensive. It defaults to 720p for a fluid experience.

---

## 🔮 Future Improvements

The modular architecture is designed to support the following enhancements without breaking existing modules:
- **AI Anime Face Stylization**: Integrate lightweight ONNX or TensorRT models (e.g. CartoonGAN or AnimeGAN).
- **Face & Body Feature Enhancements**: Highlight facial features (like enlarging/enhancing anime eyes or drawing hair shaders).
- **Multiple Simultaneous Filter Layers**: Create a layer stack to toggle sketching, retro-VHS, or pencil effects.
- **Video Recording**: Save the stream output directly as an MP4 file.
- **Background Blur Mode**: Support depth-of-field emulation (bokeh) by blurring the real background instead of replacing it.
- **Gesture Controls**: Control background cycles or filters with hand signals.
- **GPU Acceleration**: Add a CuPy or OpenCV CUDA path to accelerate bilateral filtering and blending.
- **Desktop Packaging**: Compile the modules into a single cross-platform executable using PyInstaller.
