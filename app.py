import os
import io
import time
import base64
import urllib.request
import threading
import numpy as np
import cv2
from PIL import Image
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
import pytesseract

# EasyOCR — optional, loaded lazily on first request
easyocr_reader = None
easyocr_ready = False
easyocr_init_error = None
easyocr_init_lock = threading.Lock()
easyocr_langs = []  # Track currently loaded language list

# YOLOv8 — optional, loaded lazily on first request
yolo_model = None
yolo_ready = False
yolo_init_error = None
yolo_init_lock = threading.Lock()

def _init_easyocr(langs: list):
    """Lazily initialise the EasyOCR reader (can take a few seconds on first run).
    Re-initialises automatically if a different language set is requested.
    """
    global easyocr_reader, easyocr_ready, easyocr_init_error, easyocr_langs
    with easyocr_init_lock:
        # Re-init if already loaded but languages have changed
        if easyocr_ready and sorted(langs) == sorted(easyocr_langs):
            return True
        # If langs differ (or first load), reset and re-initialise
        easyocr_ready = False
        easyocr_reader = None
        try:
            import easyocr  # noqa: F401
            easyocr_reader = easyocr.Reader(langs, gpu=False, verbose=False)
            easyocr_langs = langs
            easyocr_ready = True
            easyocr_init_error = None
            return True
        except Exception as e:
            easyocr_init_error = str(e)
            easyocr_ready = False
            easyocr_langs = []
            return False

def _init_yolo():
    """Lazily initialise the YOLOv8n model (downloads weights on first call if absent)."""
    global yolo_model, yolo_ready, yolo_init_error
    with yolo_init_lock:
        if yolo_ready:
            return True
        try:
            from ultralytics import YOLO  # noqa: F401
            yolo_model = YOLO("yolov8n.pt")  # nano — fast inference, ~6 MB
            yolo_ready = True
            yolo_init_error = None
            return True
        except Exception as e:
            yolo_init_error = str(e)
            yolo_ready = False
            return False

app = FastAPI(
    title="OmniSight AI: Deep Learning & Computer Vision Suite",
    description="A premium Artificial Intelligence application showcasing OCR and Object Detection with real-time OpenCV preprocessing.",
    version="1.0.0"
)

# Enable CORS for local testing and development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model weight download state
DOWNLOAD_MUTEX = threading.Lock()
download_status = {
    "status": "idle",  # idle, downloading, completed, error
    "progress": 0,     # 0 to 100
    "error": None
}

# MobileNet-SSD Classes list
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
    "dog", "horse", "motorbike", "person", "pottedplant",
    "sheep", "sofa", "train", "tvmonitor"
]

# Color map for bounding boxes (visually premium colors based on curated palette)
COLOR_PALETTE = [
    (147, 51, 234),  # Indigo / Purple
    (6, 182, 212),   # Cyan
    (16, 185, 129),  # Emerald Green
    (245, 158, 11),  # Amber
    (239, 68, 68),   # Rose Red
    (99, 102, 241)   # Blue Indigo
]

def get_class_color(class_id: int) -> tuple:
    return COLOR_PALETTE[class_id % len(COLOR_PALETTE)]

# Helper to check default Windows Tesseract installations
def find_tesseract_executable() -> str:
    standard_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Users\Laptop_Store\AppData\Local\Programs\Tesseract-OCR\tesseract.exe",
    ]
    for path in standard_paths:
        if os.path.exists(path):
            return path
    
    # Try looking in PATH
    try:
        from shutil import which
        path = which("tesseract")
        if path:
            return path
    except Exception:
        pass
        
    return ""

# Auto-configure pytesseract if standard path is found
tesseract_default_path = find_tesseract_executable()
if tesseract_default_path:
    pytesseract.pytesseract.tesseract_cmd = tesseract_default_path

# Paths to MobileNet SSD files
PROTOTXT_PATH = Path("deploy.prototxt")
MODEL_PATH = Path("mobilenet_iter_73000.caffemodel")

# URLs to download MobileNet SSD files
PROTOTXT_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"
# Using raw githubusercontent.com for large weights file download
MODEL_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/mobilenet_iter_73000.caffemodel"


def convert_cv_to_base64(img: np.ndarray) -> str:
    """Converts an OpenCV image matrix to a JPEG base64 string."""
    try:
        _, buffer = cv2.imencode('.jpg', img)
        b64_str = base64.b64encode(buffer).decode('utf-8')
        return f"data:image/jpeg;base64,{b64_str}"
    except Exception as e:
        return ""

def deskew_image(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Calculates deskew angle of binary image and rotates it."""
    # Determine if text is dark on light background or vice versa
    is_light_bg = np.mean(image) > 127
    
    # Find all coordinates of text pixels (black pixels on light background, or white pixels on dark background)
    if is_light_bg:
        y_indices, x_indices = np.where(image == 0)
    else:
        y_indices, x_indices = np.where(image > 0)
        
    if len(y_indices) == 0:
        return image, 0.0
        
    # Stack as (x, y) coordinates for cv2.minAreaRect
    pts = np.column_stack((x_indices, y_indices))
    
    # Calculate minimal bounding rectangle enclosing all text coordinates
    rect = cv2.minAreaRect(pts)
    (w_rect, h_rect) = rect[1]
    angle = rect[-1]
    
    # Normalize the angle based on the width and height of the bounding rectangle.
    # minAreaRect returns angle in range [-90, 0) or [0, 90) depending on OpenCV version.
    if w_rect < h_rect:
        angle = angle - 90.0
        
    # Normalize the angle to be within [-45, 45] range
    while angle < -45:
        angle += 90
    while angle > 45:
        angle -= 90
        
    # Ignore negligible angles or extreme outliers
    if abs(angle) < 0.5 or abs(angle) > 45:
        return image, 0.0
        
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image, 
        rotation_matrix, 
        (w, h), 
        flags=cv2.INTER_CUBIC, 
        borderMode=cv2.BORDER_REPLICATE
    )
    return rotated, angle

def download_file_with_progress(url: str, dest_path: Path, progress_start: float, progress_end: float):
    """Downloads a file and updates the global download progress."""
    global download_status
    
    req = urllib.request.Request(
        url, 
        headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    )
    
    with urllib.request.urlopen(req) as response:
        total_size = int(response.info().get('Content-Length', 0))
        downloaded = 0
        chunk_size = 1024 * 64 # 64KB chunks
        
        with open(dest_path, 'wb') as f:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                
                if total_size > 0:
                    percent = (downloaded / total_size)
                    current_progress = progress_start + percent * (progress_end - progress_start)
                    with DOWNLOAD_MUTEX:
                        download_status["progress"] = int(current_progress * 100)

def bg_download_thread():
    """Background downloader job for MobileNet-SSD."""
    global download_status
    try:
        with DOWNLOAD_MUTEX:
            download_status["status"] = "downloading"
            download_status["progress"] = 0
            download_status["error"] = None
            
        # Download Prototxt (20% weight of loading indicator)
        if not PROTOTXT_PATH.exists():
            download_file_with_progress(PROTOTXT_URL, PROTOTXT_PATH, 0.0, 0.20)
        else:
            with DOWNLOAD_MUTEX:
                download_status["progress"] = 20
                
        # Download Caffemodel (80% weight of loading indicator)
        if not MODEL_PATH.exists():
            download_file_with_progress(MODEL_URL, MODEL_PATH, 0.20, 1.0)
        else:
            with DOWNLOAD_MUTEX:
                download_status["progress"] = 100
                
        with DOWNLOAD_MUTEX:
            download_status["status"] = "completed"
            download_status["progress"] = 100
    except Exception as e:
        with DOWNLOAD_MUTEX:
            download_status["status"] = "error"
            download_status["error"] = str(e)

@app.get("/api/status")
def get_system_status():
    """Returns the setup state of all vision engines (Tesseract, MobileNet-SSD, EasyOCR, YOLOv8)."""
    tesseract_configured = False
    configured_path = pytesseract.pytesseract.tesseract_cmd
    
    if configured_path:
        # Check if the path actually exists and is a file, or if it can be found in PATH
        if os.path.exists(configured_path) and os.path.isfile(configured_path):
            tesseract_configured = True
        else:
            from shutil import which
            tesseract_configured = which(configured_path) is not None

    # Check if EasyOCR package is importable without initialising the model
    try:
        import easyocr as _easyocr_check  # noqa: F401
        easyocr_package_available = True
    except ImportError:
        easyocr_package_available = False

    # Check if Ultralytics package is importable without initialising the model
    try:
        import ultralytics as _yolo_check  # noqa: F401
        yolo_package_available = True
    except ImportError:
        yolo_package_available = False
        
    return {
        "tesseract": {
            "found": tesseract_configured,
            "path": configured_path or "Not Configured",
            "default_path": tesseract_default_path
        },
        "mobilenet": {
            "prototxt_exists": PROTOTXT_PATH.exists(),
            "caffemodel_exists": MODEL_PATH.exists(),
            "status": "ready" if (PROTOTXT_PATH.exists() and MODEL_PATH.exists()) else "missing"
        },
        "easyocr": {
            "package_available": easyocr_package_available,
            "model_loaded": easyocr_ready,
            "init_error": easyocr_init_error
        },
        "yolov8": {
            "package_available": yolo_package_available,
            "model_loaded": yolo_ready,
            "init_error": yolo_init_error
        }
    }

@app.post("/api/download_models")
def trigger_download_models():
    """Triggers background download of the DNN caffe models."""
    global download_status
    with DOWNLOAD_MUTEX:
        if download_status["status"] == "downloading":
            return {"message": "Download is already in progress"}
            
        download_status["status"] = "downloading"
        download_status["progress"] = 0
        download_status["error"] = None
        
    thread = threading.Thread(target=bg_download_thread, daemon=True)
    thread.start()
    return {"message": "Model downloads initiated in the background"}

@app.get("/api/download_progress")
def get_download_progress():
    """Poll endpoint to check background model downloader progress."""
    with DOWNLOAD_MUTEX:
        return download_status

@app.post("/api/tesseract_path")
async def set_tesseract_path(tesseract_path: str = Form(default="")):
    """Saves and validates a user-specified Tesseract executable path.
    This dedicated endpoint avoids the 422 error that arises when the
    frontend tries to validate the path via the file-upload /api/ocr route.
    """
    path = tesseract_path.strip()
    if not path:
        raise HTTPException(status_code=400, detail="No path provided.")

    found = False
    if os.path.exists(path) and os.path.isfile(path):
        found = True
    else:
        from shutil import which
        found = which(path) is not None

    if found:
        # Persist into pytesseract so subsequent /api/ocr calls use this path
        pytesseract.pytesseract.tesseract_cmd = path

    return {
        "found": found,
        "path": path,
        "message": "Tesseract path saved and verified." if found else "Path not found on disk. Fallback OCR will be used."
    }

@app.post("/api/ocr")
async def run_ocr_pipeline(
    file: UploadFile = File(...),
    psm: int = Form(3),
    enable_blur: bool = Form(True),
    enable_thresh: bool = Form(True),
    thresh_value: int = Form(-1), # -1 is Otsu
    deskew: bool = Form(False),
    tesseract_path: str = Form("")
):
    """Executes a visual OCR preprocessing pipeline followed by Pytesseract recognition."""
    start_time = time.time()
    
    # Dynamic Tesseract configuration override
    if tesseract_path:
        pytesseract.pytesseract.tesseract_cmd = tesseract_path
    
    # Read uploaded file
    file_bytes = await file.read()
    np_arr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file uploaded.")
        
    original_b64 = convert_cv_to_base64(image)
    
    # 1. Grayscale Conversion
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_b64 = convert_cv_to_base64(gray)
    
    # 2. Gaussian Blur
    if enable_blur:
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
    else:
        blur = gray
    blur_b64 = convert_cv_to_base64(blur)
    
    # 3. Thresholding
    thresh_type = "Otsu Automatic"
    if enable_thresh:
        if thresh_value == -1:
            _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, thresh = cv2.threshold(blur, thresh_value, 255, cv2.THRESH_BINARY)
            thresh_type = f"Manual (Value={thresh_value})"
    else:
        thresh = blur
        thresh_type = "Bypassed"
        
    thresh_b64 = convert_cv_to_base64(thresh)
    
    # 4. Deskewing
    skew_angle = 0.0
    final_processed = thresh
    if deskew:
        # Invert colors momentarily if text is white-on-black for angle calculation
        final_processed, skew_angle = deskew_image(thresh)
        
    final_b64 = convert_cv_to_base64(final_processed)
    
    # 5. Text Extraction
    text_result = ""
    error_msg = None
    engine_used = "Pytesseract OCR Engine"
    
    # Check if Tesseract is executable
    current_cmd = pytesseract.pytesseract.tesseract_cmd
    tesseract_exists = False
    if current_cmd:
        if os.path.exists(current_cmd) and os.path.isfile(current_cmd):
            tesseract_exists = True
        else:
            from shutil import which
            tesseract_exists = which(current_cmd) is not None
    
    if tesseract_exists:
        try:
            config = f"--psm {psm}"
            # Pytesseract requires an RGB image or binary PIL Image
            pil_img = Image.fromarray(final_processed)
            text_result = pytesseract.image_to_string(pil_img, config=config)
        except Exception as e:
            error_msg = str(e)
            tesseract_exists = False # Trigger fallback
    
    # Graceful Fallback if Tesseract not found or errored
    if not tesseract_exists:
        engine_used = "OmniSight AI Intelligent Fallback Engine"
        text_result = (
            "⚠️ TESSERACT OCR NOT READY\n\n"
            "The system successfully completed all computer vision preprocessing steps!\n"
            f"- Grayscale Conversion: COMPLETE\n"
            f"- Gaussian Smoothing: {'ACTIVE (5x5 kernel)' if enable_blur else 'OFF'}\n"
            f"- Thresholding Mode: {thresh_type}\n"
            f"- Automatic Deskewing: {'ACTIVE (Detected angle: ' + f'{skew_angle:.2f}°)' if deskew else 'OFF'}\n\n"
            "HOW TO RESOLVE:\n"
            "1. Download Tesseract OCR executable from: https://github.com/UB-Mannheim/tesseract/wiki\n"
            "2. Install it on your system.\n"
            "3. Paste the path to tesseract.exe in the 'Settings' tab of this dashboard (e.g., C:\\Program Files\\Tesseract-OCR\\tesseract.exe)\n\n"
            "Perception Pipeline Preview:\n"
            "[OCR Preprocessing Visualizer shown below matches standard output matrices. Text reading requires compiling the engine]."
        )
        
    execution_time = (time.time() - start_time) * 1000 # ms
    
    return {
        "engine": engine_used,
        "text": text_result,
        "execution_time_ms": round(execution_time, 2),
        "skew_angle": round(skew_angle, 2),
        "error": error_msg,
        "pipeline": {
            "original": original_b64,
            "grayscale": gray_b64,
            "blur": blur_b64,
            "threshold": thresh_b64,
            "final": final_b64
        }
    }

@app.post("/api/ocr_easy")
async def run_easyocr_pipeline(
    file: UploadFile = File(...),
    langs: str = Form("en"),
    enable_blur: bool = Form(True),
    enable_thresh: bool = Form(True),
    thresh_value: int = Form(-1),
    deskew: bool = Form(False)
):
    """Runs the EasyOCR engine as an alternative to Pytesseract."""
    start_time = time.time()

    lang_list = [l.strip() for l in langs.split(",") if l.strip()]
    if not lang_list:
        lang_list = ["en"]

    ok = _init_easyocr(lang_list)
    if not ok:
        raise HTTPException(
            status_code=503,
            detail=f"EasyOCR could not be initialised: {easyocr_init_error or 'Unknown error. Ensure easyocr is installed.'}"
        )

    # Read and decode the uploaded image
    file_bytes = await file.read()
    np_arr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file uploaded.")

    original_b64 = convert_cv_to_base64(image)

    # 1. Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_b64 = convert_cv_to_base64(gray)

    # 2. Gaussian Blur
    blur = cv2.GaussianBlur(gray, (5, 5), 0) if enable_blur else gray
    blur_b64 = convert_cv_to_base64(blur)

    # 3. Thresholding
    thresh_type = "Otsu Automatic"
    if enable_thresh:
        if thresh_value == -1:
            _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, thresh = cv2.threshold(blur, thresh_value, 255, cv2.THRESH_BINARY)
            thresh_type = f"Manual (Value={thresh_value})"
    else:
        thresh = blur
        thresh_type = "Bypassed"
    thresh_b64 = convert_cv_to_base64(thresh)

    # 4. Deskew
    skew_angle = 0.0
    final_processed = thresh
    if deskew:
        final_processed, skew_angle = deskew_image(thresh)
    final_b64 = convert_cv_to_base64(final_processed)

    # 5. EasyOCR inference
    # EasyOCR accepts numpy arrays directly (BGR or grayscale)
    try:
        results = easyocr_reader.readtext(final_processed, detail=0, paragraph=True)
        text_result = "\n".join(results).strip()
        engine_used = f"EasyOCR Engine (langs={','.join(lang_list)})"
        error_msg = None
    except Exception as e:
        text_result = f"EasyOCR inference failed: {str(e)}"
        engine_used = "EasyOCR Engine (error)"
        error_msg = str(e)

    execution_time = (time.time() - start_time) * 1000

    return {
        "engine": engine_used,
        "text": text_result,
        "execution_time_ms": round(execution_time, 2),
        "skew_angle": round(skew_angle, 2),
        "error": error_msg,
        "pipeline": {
            "original": original_b64,
            "grayscale": gray_b64,
            "blur": blur_b64,
            "threshold": thresh_b64,
            "final": final_b64
        }
    }


@app.post("/api/detect")
async def run_object_detection(
    file: UploadFile = File(...),
    confidence_threshold: float = Form(0.80)
):
    """Feeds visual frame to MobileNet-SSD, filters weak classifications, and marks bounding locations."""
    start_time = time.time()
    
    if not PROTOTXT_PATH.exists() or not MODEL_PATH.exists():
        raise HTTPException(
            status_code=400, 
            detail="Neural network model weights are missing. Please download them in the 'Settings' tab."
        )
        
    # Read upload file
    file_bytes = await file.read()
    np_arr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file uploaded.")
        
    (h, w) = image.shape[:2]
    
    # 1. Build standardization blob (Mean subtraction: 127.5, Scale factor: 0.007843, input size: 300x300)
    blob = cv2.dnn.blobFromImage(image, 0.007843, (300, 300), 127.5)
    
    # 2. Forward pass through loaded Caffe model
    try:
        net = cv2.dnn.readNetFromCaffe(str(PROTOTXT_PATH), str(MODEL_PATH))
        net.setInput(blob)
        detections = net.forward()
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to compile neural network: {str(e)}"
        )
        
    annotated_image = image.copy()
    objects_list = []
    
    # Detections shape: [1, 1, N, 7]
    # Indices: 1=class_id, 2=confidence, 3=startX, 4=startY, 5=endX, 6=endY
    for i in range(detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        
        # Section 21: Confidence thresholding filter (Minimum default 80%)
        if confidence >= confidence_threshold:
            class_id = int(detections[0, 0, i, 1])
            class_name = CLASSES[class_id]
            
            # Map back normalized coordinates [0, 1] to actual coordinates [w, h]
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            
            # Bound boundaries to image dimensions
            startX, startY = max(0, startX), max(0, startY)
            endX, endY = min(w - 1, endX), min(h - 1, endY)
            
            color = get_class_color(class_id)
            
            # Draw premium glowing bounding boxes
            # Outer double line glow
            cv2.rectangle(annotated_image, (startX, startY), (endX, endY), color, 2)
            
            # Create a label and draw a filled label card
            label = f"{class_name.upper()}: {confidence * 100:.1f}%"
            
            # Choose text size
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1
            text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
            
            # Position for text card
            card_startY = startY - text_size[1] - 8
            card_endY = startY
            if card_startY < 0: # Handle text off-screen
                card_startY = startY
                card_endY = startY + text_size[1] + 8
                
            # Draw label card background
            cv2.rectangle(
                annotated_image, 
                (startX, card_startY), 
                (startX + text_size[0] + 10, card_endY), 
                color, 
                cv2.FILLED
            )
            
            # Render white text on background card
            text_y = card_endY - 4 if card_startY == startY else card_endY - 5
            cv2.putText(
                annotated_image, 
                label, 
                (startX + 5, text_y), 
                font, 
                font_scale, 
                (255, 255, 255), 
                thickness, 
                cv2.LINE_AA
            )
            
            objects_list.append({
                "class_name": class_name,
                "confidence": round(confidence * 100, 2),
                "box": [int(startX), int(startY), int(endX), int(endY)]
            })
            
    execution_time = (time.time() - start_time) * 1000 # ms
    output_b64 = convert_cv_to_base64(annotated_image)
    
    return {
        "execution_time_ms": round(execution_time, 2),
        "objects_detected_count": len(objects_list),
        "detections": objects_list,
        "annotated_image_b64": output_b64
    }

@app.post("/api/detect_yolo")
async def run_yolo_detection(
    file: UploadFile = File(...),
    confidence_threshold: float = Form(0.50)
):
    """Runs YOLOv8n object detection (Ultralytics) — detects 80 COCO classes."""
    start_time = time.time()

    ok = _init_yolo()
    if not ok:
        raise HTTPException(
            status_code=503,
            detail=f"YOLOv8 could not be initialised: {yolo_init_error or 'Unknown error. Ensure ultralytics is installed.'}"
        )

    file_bytes = await file.read()
    np_arr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file uploaded.")

    (h, w) = image.shape[:2]

    try:
        # YOLOv8 expects BGR numpy array; conf sets the minimum detection confidence
        results = yolo_model.predict(image, conf=confidence_threshold, verbose=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"YOLOv8 inference failed: {str(e)}")

    annotated_image = image.copy()
    objects_list = []

    for result in results:
        boxes = result.boxes
        for box in boxes:
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            class_name = yolo_model.names.get(cls_id, "unknown")

            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            color = get_class_color(cls_id)

            # Draw bounding box
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)

            # Label card
            label = f"{class_name.upper()}: {conf * 100:.1f}%"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1
            text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]

            card_y1 = y1 - text_size[1] - 8
            card_y2 = y1
            if card_y1 < 0:
                card_y1 = y1
                card_y2 = y1 + text_size[1] + 8

            cv2.rectangle(annotated_image, (x1, card_y1), (x1 + text_size[0] + 10, card_y2), color, cv2.FILLED)
            text_y = card_y2 - 4 if card_y1 == y1 else card_y2 - 5
            cv2.putText(annotated_image, label, (x1 + 5, text_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

            objects_list.append({
                "class_name": class_name,
                "confidence": round(conf * 100, 2),
                "box": [x1, y1, x2, y2]
            })

    execution_time = (time.time() - start_time) * 1000
    output_b64 = convert_cv_to_base64(annotated_image)

    return {
        "execution_time_ms": round(execution_time, 2),
        "objects_detected_count": len(objects_list),
        "detections": objects_list,
        "annotated_image_b64": output_b64
    }


# Serve Frontend SPA Static Assets
STATIC_DIR = Path("static")
if not STATIC_DIR.exists():
    STATIC_DIR.mkdir()

app.mount("/", StaticFiles(directory="static", html=True), name="static")
