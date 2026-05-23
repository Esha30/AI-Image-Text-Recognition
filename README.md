# 👁️ OmniSight AI — Deep Learning & Computer Vision Suite

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100.0%2B-009688.svg?style=flat&logo=FastAPI)](https://fastapi.tiangolo.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8.0%2B-white.svg?style=flat&logo=OpenCV&logoColor=red)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

OmniSight AI is a premium, high-performance web dashboard showcasing modern Artificial Intelligence and Computer Vision capabilities. Designed with a sleek, futuristic glassmorphic UI, it provides real-time interactive visualization of image processing pipelines, Optical Character Recognition (OCR), and Object Detection using deep convolutional neural networks.

---

## ✨ Key Features

### 1. 🔍 Advanced OCR Perception Engine
* **Dual Engines**: Seamlessly switch between **Tesseract OCR** (optimized for structured documents) and **EasyOCR** (ideal for scene text, handwriting, and multi-language photos).
* **Interactive Preprocessing Pipeline**: Watch raw RGB visual inputs convert in real-time through OpenCV operations:
  * **Grayscale Conversion** (Luminance intensity refinement)
  * **Gaussian Blur** (Noise reduction and texture softening)
  * **Adaptive Binarization** (Otsu Auto or manual threshold tuning)
  * **Automatic Deskewing** (Calculates tilt angle and rotates image to straighten it)
* **Interactive Step Visualizer**: Click through each pipeline phase (Original ➔ Grayscale ➔ Blur ➔ Binarization ➔ Deskewed) to see how the computer transforms pixels.
* **TTS Narration**: Synthesize extracted text into audio using native Web Speech API with customizable voices.
* **Actionable Outputs**: Easily copy extracted text to the clipboard or download it as a `.txt` file.

### 2. 🤖 Deep Learning Object Detection
* **Dual Object Detectors**:
  * **MobileNet-SSD**: Lightweight Caffe model detecting 21 standard object classes.
  * **YOLOv8 (Ultralytics)**: State-of-the-art CNN detecting 80 COCO classes.
* **Confidence Tuning**: Interactive slider (0% to 100%) to filter out weak predictions dynamically.
* **Classified Object Metrics**: Tabular listing of all detected entities, their bounding coordinates, and confidence levels.
* **Export Bounding Frames**: Save and download the annotated output canvas containing premium glowing bounding box indicators.

### 3. ⚙️ Control Panel & Status Panel
* **Live Integration Diagnostics**: Real-time status badges showing the setup state of PyTesseract, EasyOCR, MobileNet-SSD, and YOLOv8.
* **Dynamic Binary Paths**: Manually configure and verify your local Tesseract installation path directly from the dashboard.
* **Background Model Installer**: Download pre-trained weights for MobileNet-SSD directly from official servers inside the UI, complete with progress tracking.

---

## 🛠️ Technology Stack

* **Backend**: FastAPI, Uvicorn (Asynchronous high-performance Python web server)
* **Computer Vision**: OpenCV (Open Source Computer Vision Library), NumPy
* **Deep Learning Frameworks**: Ultralytics YOLOv8, PyTesseract, EasyOCR, PyTorch
* **Frontend**: Vanilla HTML5, CSS3 (Custom Glassmorphism design tokens), and Modern JavaScript ES6

---

## 📦 Installation & Setup

### Prerequisites
* **Python 3.8** or higher installed.
* **Tesseract OCR Engine** (Optional, required for Tesseract OCR tab):
  * **Windows**: Download and install the binary package from the [UB-Mannheim Wiki](https://github.com/UB-Mannheim/tesseract/wiki).
  * **Linux (Ubuntu/Debian)**: `sudo apt-get install tesseract-ocr`
  * **macOS**: `brew install tesseract`

### Step 1: Clone the Repository
```bash
git clone https://github.com/Esha30/AI-Image-Text-Recognition.git
cd AI-Image-Text-Recognition
```

### Step 2: Install Dependencies
Install all required libraries using the Python package manager:
```bash
pip install -r requirements.txt
```

### Step 3: Run the Application
Start the self-healing bootstrapper script:
```bash
python run.py
```
This script will automatically:
1. Verify and auto-install any missing dependencies.
2. Search standard system directories for Tesseract.
3. Start the FastAPI server on `http://127.0.0.1:8000`.
4. Launch your default web browser to the dashboard automatically.

---

## 🖥️ Screen Previews & Demos
The workspace includes built-in visual demo matrices so you can test all features instantly without uploading your own images:
* **OCR Demo**: Click `Demo Invoice`, `Demo Skewed Note`, or `Demo License Plate` on the OCR tab.
* **Object Detection Demo**: Click `Street View`, `Workspace Desk`, or `Pets` on the Object Detection tab.

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
