import os
import sys
import time
import subprocess
import webbrowser
import threading

# Reconfigure stdout/stderr to support UTF-8 emojis on Windows terminal
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

def install_package(package):
    """Installs a python package programmatically."""
    print(f"🔧 Installing missing library: {package}...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

def check_dependencies():
    """Validates python dependencies are fully satisfied."""
    print("🖥️  Diagnosing computer vision dependencies...")
    
    required = {
        "fastapi": "fastapi",
        "uvicorn": "uvicorn",
        "cv2": "opencv-python",
        "numpy": "numpy",
        "PIL": "pillow",
        "pytesseract": "pytesseract"
    }
    
    for module, pip_name in required.items():
        try:
            __import__(module)
            print(f"  ✅ {pip_name} is already installed.")
        except ImportError:
            try:
                install_package(pip_name)
            except Exception as e:
                print(f"  ❌ Failed to install {pip_name}: {e}")
                print("Please run 'pip install -r requirements.txt' manually.")
                sys.exit(1)
                
    print("🚀 All libraries verified successfully!\n")

def open_browser_when_ready(url, delay=1.5):
    """Waits for the server to spin up and launches the user's web browser."""
    def worker():
        time.sleep(delay)
        print(f"🌐 Launching visual perception suite at {url}...")
        webbrowser.open(url)
    threading.Thread(target=worker, daemon=True).start()

def main():
    print("=" * 60)
    print("          OMNISIGHT AI DEEP LEARNING & VISION BOOTSTRAPPER")
    print("=" * 60)
    
    # 1. Self-heal dependencies
    check_dependencies()
    
    # 2. Check for Tesseract locally
    standard_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Users\Laptop_Store\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
    ]
    tesseract_found = False
    for path in standard_paths:
        if os.path.exists(path):
            print(f"🔍 Auto-detected Google Tesseract OCR Engine at:\n   {path}\n")
            tesseract_found = True
            break
            
    if not tesseract_found:
        print("⚠️  Google Tesseract OCR Engine was not found in standard paths.")
        print("   The dashboard will execute in simulated/fallback OCR mode.")
        print("   You can easily hook up Tesseract inside the 'Control Panel' tab!\n")

    # 3. Schedule automatic browser opening
    host = "127.0.0.1"
    port = 8000
    app_url = f"http://{host}:{port}"
    open_browser_when_ready(app_url)
    
    # 4. Spin up FastAPI backend via Uvicorn
    import uvicorn
    print(f"📡 Initializing FastAPI web server on {host}:{port}...")
    try:
        uvicorn.run("app:app", host=host, port=port, reload=True)
    except KeyboardInterrupt:
        print("\n👋 Server shutdown cleanly. Goodbye!")
    except Exception as e:
        print(f"\n❌ Server crashed: {e}")

if __name__ == "__main__":
    main()
