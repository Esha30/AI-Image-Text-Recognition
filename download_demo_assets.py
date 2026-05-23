import urllib.request
import os
import sys

# Reconfigure stdout/stderr to support UTF-8 emojis on Windows terminal
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

def download_file(url, dest):
    print(f"[FETCHING] Fetching: {url} ...")
    try:
        req = urllib.request.Request(
            url, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req) as response, open(dest, 'wb') as out_file:
            out_file.write(response.read())
        print(f"  [SUCCESS] Saved to {dest}")
    except Exception as e:
        print(f"  [ERROR] Error downloading {dest}: {e}")

def main():
    os.makedirs("static", exist_ok=True)
    
    # Photographic assets for Object Detection testing
    assets = {
        "static/demo_workspace.jpg": "https://images.unsplash.com/photo-1499951360447-b19be8fe80f5?auto=format&fit=crop&w=600&q=80",
        "static/demo_animals.jpg": "https://images.unsplash.com/photo-1543466835-00a7907e9de1?auto=format&fit=crop&w=600&q=80"
    }
    
    for dest, url in assets.items():
        if not os.path.exists(dest):
            download_file(url, dest)
        else:
            print(f"  👍 {dest} already exists.")

if __name__ == "__main__":
    main()
