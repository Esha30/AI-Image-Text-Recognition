import cv2
import numpy as np

def generate_invoice():
    # Create white canvas
    img = np.ones((600, 500, 3), dtype=np.uint8) * 255
    
    # Draw dark slate header
    cv2.rectangle(img, (20, 20), (480, 80), (30, 20, 10), cv2.FILLED)
    cv2.putText(img, "OMNISIGHT AI SYSTEM", (40, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    
    # Write invoice details
    cv2.putText(img, "INVOICE", (20, 140), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    
    cv2.putText(img, "Invoice No:  OS-2026-93821", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 50), 1, cv2.LINE_AA)
    cv2.putText(img, "Date:        2026-05-22", (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 50), 1, cv2.LINE_AA)
    cv2.putText(img, "Due Date:    2026-06-22", (20, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 50), 1, cv2.LINE_AA)
    
    # Table headers
    cv2.rectangle(img, (20, 260), (480, 290), (220, 220, 220), cv2.FILLED)
    cv2.putText(img, "Description", (30, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "Qty", (330, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "Price", (410, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    
    # Table rows
    cv2.putText(img, "AI Recognition Framework", (30, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(img, "1", (340, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(img, "$850.00", (410, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    
    cv2.putText(img, "Industrial OCR Library Setup", (30, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(img, "1", (340, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(img, "$600.00", (410, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    
    # Table divider
    cv2.line(img, (20, 400), (480, 400), (150, 150, 150), 1)
    
    # Total
    cv2.putText(img, "Total Due:", (280, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, "$1,450.00", (390, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    
    # Footer
    cv2.putText(img, "Thank you for using OmniSight AI!", (130, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1, cv2.LINE_AA)
    cv2.putText(img, "Perception System Verified.", (150, 545), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 200, 120), 1, cv2.LINE_AA)
    
    cv2.imwrite("static/demo_invoice.jpg", img)
    print("[SUCCESS] Created static/demo_invoice.jpg")

def generate_tilted():
    # Create white canvas
    img = np.ones((400, 600, 3), dtype=np.uint8) * 255
    
    # Add clean text
    cv2.putText(img, "OMNISIGHT AI TRAINING KIT", (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, "INTELLIGENT SYSTEM TEST FRAME", (50, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, "Testing spatial image alignment and deskewing...", (50, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 50, 50), 1, cv2.LINE_AA)
    cv2.putText(img, "The neural pipeline straightens this tilted angle", (50, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 50, 50), 1, cv2.LINE_AA)
    cv2.putText(img, "before committing pixels into the Tesseract grids.", (50, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 50, 50), 1, cv2.LINE_AA)
    
    cv2.putText(img, "Angle offset calculated programmatically.", (50, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1, cv2.LINE_AA)
    
    # Rotate image slightly to simulate skew (e.g. -12 degrees)
    angle = -12.0
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    # Fill border with white so we don't get black triangles
    tilted_img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    
    cv2.imwrite("static/demo_tilted.jpg", tilted_img)
    print("[SUCCESS] Created static/demo_tilted.jpg")

def generate_plate():
    # Create black canvas
    img = np.ones((200, 500, 3), dtype=np.uint8) * 40
    
    # Draw yellow license plate border and background
    cv2.rectangle(img, (20, 20), (480, 180), (200, 230, 255), 4) # outer border
    cv2.rectangle(img, (24, 24), (476, 176), (30, 180, 245), cv2.FILLED) # amber fill
    
    # License plate lettering
    cv2.putText(img, "OS-786-AI", (84, 126), cv2.FONT_HERSHEY_DUPLEX, 2.0, (20, 20, 20), 5, cv2.LINE_AA)
    
    # Small detail plates
    cv2.rectangle(img, (35, 35), (75, 75), (20, 20, 20), cv2.FILLED)
    cv2.putText(img, "IND", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    
    cv2.imwrite("static/demo_plate.jpg", img)
    print("[SUCCESS] Created static/demo_plate.jpg")

if __name__ == "__main__":
    generate_invoice()
    generate_tilted()
    generate_plate()
