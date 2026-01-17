import cv2
from ultralytics import YOLO

# --- CONFIGURATION (Match these to your laptop folders) ---
model_path = 'best (3).pt'       # Put best.pt in the same folder as this script
image_path = '172685774_2_pg31.png'   # Put a test image here
# --------------------------------------------------------

# 1. Load the Model
model = YOLO(model_path)

# 2. Run Prediction
results = model(image_path)[0]

# 3. Load Image for Display
img = cv2.imread(image_path)

print(f"\nProcessing: {image_path}")

img_height = img.shape[0]

# 2. Start Loop
for box in results.boxes:
    # Get basic data from the model
    cls_id = int(box.cls[0])
    original_name = model.names[cls_id]
    conf = float(box.conf[0])
    x1, y1, x2, y2 = map(int, box.xyxy[0])

    # --- PART A: THE SWAP LOGIC 🚨 ---
    # Fix the "wrong sticker" problem
    if original_name == 'stamp':
        final_label = 'signature'  # Swap Stamp -> Signature
    else:
        final_label = 'stamp'      # Swap Signature -> Stamp
        
    # --- PART B: THE SMART LOGIC 🧠 ---
    # Calculate where the box is vertically (0.0 = Top, 1.0 = Bottom)
    center_y = (y1 + y2) / 2
    relative_y = center_y / img_height 

    # Determine the confidence threshold based on location
    if final_label == 'signature':
        if relative_y < 0.5: 
            # TOP HALF: Be strict! (It's probably noise)
            threshold = 0.65 
        else:
            # BOTTOM HALF: Be lenient! (It's likely a real signature)
            threshold = 0.15 
    else:
        # For Stamps, keep it standard (easy to detect)
        threshold = 0.25

    # Check if we should keep this box
    if conf < threshold:
        print(f"   ❌ Skipped {final_label} at y={relative_y:.2f} (Conf: {conf:.2f} < Threshold: {threshold})")
        continue # Skip this loop iteration, don't draw anything

    # --- PART C: DRAW & PRINT ---
    print(f"   ✅ FOUND: '{final_label}' at y={relative_y:.2f} (Conf: {conf:.2f})")

    # Green for Stamp, Red for Signature
    color = (0, 255, 0) if final_label == 'stamp' else (0, 0, 255)
    
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(img, f"{final_label} {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

# ... (Previous code remains the same)

# --- 4. RESIZE & SHOW (The Fix) ---
# Resize image to 800 pixels tall so it fits on your screen
height = 800
width = int(img.shape[1] * (height / img.shape[0]))
resized_img = cv2.resize(img, (width, height))

cv2.imshow("Hackathon Result", resized_img)
cv2.waitKey(0)
cv2.destroyAllWindows()