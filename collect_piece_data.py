"""
Chess Piece Data Collection Tool
Click on squares to capture and label piece images for training
"""

import cv2
import numpy as np
import os
from datetime import datetime

# =============================
# CONFIG
# =============================
CAMERA_INDEX = 0
BOARD_SIZE = 800
PERSPECTIVE_FILE = "perspective.npy"
OUTPUT_DIR = "piece_dataset"

# Crop margins (adjust to match your setup)
TOP = 0
BOTTOM = 0
LEFT = 0
RIGHT = 0

# Piece labels
PIECE_LABELS = {
    '1': ('wp', 'White Pawn'),
    '2': ('wn', 'White Knight'),
    '3': ('wb', 'White Bishop'),
    '4': ('wr', 'White Rook'),
    '5': ('wq', 'White Queen'),
    '6': ('wk', 'White King'),
    '7': ('bp', 'Black Pawn'),
    '8': ('bn', 'Black Knight'),
    '9': ('bb', 'Black Bishop'),
    '0': ('br', 'Black Rook'),
    'q': ('bq', 'Black Queen'),
    'k': ('bk', 'Black King'),
    'e': ('empty', 'Empty Square')
}

# =============================
# GLOBAL STATE
# =============================
selected_square = None
current_label = None
image_counts = {}

def create_dataset_folders():
    """Create folder structure for dataset"""
    for split in ['train', 'val']:
        for label_code, (label, _) in PIECE_LABELS.items():
            folder = os.path.join(OUTPUT_DIR, split, label)
            os.makedirs(folder, exist_ok=True)
            if label not in image_counts:
                # Count existing images
                existing = len([f for f in os.listdir(folder) if f.endswith('.png')])
                image_counts[label] = existing

def mouse_callback(event, x, y, flags, param):
    """Handle mouse clicks on the board"""
    global selected_square
    
    if event == cv2.EVENT_LBUTTONDOWN:
        # Determine which square was clicked
        h, w = param['image'].shape[:2]
        square_size = h // 8
        
        row = y // square_size
        col = x // square_size
        
        if 0 <= row < 8 and 0 <= col < 8:
            selected_square = (row, col)
            print(f"\n✓ Selected square: {chr(ord('a')+col)}{8-row}")

def get_square_image(img, row, col):
    """Extract a square from the board"""
    h, w = img.shape[:2]
    square_size = h // 8
    
    y1 = row * square_size
    y2 = (row + 1) * square_size
    x1 = col * square_size
    x2 = (col + 1) * square_size
    
    return img[y1:y2, x1:x2]

def save_piece_image(square_img, label):
    """Save captured piece image"""
    global image_counts
    
    # Determine train/val split (80/20)
    split = 'train' if np.random.random() < 0.8 else 'val'
    
    # Create filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    count = image_counts.get(label, 0)
    filename = f"{label}_{count:04d}_{timestamp}.png"
    
    # Save path
    filepath = os.path.join(OUTPUT_DIR, split, label, filename)
    
    # Resize to standard size (96x96 is good for MobileNet)
    resized = cv2.resize(square_img, (96, 96))
    
    # Save
    cv2.imwrite(filepath, resized)
    
    # Update count
    image_counts[label] = count + 1
    
    print(f"💾 Saved: {filepath}")
    print(f"📊 Total {label} images: {image_counts[label]}")

def draw_ui(img, selected_square, current_label):
    """Draw UI overlay on image"""
    display = img.copy()
    h, w = display.shape[:2]
    square_size = h // 8
    
    # Draw grid
    for i in range(9):
        cv2.line(display, (0, i*square_size), (w, i*square_size), (0, 255, 0), 1)
        cv2.line(display, (i*square_size, 0), (i*square_size, h), (0, 255, 0), 1)
    
    # Highlight selected square
    if selected_square:
        row, col = selected_square
        cv2.rectangle(display,
                     (col*square_size, row*square_size),
                     ((col+1)*square_size, (row+1)*square_size),
                     (0, 255, 255), 3)
    
    # Add labels
    for i in range(8):
        file_label = chr(ord('a') + i)
        cv2.putText(display, file_label, 
                   (i*square_size + square_size//2 - 5, h - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        rank_label = str(8 - i)
        cv2.putText(display, rank_label, 
                   (5, i*square_size + square_size//2 + 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    return display

def print_instructions():
    """Print instructions to console"""
    print("\n" + "="*60)
    print("🎓 CHESS PIECE DATA COLLECTION TOOL")
    print("="*60)
    print("\n📋 INSTRUCTIONS:")
    print("1. Click on a square with the piece you want to capture")
    print("2. Press the number key for the piece type:")
    print()
    print("   WHITE PIECES:")
    print("   1 = ♙ Pawn     2 = ♘ Knight   3 = ♗ Bishop")
    print("   4 = ♖ Rook     5 = ♕ Queen    6 = ♔ King")
    print()
    print("   BLACK PIECES:")
    print("   7 = ♟ Pawn     8 = ♞ Knight   9 = ♝ Bishop")
    print("   0 = ♜ Rook     Q = ♛ Queen    K = ♚ King")
    print()
    print("   E = Empty square")
    print()
    print("3. Image will be saved automatically")
    print("4. Repeat for all pieces")
    print()
    print("💡 TIPS:")
    print("   - Capture each piece from multiple squares")
    print("   - Vary lighting slightly (move pieces around)")
    print("   - Capture 100-200 images per piece type")
    print("   - Don't forget empty squares!")
    print()
    print("⌨️  CONTROLS:")
    print("   ESC = Exit")
    print("   C   = Show current counts")
    print("   R   = Refresh camera view")
    print()
    print("="*60)

def print_counts():
    """Print current image counts"""
    print("\n" + "="*60)
    print("📊 CURRENT IMAGE COUNTS")
    print("="*60)
    
    for label_code, (label, name) in sorted(PIECE_LABELS.items()):
        count = image_counts.get(label, 0)
        bar = "█" * (count // 5)
        print(f"{name:20} ({label}): {count:4d} {bar}")
    
    total = sum(image_counts.values())
    print("="*60)
    print(f"TOTAL IMAGES: {total}")
    print("="*60)

def main():
    global selected_square, current_label
    
    print_instructions()
    
    # Create dataset folders
    create_dataset_folders()
    print_counts()
    
    # Load perspective matrix
    try:
        M = np.load(PERSPECTIVE_FILE)
        print("\n✅ Perspective calibration loaded")
    except:
        print("\n❌ perspective.npy not found!")
        print("Run calibrate_perspective.py first")
        return
    
    # Open camera
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print("❌ Camera not detected!")
        return
    
    print("\n📹 Camera opened. Click on squares to capture pieces!")
    
    # Create window
    cv2.namedWindow("Piece Data Collection")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read frame")
            break
        
        # Warp perspective
        warped = cv2.warpPerspective(frame, M, (BOARD_SIZE, BOARD_SIZE))
        playable = warped[TOP:BOARD_SIZE-BOTTOM, LEFT:BOARD_SIZE-RIGHT]
        
        # Draw UI
        display = draw_ui(playable, selected_square, current_label)
        
        # Set mouse callback
        cv2.setMouseCallback("Piece Data Collection", mouse_callback, 
                            {'image': playable})
        
        # Show instructions on image
        info_y = 20
        cv2.putText(display, "Click square, then press piece key (1-6=white, 7-0QK=black, E=empty)", 
                   (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        if selected_square:
            row, col = selected_square
            square_name = f"{chr(ord('a')+col)}{8-row}"
            cv2.putText(display, f"Selected: {square_name} - Press piece key to save", 
                       (10, info_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        cv2.imshow("Piece Data Collection", display)
        
        # Handle keyboard
        key = cv2.waitKey(1) & 0xFF
        
        if key == 27:  # ESC
            print("\n👋 Exiting data collection")
            break
        
        elif key == ord('c') or key == ord('C'):
            print_counts()
        
        elif key == ord('r') or key == ord('R'):
            print("\n🔄 Refreshing view")
            continue
        
        elif chr(key) in PIECE_LABELS:
            if selected_square is None:
                print("⚠️  Select a square first (click on the board)")
            else:
                # Get label
                label_code = chr(key)
                label, name = PIECE_LABELS[label_code]
                
                # Extract square
                row, col = selected_square
                square_img = get_square_image(playable, row, col)
                
                # Save image
                save_piece_image(square_img, label)
                print(f"✅ Captured {name} from {chr(ord('a')+col)}{8-row}")
                
                # Clear selection
                selected_square = None
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Final summary
    print("\n" + "="*60)
    print("📊 FINAL SUMMARY")
    print("="*60)
    print_counts()
    
    # Check readiness
    min_images = 50
    ready_pieces = [label for label, count in image_counts.items() 
                    if count >= min_images]
    
    print(f"\n✅ Pieces with {min_images}+ images: {len(ready_pieces)}/13")
    
    if len(ready_pieces) >= 13:
        print("\n🎉 Dataset ready for training!")
        print(f"Total images collected: {sum(image_counts.values())}")
        print("\nNext step: Run training script")
        print("   python train_piece_classifier.py")
    else:
        missing = [label for label, count in image_counts.items() 
                  if count < min_images]
        print(f"\n⚠️  Need more images for: {', '.join(missing)}")
        print(f"Collect at least {min_images} images per piece type")

if __name__ == "__main__":
    main()
