"""
Test Chess Piece Classifier on Real Board
"""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

# =============================
# CONFIG
# =============================
CAMERA_INDEX = 0
BOARD_SIZE = 800
PERSPECTIVE_FILE = "perspective.npy"
MODEL_PATH = "models/piece_classifier.h5"

TOP = 0
BOTTOM = 0
LEFT = 0
RIGHT = 0

IMG_SIZE = (96, 96)
CLASSES = ['wp', 'wn', 'wb', 'wr', 'wq', 'wk',
           'bp', 'bn', 'bb', 'br', 'bq', 'bk', 'empty']

# Piece symbols for display
PIECE_SYMBOLS = {
    'wp': '♙', 'wn': '♘', 'wb': '♗', 'wr': '♖', 'wq': '♕', 'wk': '♔',
    'bp': '♟', 'bn': '♞', 'bb': '♝', 'br': '♜', 'bq': '♛', 'bk': '♚',
    'empty': '·'
}

def load_model():
    """Load trained model"""
    print("📦 Loading model...")
    try:
        model = keras.models.load_model(MODEL_PATH)
        print(f"✅ Model loaded: {MODEL_PATH}")
        return model
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        print("Train model first: python train_piece_classifier.py")
        return None

def detect_piece(model, square_img):
    """
    Detect piece type in a square
    """
    # Preprocess
    img = cv2.resize(square_img, IMG_SIZE)
    img = img.astype('float32')
    
    # Add batch dimension
    img_batch = np.expand_dims(img, axis=0)
    
    # Predict
    predictions = model.predict(img_batch, verbose=0)[0]
    
    # Get top prediction
    class_idx = np.argmax(predictions)
    confidence = predictions[class_idx]
    piece_type = CLASSES[class_idx]
    
    return piece_type, confidence

def get_square(img, row, col):
    """Extract square from board"""
    h, w = img.shape[:2]
    square_size = h // 8
    
    y1 = row * square_size
    y2 = (row + 1) * square_size
    x1 = col * square_size
    x2 = (col + 1) * square_size
    
    return img[y1:y2, x1:x2]

def detect_board(model, img):
    """Detect all pieces on the board"""
    board_matrix = []
    confidence_matrix = []
    
    for row in range(8):
        row_pieces = []
        row_conf = []
        
        for col in range(8):
            square = get_square(img, row, col)
            piece, conf = detect_piece(model, square)
            row_pieces.append(piece)
            row_conf.append(conf)
        
        board_matrix.append(row_pieces)
        confidence_matrix.append(row_conf)
    
    return board_matrix, confidence_matrix

def board_to_fen(board_matrix):
    """Convert board matrix to FEN notation"""
    # Convert piece codes to FEN characters
    piece_map = {
        'wp': 'P', 'wn': 'N', 'wb': 'B', 'wr': 'R', 'wq': 'Q', 'wk': 'K',
        'bp': 'p', 'bn': 'n', 'bb': 'b', 'br': 'r', 'bq': 'q', 'bk': 'k',
        'empty': '.'
    }
    
    fen_rows = []
    for row in board_matrix:
        fen_row = ""
        empty_count = 0
        
        for piece in row:
            fen_piece = piece_map.get(piece, '.')
            
            if fen_piece == '.':
                empty_count += 1
            else:
                if empty_count > 0:
                    fen_row += str(empty_count)
                    empty_count = 0
                fen_row += fen_piece
        
        if empty_count > 0:
            fen_row += str(empty_count)
        
        fen_rows.append(fen_row)
    
    return '/'.join(fen_rows)

def print_board(board_matrix, confidence_matrix):
    """Print board in a nice format"""
    print("\n  a b c d e f g h")
    print("  ----------------")
    
    for i, (row, conf_row) in enumerate(zip(board_matrix, confidence_matrix)):
        rank = 8 - i
        symbols = [PIECE_SYMBOLS.get(p, '?') for p in row]
        print(f"{rank}|{' '.join(symbols)}|{rank}")
    
    print("  ----------------")
    print("  a b c d e f g h\n")
    
    # Show low confidence warnings
    low_conf_squares = []
    for row in range(8):
        for col in range(8):
            conf = confidence_matrix[row][col]
            if conf < 0.8:
                square_name = f"{chr(ord('a')+col)}{8-row}"
                piece = board_matrix[row][col]
                low_conf_squares.append((square_name, piece, conf))
    
    if low_conf_squares:
        print("⚠️  Low confidence detections:")
        for square, piece, conf in low_conf_squares:
            print(f"   {square}: {piece} ({conf*100:.1f}%)")

def main():
    print("="*60)
    print("🧪 CHESS PIECE CLASSIFIER TEST")
    print("="*60)
    
    # Load model
    model = load_model()
    if model is None:
        return
    
    # Load perspective matrix
    try:
        M = np.load(PERSPECTIVE_FILE)
        print("✅ Perspective calibration loaded")
    except:
        print("❌ perspective.npy not found!")
        print("Run calibrate_perspective.py first")
        return
    
    # Open camera
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print("❌ Camera not detected!")
        return
    
    print("\n📹 Camera opened")
    print("\n⌨️  CONTROLS:")
    print("   SPACE = Detect board")
    print("   ESC   = Exit")
    print("   S     = Save FEN to file")
    
    current_fen = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Warp perspective
        warped = cv2.warpPerspective(frame, M, (BOARD_SIZE, BOARD_SIZE))
        playable = warped[TOP:BOARD_SIZE-BOTTOM, LEFT:BOARD_SIZE-RIGHT]
        
        # Draw grid
        display = playable.copy()
        h, w = display.shape[:2]
        square_size = h // 8
        
        for i in range(9):
            cv2.line(display, (0, i*square_size), (w, i*square_size), (0, 255, 0), 1)
            cv2.line(display, (i*square_size, 0), (i*square_size, h), (0, 255, 0), 1)
        
        # Show
        cv2.imshow("Piece Classifier Test", display)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == 27:  # ESC
            break
        
        elif key == ord(' '):  # SPACE
            print("\n🔍 Detecting board...")
            
            board_matrix, confidence_matrix = detect_board(model, playable)
            
            print_board(board_matrix, confidence_matrix)
            
            current_fen = board_to_fen(board_matrix)
            print("FEN:", current_fen + " w KQkq - 0 1")
            
            # Calculate average confidence
            all_conf = [c for row in confidence_matrix for c in row]
            avg_conf = np.mean(all_conf)
            print(f"\n📊 Average confidence: {avg_conf*100:.1f}%")
        
        elif key == ord('s') or key == ord('S'):
            if current_fen:
                with open('detected_fen.txt', 'w') as f:
                    f.write(current_fen + " w KQkq - 0 1\n")
                print("\n💾 FEN saved to: detected_fen.txt")
            else:
                print("\n⚠️  Detect board first (press SPACE)")
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n👋 Test complete")

if __name__ == "__main__":
    main()
