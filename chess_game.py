import cv2
import numpy as np
import chess
import chess.engine
import winsound
import time

# =============================
# CONFIG
# =============================
CAMERA_INDEX = 0
BOARD_SIZE = 800
PERSPECTIVE_FILE = "perspective.npy"
STOCKFISH_PATH = "stockfish/stockfish-windows-x86-64-avx2.exe"  # Update this path

# Crop margins (adjust if needed)
TOP = 0
BOTTOM = 0
LEFT = 0
RIGHT = 0

# Thresholds
EMPTY_THRESHOLD = 180
WHITE_BLACK_THRESHOLD = 120

# =============================
# GLOBAL STATE
# =============================
board = chess.Board()
prev_matrix = None
engine = None

# =============================
# UTILITY FUNCTIONS
# =============================
def load_perspective_matrix():
    try:
        return np.load(PERSPECTIVE_FILE)
    except:
        print("❌ perspective.npy not found")
        print("Run calibrate_perspective.py first")
        exit()

def capture_board_image():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("❌ Camera not detected")
        return None
    return frame

def warp_board(frame, M):
    warped = cv2.warpPerspective(frame, M, (BOARD_SIZE, BOARD_SIZE))
    
    # Crop to playable area
    playable = warped[
        TOP:BOARD_SIZE - BOTTOM,
        LEFT:BOARD_SIZE - RIGHT
    ]
    return playable

def get_square(img, row, col):
    h, w = img.shape[:2]
    square_size = h // 8
    
    y1 = row * square_size
    y2 = (row + 1) * square_size
    x1 = col * square_size
    x2 = (col + 1) * square_size
    return img[y1:y2, x1:x2]

def square_has_piece(square):
    gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
    return gray.mean() < EMPTY_THRESHOLD

def piece_color(square):
    gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
    return 'white' if gray.mean() > WHITE_BLACK_THRESHOLD else 'black'

def detect_board_matrix(img):
    board_matrix = []
    
    for row in range(8):
        row_data = []
        for col in range(8):
            square = get_square(img, row, col)
            
            if not square_has_piece(square):
                row_data.append('.')
            else:
                color = piece_color(square)
                row_data.append('P' if color == 'white' else 'p')
        
        board_matrix.append(row_data)
    
    return board_matrix

def matrix_pos_to_square(row, col):
    file = chr(ord('a') + col)
    rank = str(8 - row)
    return file + rank

def find_changes(prev, curr):
    changes = []
    for r in range(8):
        for c in range(8):
            if prev[r][c] != curr[r][c]:
                changes.append((r, c, prev[r][c], curr[r][c]))
    return changes

def detect_move(prev_matrix, curr_matrix):
    if prev_matrix is None:
        return None
    
    changes = find_changes(prev_matrix, curr_matrix)
    
    if len(changes) == 2:
        from_sq = None
        to_sq = None
        
        for r, c, old, new in changes:
            square = matrix_pos_to_square(r, c)
            if old != '.' and new == '.':
                from_sq = square
            elif old == '.' and new != '.':
                to_sq = square
        
        if from_sq and to_sq:
            return from_sq + to_sq
    
    return None

def print_board_visual(matrix):
    print("\n  a b c d e f g h")
    print("  ---------------")
    for i, row in enumerate(matrix):
        print(f"{8-i}|{' '.join(row)}|{8-i}")
    print("  ---------------")
    print("  a b c d e f g h\n")

def play_sound(frequency=1000, duration=300):
    try:
        winsound.Beep(frequency, duration)
    except:
        pass  # Sound not available on this system

# =============================
# GAME LOOP
# =============================
def main():
    global board, prev_matrix, engine
    
    print("♟️  Chess Robot - Starting Game")
    print("=" * 50)
    
    # Load perspective matrix
    M = load_perspective_matrix()
    
    # Initialize Stockfish
    try:
        engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
        print("✅ Stockfish engine loaded")
    except Exception as e:
        print(f"❌ Failed to load Stockfish: {e}")
        print("Download Stockfish and update STOCKFISH_PATH")
        return
    
    print("\n📋 Instructions:")
    print("1. Make your move on the physical board")
    print("2. Press ENTER when ready")
    print("3. Wait for AI response")
    print("4. Make AI's move on the board")
    print("5. Repeat")
    print("\nPress Ctrl+C to quit\n")
    
    try:
        while not board.is_game_over():
            # Show current position
            print(f"\n{'='*50}")
            print(f"Move {board.fullmove_number} - {'White' if board.turn else 'Black'} to play")
            print(board)
            print(f"{'='*50}")
            
            if board.turn == chess.WHITE:
                # Human's turn (White)
                print("\n👤 Your turn (White)")
                input("Make your move and press ENTER...")
                
                # Capture board state
                frame = capture_board_image()
                if frame is None:
                    continue
                
                warped = warp_board(frame, M)
                curr_matrix = detect_board_matrix(warped)
                
                # Detect move
                move_uci = detect_move(prev_matrix, curr_matrix)
                
                if move_uci:
                    try:
                        move = chess.Move.from_uci(move_uci)
                        
                        if move in board.legal_moves:
                            board.push(move)
                            prev_matrix = curr_matrix
                            print(f"✅ Move detected: {move.uci()}")
                            play_sound(800, 200)
                        else:
                            print(f"❌ Illegal move: {move_uci}")
                            print("Please undo and try again")
                            play_sound(400, 500)
                            
                    except Exception as e:
                        print(f"❌ Invalid move: {e}")
                        play_sound(400, 500)
                else:
                    print("❌ No move detected or invalid change")
                    print("Changes detected:", find_changes(prev_matrix, curr_matrix) if prev_matrix else "First move")
                    
                    # Ask if user wants to set initial position
                    if prev_matrix is None:
                        print("\n⚠️  This is the first scan. Setting as starting position.")
                        prev_matrix = curr_matrix
                    
            else:
                # AI's turn (Black)
                print("\n🤖 Computer's turn (Black)")
                print("Thinking...")
                
                try:
                    result = engine.play(board, chess.engine.Limit(time=1.0))
                    ai_move = result.move
                    board.push(ai_move)
                    
                    print(f"\n🎯 Computer plays: {ai_move.uci()}")
                    print(f"   From {chess.square_name(ai_move.from_square)} to {chess.square_name(ai_move.to_square)}")
                    
                    play_sound(1200, 300)
                    
                    print("\n📍 Make this move on the board:")
                    print(f"   Move piece from {chess.square_name(ai_move.from_square).upper()} to {chess.square_name(ai_move.to_square).upper()}")
                    
                    input("\nPress ENTER after making the computer's move...")
                    
                    # Update prev_matrix after AI move
                    frame = capture_board_image()
                    if frame:
                        warped = warp_board(frame, M)
                        prev_matrix = detect_board_matrix(warped)
                    
                except Exception as e:
                    print(f"❌ AI error: {e}")
        
        # Game over
        print("\n" + "="*50)
        print("🏁 GAME OVER")
        print("="*50)
        print(board)
        print("\nResult:", board.result())
        
        if board.is_checkmate():
            print("Checkmate!")
            play_sound(1500, 1000)
        elif board.is_stalemate():
            print("Stalemate!")
        elif board.is_insufficient_material():
            print("Draw - Insufficient material")
        
    except KeyboardInterrupt:
        print("\n\n👋 Game interrupted by user")
    
    finally:
        if engine:
            engine.quit()
            print("✅ Engine closed")

if __name__ == "__main__":
    main()
