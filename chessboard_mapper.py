import cv2
import numpy as np
import chess

prev_matrix = None
prev_fen_board = None
board = chess.Board()

# =============================
# CONFIG
# =============================
CAMERA_INDEX = 0
BOARD_SIZE = 800
SQUARES = 8
SQUARE_SIZE = BOARD_SIZE // SQUARES
PERSPECTIVE_FILE = "perspective.npy"

# Thresholds (tune if needed)
EMPTY_THRESHOLD = 180
WHITE_BLACK_THRESHOLD = 120

# =============================
# LOAD CAMERA FRAME
# =============================
cap = cv2.VideoCapture(CAMERA_INDEX)
ret, frame = cap.read()
cap.release()

if not ret:
    print("❌ Camera not detected")
    exit()

# =============================
# LOAD PERSPECTIVE MATRIX
# =============================
try:
    M = np.load(PERSPECTIVE_FILE)
except:
    print("❌ perspective.npy not found")
    print("Run calibrate_perspective.py first")
    exit()

# =============================
# WARP BOARD
# =============================
warped = cv2.warpPerspective(frame, M, (BOARD_SIZE, BOARD_SIZE))

# =============================
# UTILITY FUNCTIONS
# =============================
def get_square(img, row, col):
    y1 = row * SQUARE_SIZE
    y2 = (row + 1) * SQUARE_SIZE
    x1 = col * SQUARE_SIZE
    x2 = (col + 1) * SQUARE_SIZE
    return img[y1:y2, x1:x2]

def square_has_piece(square):
    gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
    return gray.mean() < EMPTY_THRESHOLD

def piece_color(square):
    gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
    return 'white' if gray.mean() > WHITE_BLACK_THRESHOLD else 'black'

# =============================
# BUILD BOARD MATRIX
# =============================
board_matrix = []

for row in range(8):
    row_data = []
    for col in range(8):
        square = get_square(warped, row, col)

        if not square_has_piece(square):
            row_data.append('.')
        else:
            color = piece_color(square)
            row_data.append('P' if color == 'white' else 'p')

        # draw grid for visualization
        cv2.rectangle(
            warped,
            (col * SQUARE_SIZE, row * SQUARE_SIZE),
            ((col + 1) * SQUARE_SIZE, (row + 1) * SQUARE_SIZE),
            (0, 255, 0),
            1
        )

    board_matrix.append(row_data)

# =============================
# SHOW WARPED BOARD WITH GRID
# =============================
cv2.imshow("Warped Board with Grid", warped)
cv2.waitKey(0)
cv2.destroyAllWindows()

# =============================
# PRINT BOARD MATRIX
# =============================
print("\nDetected Board Position:\n")
for row in board_matrix:
    print(" ".join(row))

# =============================
# MATRIX → FEN
# =============================
def matrix_to_fen(matrix):
    fen = ""
    for row in matrix:
        empty = 0
        for cell in row:
            if cell == '.':
                empty += 1
            else:
                if empty > 0:
                    fen += str(empty)
                    empty = 0
                fen += cell
        if empty > 0:
            fen += str(empty)
        fen += "/"
    return fen[:-1]

fen_board = matrix_to_fen(board_matrix)
full_fen = fen_board + " w KQkq - 0 1"

print("\nFEN:")
print(full_fen)
