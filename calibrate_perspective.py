import cv2
import numpy as np

CAMERA_INDEX = 0
BOARD_SIZE = 800

points = []

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))
        print(f"Point {len(points)}:", x, y)

cap = cv2.VideoCapture(CAMERA_INDEX)
ret, frame = cap.read()
cap.release()

if not ret:
    print("❌ Camera not detected")
    exit()

cv2.imshow("Click 4 Corners: TL, TR, BR, BL", frame)
cv2.setMouseCallback("Click 4 Corners: TL, TR, BR, BL", mouse_callback)

while True:
    if len(points) == 4:
        break
    cv2.waitKey(1)

cv2.destroyAllWindows()

src = np.array(points, dtype=np.float32)
dst = np.array([
    [0, 0],
    [BOARD_SIZE, 0],
    [BOARD_SIZE, BOARD_SIZE],
    [0, BOARD_SIZE]
], dtype=np.float32)

M = cv2.getPerspectiveTransform(src, dst)
np.save("perspective.npy", M)

print("✅ perspective.npy saved successfully")
