import cv2

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    cv2.imshow("Board", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break
