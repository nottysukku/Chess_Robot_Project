import cv2

cap = cv2.VideoCapture(0)
ret, frame = cap.read()
cap.release()

cv2.imshow("Original", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
