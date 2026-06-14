import cv2
import numpy as np
import handtrackingmodule as htm

cap = cv2.VideoCapture(0)

cap.set(3, 1280)
cap.set(4, 720)

detector = htm.handDetector()

xp, yp = 0, 0
drawColor = (255, 0, 255)

imgCanvas = np.zeros((720, 1280, 3), np.uint8)

while True:

    success, img = cap.read()

    if not success:
        break

    img = cv2.flip(img, 1)

    # Color Bar
    cv2.rectangle(img, (0, 0), (320, 100), (255, 0, 255), cv2.FILLED)
    cv2.rectangle(img, (320, 0), (640, 100), (255, 0, 0), cv2.FILLED)
    cv2.rectangle(img, (640, 0), (960, 100), (0, 255, 0), cv2.FILLED)
    cv2.rectangle(img, (960, 0), (1280, 100), (0, 0, 0), cv2.FILLED)

    img = detector.findHands(img)
    lmList = detector.findPosition(img, draw=False)

    if len(lmList) != 0:

        x1, y1 = lmList[8][1:]   # Index Finger
        x2, y2 = lmList[12][1:]  # Middle Finger

        fingers = detector.fingersUp()

        # Selection Mode
        if fingers[1] == 1 and fingers[2] == 1:

            xp, yp = 0, 0

            cv2.rectangle(
                img,
                (x1, y1 - 25),
                (x2, y2 + 25),
                (0, 255, 0),
                cv2.FILLED
            )

            if y1 < 100:

                # Pink
                if 0 < x1 < 320:
                    drawColor = (255, 0, 255)

                # Blue
                elif 320 < x1 < 640:
                    drawColor = (255, 0, 0)

                # Green
                elif 640 < x1 < 960:
                    drawColor = (0, 255, 0)

                # Eraser
                elif 960 < x1 < 1280:
                    drawColor = (0, 0, 0)

        # Draw Mode
        elif fingers[1] == 1 and fingers[2] == 0:

            cv2.circle(
                img,
                (x1, y1),
                15,
                drawColor,
                cv2.FILLED
            )

            if xp == 0 and yp == 0:
                xp, yp = x1, y1

            thickness = 10

            if drawColor == (0, 0, 0):
                thickness = 50

            cv2.line(
                imgCanvas,
                (xp, yp),
                (x1, y1),
                drawColor,
                thickness
            )

            xp, yp = x1, y1

    imgGray = cv2.cvtColor(imgCanvas, cv2.COLOR_BGR2GRAY)

    _, imgInv = cv2.threshold(
        imgGray,
        50,
        255,
        cv2.THRESH_BINARY_INV
    )

    imgInv = cv2.cvtColor(
        imgInv,
        cv2.COLOR_GRAY2BGR
    )

    img = cv2.bitwise_and(img, imgInv)
    img = cv2.bitwise_or(img, imgCanvas)

    cv2.imshow("Virtual Painter", img)

    key = cv2.waitKey(1)

    if key == ord('s'):
         cv2.imwrite("drawing.png", imgCanvas)
         print("Drawing Saved")

    if key == ord('q'):
         break
    

cap.release()
cv2.destroyAllWindows()