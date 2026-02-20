import numpy as np
import cv2
import math
import pyautogui
import time

# Open Camera
capture = cv2.VideoCapture(0)

# Cooldown variables to prevent spamming jumps
last_jump_time = 0
jump_cooldown = 0.5  # Seconds between jumps

while capture.isOpened():

    # Capture frames from the camera
    ret, frame = capture.read()
    if not ret:
        break

    # Flip frame for mirror view (easier to use)
    frame = cv2.flip(frame, 1)

    # Get hand data from the rectangle sub window
    # Define the region of interest (ROI) box
    cv2.rectangle(frame, (100, 100), (300, 300), (0, 255, 0), 2)
    crop_image = frame[100:300, 100:300]

    # Apply Gaussian blur
    blur = cv2.GaussianBlur(crop_image, (3, 3), 0)

    # Change color-space from BGR -> HSV
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # Create a binary image where white will be skin colors and rest is black
    # You might need to tweak these values slightly depending on your room lighting
    mask2 = cv2.inRange(hsv, np.array([0, 20, 70]), np.array([20, 255, 255]))

    # Kernel for morphological transformation
    kernel = np.ones((5, 5))

    # Apply morphological transformations to filter out the background noise
    dilation = cv2.dilate(mask2, kernel, iterations=1)
    erosion = cv2.erode(dilation, kernel, iterations=1)

    # Apply Gaussian Blur and Threshold
    filtered = cv2.GaussianBlur(erosion, (3, 3), 0)
    ret, thresh = cv2.threshold(filtered, 127, 255, 0)

    # Find contours
    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    try:
        # Find contour with maximum area
        contour = max(contours, key=lambda x: cv2.contourArea(x))

        # FIX 1: Ignore small noise blobs. Only process if it's big enough to be a hand.
        if cv2.contourArea(contour) > 2000:
            
            # Create bounding rectangle around the contour
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(crop_image, (x, y), (x + w, y + h), (0, 0, 255), 0)

            # Find convex hull
            hull = cv2.convexHull(contour)

            # Draw contour
            drawing = np.zeros(crop_image.shape, np.uint8)
            cv2.drawContours(drawing, [contour], -1, (0, 255, 0), 0)
            cv2.drawContours(drawing, [hull], -1, (0, 0, 255), 0)

            # Find convexity defects
            hull = cv2.convexHull(contour, returnPoints=False)
            defects = cv2.convexityDefects(contour, hull)

            count_defects = 0

            # Use cosine rule to find angle of the far point
            for i in range(defects.shape[0]):
                s, e, f, d = defects[i, 0]
                
                # FIX 2: THE DEPTH FILTER
                # 'd' is the depth of the defect. If d is small (< 10000), it's just a 
                # wrinkle or shadow, not a finger gap. We skip it.
                if d > 10000: 
                    start = tuple(contour[s][0])
                    end = tuple(contour[e][0])
                    far = tuple(contour[f][0])

                    a = math.sqrt((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2)
                    b = math.sqrt((far[0] - start[0]) ** 2 + (far[1] - start[1]) ** 2)
                    c = math.sqrt((end[0] - far[0]) ** 2 + (end[1] - far[1]) ** 2)
                    
                    # Calculate angle
                    angle = (math.acos((b ** 2 + c ** 2 - a ** 2) / (2 * b * c)) * 180) / 3.14

                    # If angle <= 90 draw a circle at the far point
                    if angle <= 90:
                        count_defects += 1
                        cv2.circle(crop_image, far, 1, [0, 0, 255], -1)

                    cv2.line(crop_image, start, end, [0, 255, 0], 2)

            # Press SPACE if condition is match
            # We usually need 4 defects for 5 fingers open.
            if count_defects >= 4:
                current_time = time.time()
                # FIX 3: COOLDOWN to stop "double jumping"
                if current_time - last_jump_time > jump_cooldown:
                    pyautogui.press('space')
                    last_jump_time = current_time
                    cv2.putText(frame, "JUMP", (115, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, 2, 2)

    except Exception as e:
        pass

    # Show required images
    cv2.imshow("Gesture", frame)
    
    # Optional: Show the threshold mask to debug lighting
    # cv2.imshow("Mask", thresh) 

    # Close the camera if 'q' is pressed
    if cv2.waitKey(1) == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()
