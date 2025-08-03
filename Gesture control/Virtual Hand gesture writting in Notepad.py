import time
import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import subprocess
import os
from collections import deque
import keyboard  # New library for shift key detection

# Function to open Paint
def open_paint():
    try:
        if os.name == 'nt':  # Windows
            subprocess.Popen('mspaint')
        elif os.name == 'posix':  # Mac/Linux
            subprocess.Popen(['open', '-a', 'Paint']) if os.uname().sysname == 'Darwin' else subprocess.Popen(['kolourpaint'])
        print("Paint opened")
        time.sleep(2)
        pyautogui.hotkey('alt', 'space')  # Maximize window
        pyautogui.press('x')
    except Exception as e:
        print(f"Error opening Paint: {e}")
    return True

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# Screen dimensions
screen_width, screen_height = pyautogui.size()

# Initialize webcam
camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not camera.isOpened():
    print("Camera error")
    exit()

# Open Paint
open_paint()

# Drawing variables
smooth_points = deque(maxlen=5)  # Smoothing buffer
prev_point = None

# Main loop
while True:
    ret, image = camera.read()
    if not ret:
        break

    # Check shift key state
    drawing = keyboard.is_pressed('shift')
    
    # Flip and convert image
    image = cv2.flip(image, 1)
    image_height, image_width, _ = image.shape
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Process hand detection
    output = hands.process(rgb_image)

    if output.multi_hand_landmarks:
        for hand_landmarks in output.multi_hand_landmarks:
            # Get index finger tip coordinates
            index_tip = hand_landmarks.landmark[8]
            mouse_x = int(screen_width * index_tip.x)
            mouse_y = int(screen_height * index_tip.y)
            
            # Advanced smoothing
            smooth_points.append((mouse_x, mouse_y))
            weights = np.linspace(1, 0.5, len(smooth_points))
            weights /= weights.sum()
            avg_x = int(np.average([p[0] for p in smooth_points], weights=weights))
            avg_y = int(np.average([p[1] for p in smooth_points], weights=weights))
            
            # Move cursor
            pyautogui.moveTo(avg_x, avg_y, duration=0.1)
            
            # Draw if shift is pressed
            if drawing:
                if prev_point:
                    # Draw line smoothly
                    steps = max(2, min(5, int(abs(avg_x - prev_point[0]) + int(abs(avg_y - prev_point[1])))))
                    for i in range(1, steps + 1):
                        x = int(prev_point[0] + (avg_x - prev_point[0]) * i/steps)
                        y = int(prev_point[1] + (avg_y - prev_point[1]) * i/steps)
                        pyautogui.dragTo(x, y, button='left', duration=0.05, _pause=False)
                else:
                    pyautogui.mouseDown(button='left')
            elif prev_point:  # Release if we were drawing
                pyautogui.mouseUp(button='left')
            
            prev_point = (avg_x, avg_y) if drawing else None

    # Visual feedback
    status = "DRAWING (SHIFT)" if drawing else "MOVING"
    cv2.putText(image, f"Status: {status}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(image, "Hold SHIFT to draw", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(image, "ESC to quit", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Show image
    cv2.imshow("Single Finger Drawing (SHIFT)", image)

    # Exit on ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Cleanup
camera.release()
cv2.destroyAllWindows()