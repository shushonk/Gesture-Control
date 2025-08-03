import cv2
import mediapipe as mp
import pyautogui
import time
import math

# Initialize MediaPipe modules
mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# Initialize Hands and Face Mesh
hands = mp_hands.Hands()
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)

# Get screen width and height for cursor movement
screen_width, screen_height = pyautogui.size()

# Initialize webcam
camera = cv2.VideoCapture(0)

# Check if the camera is successfully opened
if not camera.isOpened():
    print("Error: Unable to access the camera.")
    exit()
 
# Variables to control the click event interval
last_click_time = 0
click_interval = 0.5  # Minimum time between clicks (in seconds)

# Eye blink detection variables
EYE_AR_THRESH = 0.25  # Threshold for eye aspect ratio to consider a blink
EYE_AR_CONSEC_FRAMES = 2  # Number of consecutive frames to register a blink
blink_counter = 0
blink_detected = False

# Face Mesh indices for left and right eyes
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

def eye_aspect_ratio(eye_landmarks):
    # Calculate vertical distances
    vertical1 = math.dist(eye_landmarks[1], eye_landmarks[5])
    vertical2 = math.dist(eye_landmarks[2], eye_landmarks[4])
    
    # Calculate horizontal distance
    horizontal = math.dist(eye_landmarks[0], eye_landmarks[3])
    
    # Calculate eye aspect ratio
    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear

# Main loop for hand gesture and eye blink control
while True:
    ret, image = camera.read()

    if not ret:
        print("Failed to capture image from camera.")
        break

    # Flip the image horizontally for a natural interaction and convert to RGB
    image = cv2.flip(image, 1)
    image_height, image_width, _ = image.shape
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Process the image for hands and face
    hand_output = hands.process(rgb_image)
    face_output = face_mesh.process(rgb_image)

    # Initialize status messages
    status_message = "Ready"
    click_status = "No Click"
    eye_status = "Eyes Open"

    # Eye blink detection
    if face_output.multi_face_landmarks:
        for face_landmarks in face_output.multi_face_landmarks:
            # Get left and right eye landmarks
            left_eye = []
            right_eye = []
            
            for id in LEFT_EYE:
                lm = face_landmarks.landmark[id]
                x = int(lm.x * image_width)
                y = int(lm.y * image_height)
                left_eye.append((x, y))
                
            for id in RIGHT_EYE:
                lm = face_landmarks.landmark[id]
                x = int(lm.x * image_width)
                y = int(lm.y * image_height)
                right_eye.append((x, y))
            
            # Calculate eye aspect ratio for both eyes
            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)
            ear = (left_ear + right_ear) / 2.0
            
            # Check for blink
            if ear < EYE_AR_THRESH:
                blink_counter += 1
                if blink_counter >= EYE_AR_CONSEC_FRAMES:
                    blink_detected = True
                    eye_status = "Blink Detected"
            else:
                if blink_counter > 0:
                    blink_counter -= 1
                blink_detected = False
                eye_status = "Eyes Open"
            
            # Draw eye landmarks (optional)
            for point in left_eye + right_eye:
                cv2.circle(image, point, 2, (0, 255, 0), -1)

    # Hand gesture detection and control
    if hand_output.multi_hand_landmarks:
        for hand_landmarks in hand_output.multi_hand_landmarks:
            # Draw hand landmarks and lines between them
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Track thumb and index finger tips for control
            thumb_tip = None
            index_tip = None

            for id, landmark in enumerate(hand_landmarks.landmark):
                x = int(landmark.x * image_width)
                y = int(landmark.y * image_height)

                # Draw circles at each landmark point for visibility
                if id == 8:  # Index finger tip (move the cursor)
                    index_tip = (x, y)
                    cv2.circle(image, (x, y), 10, (0, 255, 255), -1)
                if id == 4:  # Thumb tip (for click detection)
                    thumb_tip = (x, y)
                    cv2.circle(image, (x, y), 10, (0, 255, 255), -1)

            if index_tip and thumb_tip:
                # Scale the positions to the screen size
                mouse_x = int(screen_width / image_width * index_tip[0])
                mouse_y = int(screen_height / image_height * index_tip[1])

                # Move the mouse cursor
                try:
                    pyautogui.moveTo(mouse_x, mouse_y)
                except Exception as e:
                    print(f"Error moving mouse: {e}")

                # Calculate distance between thumb and index finger tips
                distance = abs(thumb_tip[1] - index_tip[1])

                # Update the status message with the distance
                status_message = f"Distance: {distance:.2f}"

                # Trigger click if the distance between thumb and index finger is small OR if blink detected
                if (distance < 20 or blink_detected) and time.time() - last_click_time > click_interval:
                    try:
                        pyautogui.click()
                        click_status = "Click Triggered"
                        last_click_time = time.time()  # Update the last click time
                        blink_detected = False  # Reset blink detection after click
                    except Exception as e:
                        print(f"Error triggering click: {e}")

    # Display the image with landmarks and status
    cv2.putText(image, f"Status: {status_message}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(image, f"Click Status: {click_status}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(image, f"Eye Status: {eye_status}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Show the image with landmarks
    cv2.imshow("Hand Gesture & Eye Blink Control", image)

    # Exit the program if 'ESC' or 'q' is pressed
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC key
        break
    elif key == ord('q'):  # 'q' key
        print("Exiting the program...")
        break

# Release the camera and close all OpenCV windows
camera.release()
cv2.destroyAllWindows()