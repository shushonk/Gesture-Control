import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)

# Screen and camera setup
screen_w, screen_h = pyautogui.size()
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

# Control settings
control_mode = "hand"  # "hand" or "eye"
click_threshold = 30
smoothing_factor = 0.3
eyes_closed_start = None
eyes_closed_threshold = 0.5  # seconds for click action
click_performed = False

# Landmarks
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

def calculate_eye_aspect_ratio(eye_landmarks, landmarks, frame_w, frame_h):
    """Calculate eye aspect ratio to detect blinks"""
    # Vertical eye landmarks
    top = landmarks.landmark[eye_landmarks[12]].y * frame_h
    bottom = landmarks.landmark[eye_landmarks[4]].y * frame_h
    
    # Horizontal eye landmarks
    left = landmarks.landmark[eye_landmarks[0]].x * frame_w
    right = landmarks.landmark[eye_landmarks[8]].x * frame_w
    
    # Calculate distances
    vertical_dist = abs(top - bottom)
    horizontal_dist = abs(left - right)
    
    # Avoid division by zero
    if horizontal_dist == 0:
        return 0
    
    ear = vertical_dist / horizontal_dist
    return ear

def are_eyes_closed(landmarks, frame_w, frame_h):
    """Check if eyes are closed using eye aspect ratio"""
    left_ear = calculate_eye_aspect_ratio(LEFT_EYE, landmarks, frame_w, frame_h)
    right_ear = calculate_eye_aspect_ratio(RIGHT_EYE, landmarks, frame_w, frame_h)
    
    # Threshold for closed eyes (adjust as needed)
    ear_threshold = 0.2
    return (left_ear < ear_threshold) and (right_ear < ear_threshold)

def map_to_screen(x, y, frame_w, frame_h, mode):
    """Map coordinates to screen with immediate response"""
    if mode == "hand":
        screen_x = int(x * screen_w / frame_w)
        screen_y = int(y * screen_h / frame_h)
    else:  # eye mode
        screen_x = int(screen_w/2 + (x - frame_w/2) * 2)
        screen_y = int(screen_h/2 + (y - frame_h/2) * 2)
    
    screen_x = max(0, min(screen_w-1, screen_x))
    screen_y = max(0, min(screen_h-1, screen_y))
    return screen_x, screen_y

while True:
    ret, frame = cap.read()
    if not ret: break
    
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_h, frame_w = frame.shape[:2]
    
    # Process frame
    hand_results = hands.process(rgb_frame)
    face_results = face_mesh.process(rgb_frame)
    
    # Eye closure detection
    if face_results.multi_face_landmarks:
        landmarks = face_results.multi_face_landmarks[0]
        
        if are_eyes_closed(landmarks, frame_w, frame_h):
            if eyes_closed_start is None:
                eyes_closed_start = time.time()
                print("Eyes closed detected - starting timer")
            elif (time.time() - eyes_closed_start > eyes_closed_threshold) and not click_performed:
                pyautogui.click()
                click_performed = True
                print("CLICK PERFORMED")
                cv2.putText(frame, "CLICK!", (frame_w//2-50, frame_h//2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        else:
            if eyes_closed_start is not None:
                print(f"Eyes opened - closed duration: {time.time() - eyes_closed_start:.2f}s")
            eyes_closed_start = None
            click_performed = False
    
    if control_mode == "hand" and hand_results.multi_hand_landmarks:
        hand_landmarks = hand_results.multi_hand_landmarks[0]
        
        # Get index finger tip
        index_tip = hand_landmarks.landmark[8]
        index_x, index_y = int(index_tip.x * frame_w), int(index_tip.y * frame_h)
        
        # Move cursor
        screen_x, screen_y = map_to_screen(index_tip.x * frame_w, index_tip.y * frame_h, frame_w, frame_h, "hand")
        pyautogui.moveTo(screen_x, screen_y)
        
        # Click detection
        thumb_tip = hand_landmarks.landmark[4]
        distance = ((index_x - int(thumb_tip.x * frame_w))**2 + 
                   (index_y - int(thumb_tip.y * frame_h))**2)**0.5
        if distance < click_threshold:
            pyautogui.click()
            cv2.circle(frame, (index_x, index_y), 15, (0, 0, 255), -1)
            
        # Draw hand landmarks
        mp.solutions.drawing_utils.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        
    elif control_mode == "eye" and face_results.multi_face_landmarks:
        landmarks = face_results.multi_face_landmarks[0]
        
        # Get iris positions
        left_iris = np.mean([(landmarks.landmark[i].x * frame_w, 
                             landmarks.landmark[i].y * frame_h) for i in LEFT_IRIS], axis=0)
        right_iris = np.mean([(landmarks.landmark[i].x * frame_w, 
                              landmarks.landmark[i].y * frame_h) for i in RIGHT_IRIS], axis=0)
        iris_center = ((left_iris[0] + right_iris[0])/2, (left_iris[1] + right_iris[1])/2)
        
        # Move cursor
        screen_x, screen_y = map_to_screen(iris_center[0], iris_center[1], frame_w, frame_h, "eye")
        pyautogui.moveTo(screen_x, screen_y)
        
        # Visual feedback
        cv2.circle(frame, (int(left_iris[0]), int(left_iris[1])), 5, (0, 255, 255), -1)
        cv2.circle(frame, (int(right_iris[0]), int(right_iris[1])), 5, (0, 255, 255), -1)
    
    # Display information
    cv2.putText(frame, f"{control_mode.upper()} MODE", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, "Press 'e' to switch", (20, 80), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
    cv2.putText(frame, "Close eyes briefly to click", (20, 120), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
    
    cv2.imshow('Gesture Control', frame)
    
    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    elif key == ord('e'):
        control_mode = "eye" if control_mode == "hand" else "hand"
        print(f"Switched to {control_mode} mode")
        pyautogui.moveTo(*pyautogui.position())

cap.release()
cv2.destroyAllWindows()