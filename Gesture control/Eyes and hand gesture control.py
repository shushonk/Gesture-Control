import cv2
import mediapipe as mp
import pyautogui
import numpy as np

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
smoothing_factor = 0.3  # Reduced smoothing for faster response

# Iris landmarks
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

def map_to_screen(x, y, frame_w, frame_h, mode):
    """Map detected coordinates to screen with immediate response"""
    if mode == "hand":
        # Direct mapping for hand (less smoothing)
        screen_x = int(x * screen_w / frame_w)
        screen_y = int(y * screen_h / frame_h)
    else:  # eye mode
        # More sensitive mapping for eyes
        screen_x = int(screen_w/2 + (x - frame_w/2) * 2)  # 2x sensitivity
        screen_y = int(screen_h/2 + (y - frame_h/2) * 2)
    
    # Keep cursor within screen bounds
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
    
    if control_mode == "hand" and hand_results.multi_hand_landmarks:
        hand_landmarks = hand_results.multi_hand_landmarks[0]
        
        # Get index finger tip (landmark 8)
        index_tip = hand_landmarks.landmark[8]
        index_x, index_y = int(index_tip.x * frame_w), int(index_tip.y * frame_h)
        
        # Map to screen with immediate response
        screen_x, screen_y = map_to_screen(index_tip.x * frame_w, index_tip.y * frame_h, frame_w, frame_h, "hand")
        pyautogui.moveTo(screen_x, screen_y)
        
        # Check for click (thumb tip is landmark 4)
        thumb_tip = hand_landmarks.landmark[4]
        distance = ((index_x - int(thumb_tip.x * frame_w))**2 + 
                   (index_y - int(thumb_tip.y * frame_h))**2)**0.5
        if distance < click_threshold:
            pyautogui.click()
            cv2.circle(frame, (index_x, index_y), 15, (0, 0, 255), -1)  # Visual feedback
            
        # Draw hand landmarks
        mp.solutions.drawing_utils.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        
    elif control_mode == "eye" and face_results.multi_face_landmarks:
        landmarks = face_results.multi_face_landmarks[0]
        
        # Get average iris position
        left_iris = np.mean([(landmarks.landmark[i].x * frame_w, 
                             landmarks.landmark[i].y * frame_h) for i in LEFT_IRIS], axis=0)
        right_iris = np.mean([(landmarks.landmark[i].x * frame_w, 
                              landmarks.landmark[i].y * frame_h) for i in RIGHT_IRIS], axis=0)
        iris_center = ((left_iris[0] + right_iris[0])/2, (left_iris[1] + right_iris[1])/2)
        
        # Map to screen with immediate response
        screen_x, screen_y = map_to_screen(iris_center[0], iris_center[1], frame_w, frame_h, "eye")
        pyautogui.moveTo(screen_x, screen_y)
        
        # Visual feedback
        cv2.circle(frame, (int(left_iris[0]), int(left_iris[1])), 5, (0, 255, 255), -1)
        cv2.circle(frame, (int(right_iris[0]), int(right_iris[1])), 5, (0, 255, 255), -1)
    
    # Display mode and help
    cv2.putText(frame, f"{control_mode.upper()} MODE", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, "Press 'e' to switch modes", (20, 80), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
    cv2.putText(frame, "Press 'q' to quit", (20, 120), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
    
    cv2.imshow('Gesture Control', frame)
    
    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    elif key == ord('e'):
        control_mode = "eye" if control_mode == "hand" else "hand"
        # Reset cursor to current position when switching
        pyautogui.moveTo(*pyautogui.position())

cap.release()
cv2.destroyAllWindows()