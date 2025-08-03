import cv2
import mediapipe as mp
import pyautogui
import time
import speech_recognition as sr
import threading
import queue
import sys

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands()

# Screen dimensions
screen_width, screen_height = pyautogui.size()

# Initialize webcam
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("Error: Camera not accessible")
    sys.exit()

# Click control
last_click_time = 0
click_interval = 0.5

# Voice command setup
recognizer = sr.Recognizer()
recognizer.energy_threshold = 400  # More sensitive to quiet speech
recognizer.pause_threshold = 1.0   # Longer pause before considering speech ended
command_queue = queue.Queue()
listening = True
voice_active = False

def listen_thread():
    """Continuous voice recognition thread"""
    global listening, voice_active
    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source, duration=1)
        print("Voice control ready. Say commands like 'click', 'scroll up', etc.")
        
        while True:
            if not listening:
                time.sleep(0.1)
                continue
                
            try:
                voice_active = True
                audio = recognizer.listen(source, timeout=3, phrase_time_limit=2)
                voice_active = False
                
                try:
                    command = recognizer.recognize_google(audio).lower()
                    print(f"Recognized: {command}")
                    command_queue.put(command)
                except sr.UnknownValueError:
                    print("Could not understand audio")
                except sr.RequestError as e:
                    print(f"API error: {e}")
                    
            except sr.WaitTimeoutError:
                voice_active = False
            except Exception as e:
                print(f"Listening error: {e}")
                voice_active = False
                time.sleep(1)

# Start voice thread
voice_thread = threading.Thread(target=listen_thread, daemon=True)
voice_thread.start()

# Main loop
while True:
    ret, image = camera.read()
    if not ret:
        print("Camera error")
        break

    # Flip and convert image
    image = cv2.flip(image, 1)
    image_height, image_width, _ = image.shape
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Process hands
    output = hands.process(rgb_image)

    # Status messages
    status = {
        "system": "Ready",
        "click": "No Click",
        "voice": "Voice: " + ("Active" if voice_active else ("Listening" if listening else "Off")),
        "hand": "No Hand"
    }

    # Process all available voice commands
    while True:
        try:
            command = command_queue.get_nowait()
            status["voice"] = f"Last: {command[:15]}..."  # Show truncated command
            
            # Process command
            if "click" in command:
                pyautogui.click()
                status["click"] = "Voice Click"
                last_click_time = time.time()
            elif "scroll up" in command:
                pyautogui.scroll(300)
            elif "scroll down" in command:
                pyautogui.scroll(-300)
            elif "right click" in command:
                pyautogui.rightClick()
            elif "double click" in command:
                pyautogui.doubleClick()
            elif any(x in command for x in ["exit", "quit", "stop"]):
                print("Exiting...")
                camera.release()
                cv2.destroyAllWindows()
                sys.exit()
            elif "mute" in command or "off" in command:
                listening = False
            elif "listen" in command or "on" in command:
                listening = True
                
        except queue.Empty:
            break

    # Hand tracking (same as before)
    if output.multi_hand_landmarks:
        status["hand"] = "Hand Detected"
        for hand_landmarks in output.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            landmarks = [(int(lm.x * image_width), int(lm.y * image_height)) 
                       for lm in hand_landmarks.landmark]
            
            for tip in [4, 8, 12]:  # thumb, index, middle
                cv2.circle(image, landmarks[tip], 10, (0,255,255), -1)
            
            if len(landmarks) > 8:
                mouse_x = int(screen_width * landmarks[8][0] / image_width)
                mouse_y = int(screen_height * landmarks[8][1] / image_height)
                pyautogui.moveTo(mouse_x, mouse_y)
                
                if len(landmarks) > 4:
                    distance = ((landmarks[4][0]-landmarks[8][0])**2 + 
                              (landmarks[4][1]-landmarks[8][1])**2)**0.5
                    status["system"] = f"Distance: {distance:.1f}"
                    if distance < 30 and time.time() - last_click_time > click_interval:
                        pyautogui.click()
                        status["click"] = "Hand Click"
                        last_click_time = time.time()
                
                if len(landmarks) > 12:
                    scroll = landmarks[12][1] - landmarks[8][1]
                    if abs(scroll) > 30:
                        pyautogui.scroll(int(scroll/3))
                        status["system"] = f"Scrolling: {scroll:.1f}"

    # Display status
    y_pos = 30
    for key, value in status.items():
        cv2.putText(image, f"{key.title()}: {value}", (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        y_pos += 40
    
    cv2.putText(image, "Say 'mute'/'listen' to toggle voice", 
               (10, image_height-40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(image, "Press ESC to quit", 
               (10, image_height-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("Gesture + Voice Control", image)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

camera.release()
cv2.destroyAllWindows()