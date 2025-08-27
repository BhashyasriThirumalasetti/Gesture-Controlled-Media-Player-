import cv2
import mediapipe as mp
import numpy as np
import pickle
import pyautogui
import pygetwindow as gw
import time

# Load trained model
with open("gesture_model.pkl", "rb") as f:
    model = pickle.load(f)

# Mediapipe hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Define gesture actions
gesture_actions = {
    "fist": "play_pause",
    "palm": "next",
    "thumb": "previous",
    "volume up": "volume_up",
    "volume down": "volume_down"
}

# Function to focus Chrome window with Spotify
def focus_chrome():
    try:
        # Look for Chrome window with "Spotify" in title
        win = gw.getWindowsWithTitle("Spotify")[0]
        win.activate()
        time.sleep(0.3)  # wait a bit for focus
    except:
        print("[WARN] Could not find Spotify Chrome window. Make sure it's open and visible.")

# Perform action using pyautogui
def perform_action(action):
    focus_chrome()
    if action == "play_pause":
        pyautogui.press("space")
    elif action == "next":
        pyautogui.hotkey("ctrl", "right")
    elif action == "previous":
        pyautogui.hotkey("ctrl", "left")
    elif action == "volume_up":
        pyautogui.press("up")
    elif action == "volume_down":
        pyautogui.press("down")

# Capture webcam
cap = cv2.VideoCapture(0)
print("[INFO] Starting gesture controller.")
print("[INFO] Make sure Spotify Web is open in Chrome and active.")
print("[INFO] Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])  # x,y,z → 63 features

            prediction = model.predict([np.asarray(landmarks)])
            gesture = prediction[0]

            if gesture in gesture_actions:
                action = gesture_actions[gesture]
                perform_action(action)
                print(f"[ACTION] {gesture} → {action}")

            # Draw hand landmarks
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Gesture Controller", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
