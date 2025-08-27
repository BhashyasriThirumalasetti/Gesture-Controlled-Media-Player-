import cv2
import mediapipe as mp
import numpy as np
import os
import csv

# ==============================
# Settings
# ==============================
GESTURE_DIR = "gestures"
GESTURE_CLASSES = ["fist", "palm", "thumb", "volume up", "volume down"]

# Mediapipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_drawing = mp.solutions.drawing_utils

# ==============================
# Ensure gesture folders exist
# ==============================
os.makedirs(GESTURE_DIR, exist_ok=True)
for gesture in GESTURE_CLASSES:
    os.makedirs(os.path.join(GESTURE_DIR, gesture), exist_ok=True)

# ==============================
# Collect Data
# ==============================
cap = cv2.VideoCapture(0)

print("[INFO] Starting data collection...")
print("[INFO] Available gestures:", GESTURE_CLASSES)
print("[INFO] Press 'q' to quit anytime.")

for gesture in GESTURE_CLASSES:
    print(f"\n[INFO] Get ready to record gesture: {gesture}")
    input("Press ENTER when ready...")

    samples = 0
    gesture_file = os.path.join(GESTURE_DIR, gesture, f"{gesture}.csv")
    csvfile = open(gesture_file, "w", newline="")
    writer = csv.writer(csvfile)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                # Extract 63 features (x,y,z for 21 landmarks)
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                # Save sample
                writer.writerow(landmarks)
                samples += 1

                # Draw landmarks
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        cv2.putText(frame, f"Collecting {gesture} ({samples})", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    csvfile.close()
    print(f"[INFO] Collected {samples} samples for gesture: {gesture}")

cap.release()
cv2.destroyAllWindows()
print("[INFO] Data collection completed.")
