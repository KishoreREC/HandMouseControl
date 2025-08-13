import cv2
import mediapipe as mp
import pyautogui
import math
import time

# Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Screen size
screen_width, screen_height = pyautogui.size()

# Webcam
cap = cv2.VideoCapture(0)

# Click control variables
click_cooldown = 0.3  # seconds between clicks
last_click_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Get landmark positions
            h, w, c = frame.shape
            landmarks = []
            for id, lm in enumerate(hand_landmarks.landmark):
                landmarks.append((int(lm.x * w), int(lm.y * h)))

            # Draw landmarks
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            index_finger = landmarks[8]  # Index tip
            middle_finger = landmarks[12]  # Middle tip

            # Move mouse with index finger
            screen_x = screen_width / w * index_finger[0]
            screen_y = screen_height / h * index_finger[1]
            pyautogui.moveTo(screen_x, screen_y)

            # Distance between index and middle finger tips
            dist = math.hypot(index_finger[0] - middle_finger[0], index_finger[1] - middle_finger[1])

            # Click if fingers touch (distance < threshold)
            if dist < 40:  # Adjust threshold for your hand size
                current_time = time.time()
                if current_time - last_click_time > click_cooldown:
                    pyautogui.click()
                    last_click_time = current_time
                    cv2.putText(frame, "Click!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Hand Mouse Control", frame)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
