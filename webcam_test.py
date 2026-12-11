import cv2
import mediapipe as mp
import time
import numpy as np

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# Parameters
TARGET_TIME = 20  # seconds recommended
MISSION_FAILED_TIMEOUT = 3  # seconds of no hands before fail

score = 0
start_time = None
last_seen = time.time()

# State flags
scrub_active = False
palm_contact_active = False

# Create a named window and set to fullscreen
cv2.namedWindow("Handwash Game", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Handwash Game", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

with mp_hands.Hands(
    model_complexity=1,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            last_seen = time.time()

            if start_time is None:
                start_time = time.time()

            hand_landmarks_list = []
            h, w, _ = frame.shape
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                coords = np.array([[lm.x * w, lm.y * h, lm.z] for lm in hand_landmarks.landmark])
                hand_landmarks_list.append(coords)

            if len(hand_landmarks_list) == 2:
                left, right = hand_landmarks_list

                # Distance between index fingertips
                dist = np.linalg.norm(left[8][:2] - right[8][:2])
                if dist < 40 and not scrub_active:  
                    score += 3
                    scrub_active = True
                    cv2.putText(frame, "Scrubbing between fingers!", (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                elif dist >= 40:
                    scrub_active = False

                # Palm contact check
                palm_center = left[0][:2]
                fingertip = right[8][:2]
                palm_dist = np.linalg.norm(palm_center - fingertip)
                if palm_dist < 40 and not palm_contact_active:
                    score += 2
                    palm_contact_active = True
                    cv2.putText(frame, "Palm contact!", (50, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                elif palm_dist >= 40:
                    palm_contact_active = False

        else:
            if start_time:
                if time.time() - last_seen > MISSION_FAILED_TIMEOUT:
                    cv2.putText(frame, "MISSION FAILED ❌", (100, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
                    cv2.imshow("Handwash Game", frame)
                    cv2.waitKey(3000)
                    break

        if start_time:
            elapsed = time.time() - start_time
            if elapsed >= TARGET_TIME:
                cv2.putText(frame, "MISSION COMPLETE ✅", (100, 200),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
                cv2.imshow("Handwash Game", frame)
                cv2.waitKey(3000)
                break

            cv2.putText(frame, f"Time: {int(elapsed)}s / {TARGET_TIME}s", (50, 400),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.putText(frame, f"Score: {score}", (50, 450),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.imshow("Handwash Game", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
