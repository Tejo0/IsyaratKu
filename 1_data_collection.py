import cv2
import numpy as np
import os
import mediapipe as mp
import math

# MediaPipe holistic model
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results


def draw_styled_landmarks(image, results):
    # Draw pose connections
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                              mp_drawing.DrawingSpec(color=(80, 22, 10), thickness=1, circle_radius=1),
                              mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=1, circle_radius=1))
    # Draw left hand connections
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                              mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=2),
                              mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2))
    # Draw right hand connections
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                              mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                              mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2))


def extract_keypoints(results):
    lh = np.zeros(21 * 3)
    rh = np.zeros(21 * 3)
    if results.pose_landmarks:
        pose_landmarks = results.pose_landmarks.landmark
        left_shoulder = pose_landmarks[mp_holistic.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = pose_landmarks[mp_holistic.PoseLandmark.RIGHT_SHOULDER.value]
        center_point_x = (left_shoulder.x + right_shoulder.x) / 2
        center_point_y = (left_shoulder.y + right_shoulder.y) / 2
        shoulder_dist = np.linalg.norm([left_shoulder.x - right_shoulder.x, left_shoulder.y - right_shoulder.y])
        if shoulder_dist < 1e-6:
            shoulder_dist = 1
        if results.left_hand_landmarks:
            lh_landmarks = results.left_hand_landmarks.landmark
            lh = np.array([[
                (lm.x - center_point_x) / shoulder_dist,
                (lm.y - center_point_y) / shoulder_dist,
                lm.z / shoulder_dist
            ] for lm in lh_landmarks]).flatten()
        if results.right_hand_landmarks:
            rh_landmarks = results.right_hand_landmarks.landmark
            rh = np.array([[
                (lm.x - center_point_x) / shoulder_dist,
                (lm.y - center_point_y) / shoulder_dist,
                lm.z / shoulder_dist
            ] for lm in rh_landmarks]).flatten()
    return np.concatenate([lh, rh])


# --- Configuration ---
DATA_PATH = os.path.join('MP_Data')
no_sequences = 30
sequence_length = 30

# --- Get Action Name from User ---
action = input("Enter action name to collect data for: ").lower()
print(f"Preparing to collect data for '{action}'...")

# --- Set capture speed based on the sign ---
if action in ['j', 'r']:
    capture_delay = 50
else:
    capture_delay = 33
# -----------------------------------------------

try:
    os.makedirs(os.path.join(DATA_PATH, action))
except FileExistsError:
    print(f"Folder for '{action}' already exists. Data will be added.")
except Exception as e:
    print(f"Could not create folder: {e}")
    exit()

# --- Main Data Collection Loop ---
cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    # Wait for user to be ready
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        cv2.putText(frame, f"Ready to collect for '{action}'. Press 'SPACE' to start.", (15, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow('OpenCV Feed', frame)
        if cv2.waitKey(10) & 0xFF == ord(' '):
            break

    # Add a 2-second "Get Ready" delay after space is pressed
    ret, frame = cap.read()
    if ret:
        frame = cv2.flip(frame, 1)
        cv2.putText(frame, 'GET READY...', (150, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4, cv2.LINE_AA)
        cv2.imshow('OpenCV Feed', frame)
        cv2.waitKey(2000)

    # Loop through sequences (videos)
    for sequence in range(no_sequences):
        for frame_num in range(sequence_length):
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            image, results = mediapipe_detection(frame, holistic)
            draw_styled_landmarks(image, results)

            cv2.putText(image,
                        f'RECORDING | Sequence {sequence + 1}/{no_sequences} | Frame {frame_num + 1}/{sequence_length}',
                        (15, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imshow('OpenCV Feed', image)

            keypoints = extract_keypoints(results)
            npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))

            try:
                os.makedirs(os.path.join(DATA_PATH, action, str(sequence)))
            except FileExistsError:
                pass
            np.save(npy_path, keypoints)

            if cv2.waitKey(capture_delay) & 0xFF == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                exit()

        print(f"Sequence {sequence + 1} saved.")

    print(f"\nData collection for '{action}' complete.")
    cap.release()
    cv2.destroyAllWindows()

