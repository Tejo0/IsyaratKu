import cv2
import numpy as np
import os
import mediapipe as mp
from tensorflow.keras.models import load_model

# --- MediaPipe and Model Setup (Helper Functions) ---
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
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                              mp_drawing.DrawingSpec(color=(80, 22, 10), thickness=1, circle_radius=1),
                              mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=1, circle_radius=1))
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                              mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=2),
                              mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2))
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                              mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                              mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2))


def extract_keypoints(results):
    """
    FIXED: This is the updated function that matches your new model.
    It now correctly returns 126 keypoints.
    """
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


# --- Load Model and Actions ---
# This list MUST match the folder names in your MP_Data directory
DATA_PATH = os.path.join('MP_Data')
try:
    actions = np.array(sorted([d for d in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, d))]))
    print(f"Loaded actions: {actions}")
except FileNotFoundError:
    print(f"Error: Could not find '{DATA_PATH}' directory. Please run data collection first.")
    exit()

model = load_model('action.h5')

# --- Real-Time Detection Variables ---
sequence = []
current_action = ''
threshold = 0.8
prediction_history = []

cap = cv2.VideoCapture(0)
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        image, results = mediapipe_detection(frame, holistic)
        draw_styled_landmarks(image, results)

        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-30:]

        if len(sequence) == 30:
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
            prediction_index = np.argmax(res)

            if res[prediction_index] > threshold:
                prediction_history.append(prediction_index)
                prediction_history = prediction_history[-10:]

                if len(prediction_history) > 5 and all(p == prediction_index for p in prediction_history[-5:]):
                    current_action = actions[prediction_index]

            # Draw the probability chart on the image
            for num, prob in enumerate(res):
                cv2.rectangle(image, (0, 60 + num * 40), (int(prob * 100), 90 + num * 40), (245, 117, 16), -1)
                cv2.putText(image, actions[num], (0, 85 + num * 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2,
                            cv2.LINE_AA)

        # Display the current confirmed action
        cv2.rectangle(image, (0, 0), (640, 40), (245, 117, 16), -1)
        cv2.putText(image, f'ACTION: {current_action.upper()}', (3, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow('OpenCV Feed', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

