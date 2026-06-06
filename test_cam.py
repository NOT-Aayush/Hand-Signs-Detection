import cv2
import numpy as np
import mediapipe as mp

from collections import deque

import os

os.environ["QT_QPA_PLATFORM"] = "xcb"

from tensorflow.keras.models import load_model

# =========================
# LOAD MODEL
# =========================

model = load_model(
    "/home/aayu/AP/code/machine_learning/Drdo_1st_project/moi/asl_model.h5"
)

# =========================
# LABELS
# =========================

labels = [
    'A','B','C','D','E','F','G','H','I',
    'J','K','L','M','N','O','P','Q','R',
    'S','T','U','V','W','X','Y','Z',
    'del','nothing','space'
]

# =========================
# MEDIAPIPE SETUP
# =========================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# =========================
# EXTRACT KEYPOINTS
# =========================

def extract_keypoints(results):

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        keypoints = []

        for lm in hand.landmark:

            keypoints.extend([
                lm.x,
                lm.y,
                lm.z
            ])

        return np.array(keypoints)

    return np.zeros(63)

# =========================
# CAMERA
# =========================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Cannot open camera")

    exit()

# =========================
# WINDOW SETTINGS
# =========================

cv2.namedWindow(
    'ASL Sign Language Reader',
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    'ASL Sign Language Reader',
    1280,
    720
)

# =========================
# VARIABLES
# =========================

predicted_letters = []

predicted_letter = ""

stable_prediction = ""

confidence = 0

recent_predictions = deque(maxlen=10)

# =========================
# MAIN LOOP
# =========================

with mp_hands.Hands(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    max_num_hands=1
) as hands:

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:

            print("Failed to grab frame")

            break

        # =========================
        # DETECTION
        # =========================

        image = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image.flags.writeable = False

        results = hands.process(image)

        image.flags.writeable = True

        image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2BGR
        )

        # =========================
        # DRAW LANDMARKS
        # =========================

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

        # =========================
        # PREDICTION
        # =========================

        if results.multi_hand_landmarks:

            keypoints = extract_keypoints(results)

            keypoints = np.array([keypoints])

            prediction = model.predict(
                keypoints,
                verbose=0
            )

            predicted_index = np.argmax(prediction)

            confidence = prediction[0][predicted_index]

            predicted_letter = labels[predicted_index]

            # =========================
            # PREDICTION SMOOTHING
            # =========================

            recent_predictions.append(
                predicted_letter
            )

            stable_prediction = max(
                set(recent_predictions),
                key=recent_predictions.count
            )

            # =========================
            # CONFIDENCE THRESHOLD
            # =========================

            if confidence > 0.8:

                if (
                    len(predicted_letters) == 0
                    or predicted_letters[-1] != stable_prediction
                ):

                    predicted_letters.append(
                        stable_prediction
                    )

        # =========================
        # DISPLAY
        # =========================

        word = ''.join(predicted_letters)

        cv2.putText(
            image,
            f'Letter: {stable_prediction} ({confidence*100:.1f}%)',
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

        cv2.putText(
            image,
            f'Word: {word}',
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 0),
            3
        )

        cv2.putText(
            image,
            'Press Q to quit | C to clear',
            (20, 170),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (200, 200, 200),
            2
        )

        cv2.imshow(
            'ASL Sign Language Reader',
            image
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):

            break

        elif key == ord('c'):

            predicted_letters = []

# =========================
# CLEANUP
# =========================

cap.release()

cv2.destroyAllWindows()

print("Detected letters:", predicted_letters)

print("Word:", ''.join(predicted_letters))