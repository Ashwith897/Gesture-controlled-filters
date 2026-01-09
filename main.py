import cv2
import numpy as np
import time
import mediapipe as mp

# --------------------------
# Initialize MediaPipe Hands
# --------------------------

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
mp_drawing = mp.solutions.drawing_utils

# --------------------------
# Filters
# --------------------------

FILTERS = [None, "GRAYSCALE", "SEPIA", "NEGATIVE", "BLUR"]
current_filter = 0

# --------------------------
# Webcam
# --------------------------

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# --------------------------
# Timing & Debounce
# --------------------------

last_capture_time = 0
last_filter_time = 0
DEBOUNCE_TIME = 1  # seconds

# --------------------------
# Helper Functions
# --------------------------


def apply_filter(frame, ftype):
    if ftype == "GRAYSCALE":
        return frame

    if ftype == "SEPIA":
        kernel = np.array(
            [[0.272, 0.534, 0.131], [0.349, 0.686, 0.168], [0.393, 0.769, 0.189]]
        )
        return np.clip(cv2.transform(frame, kernel), 0, 255).astype(np.uint8)

    if ftype == "NEGATIVE":
        return cv2.bitwise_not(frame)

    if ftype == "BLUR":
        return cv2.GaussianBlur(frame, (15, 15), 0)

    return frame


def distance(p1, p2):
    return np.hypot(p1[0] - p2[0], p1[1] - p2[1])


# --------------------------
# Main Loop
# --------------------------

while True:
    success, frame = cap.read()
    if not success:
        print("Error: Could not read frame.")
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    current_time = time.time()

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        lm = hand.landmark

        def to_px(id):
            return int(lm[id].x * w), int(lm[id].y * h)

        thumb = to_px(mp_hands.HandLandmark.THUMB_TIP)
        index = to_px(mp_hands.HandLandmark.INDEX_FINGER_TIP)
        middle = to_px(mp_hands.HandLandmark.MIDDLE_FINGER_TIP)
        ring = to_px(mp_hands.HandLandmark.RING_FINGER_TIP)
        pinky = to_px(mp_hands.HandLandmark.PINKY_TIP)

        threshold = int(min(w, h) * 0.05)

        # --------------------------
        # Capture Photo. (Thumb & Index)
        # --------------------------
        if distance(thumb, index) < threshold:
            if current_time - last_capture_time > DEBOUNCE_TIME:
                filename = f"picture_{int(time.time())}.jpg"
                cv2.imwrite(filename, frame)
                print(f"Captured {filename}")
                last_capture_time = current_time

        # --------------------------
        # Change Filter. (Thumb + Other Fingers)
        # --------------------------
        elif (
            distance(thumb, middle) < threshold
            or distance(thumb, ring) < threshold
            or distance(thumb, pinky) < threshold
        ):
            if current_time - last_filter_time > DEBOUNCE_TIME:
                current_filter = (current_filter + 1) % len(FILTERS)
                print(f"Filter changed to: {FILTERS[current_filter] or 'NONE'}")
                last_filter_time = current_time

        # --------------------------
        # Apply Filter.
        # --------------------------
        display = apply_filter(frame, FILTERS[current_filter])

        cv2.putText(
            display,
            f"Filter: {FILTERS[current_filter] or 'NONE'}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )
        
        cv2.imshow("Gesture-Controlled Photo App", display)
        
        
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # --------------------------
    # Cleanup
    # --------------------------
    hands.close()
    cap.release()
    cv2.destroyAllWindows()
    