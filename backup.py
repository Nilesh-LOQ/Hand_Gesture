import cv2
import mediapipe as mp
import math
import time
from pynput.keyboard import Controller


keyboard = Controller()

# -------------------------------
# MediaPipe Hands
# -------------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# -------------------------------
# Camera
# -------------------------------
camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Unable to open camera.")
    exit()

# -------------------------------
# Variables
# -------------------------------
running = True

current_steer = None
current_pedal = None

steer_state = "STRAIGHT"
pedal_state = "COAST"

smoothed_angle = 0
smoothed_open = 1

SMOOTHING = 0.20

previous_time = time.time()

missing_frames = 0
GRACE_LIMIT = 8

FINGER_TIPS = [4, 8, 12, 16, 20]

ENTER = 14
EXIT = 6

OPEN_ENTER = 1.30
OPEN_EXIT = 1.10
CLOSED_ENTER = 0.80
CLOSED_EXIT = 1.00

# -------------------------------
# Keyboard Functions
# -------------------------------

def key_down(key):
    global current_steer, current_pedal

    if key in ["a", "d"]:
        if current_steer == key:
            return
        if current_steer is not None:
            keyboard.release(current_steer)
        keyboard.press(key)
        current_steer = key

    elif key in ["w", "s"]:
        if current_pedal == key:
            return
        if current_pedal is not None:
            keyboard.release(current_pedal)
        keyboard.press(key)
        current_pedal = key


def release_steer():
    global current_steer
    if current_steer is not None:
        keyboard.release(current_steer)
    current_steer = None


def release_pedal():
    global current_pedal
    if current_pedal is not None:
        keyboard.release(current_pedal)
    current_pedal = None


def release_all():
    release_steer()
    release_pedal()


# -------------------------------
# Hand Openness
# -------------------------------

def hand_openness(hand_landmarks, width, height):
    wrist = hand_landmarks.landmark[0]
    wx = wrist.x * width
    wy = wrist.y * height

    middle = hand_landmarks.landmark[9]
    mx = middle.x * width
    my = middle.y * height

    palm_size = math.hypot(mx - wx, my - wy)
    if palm_size < 1:
        return 1

    total = 0
    for tip in FINGER_TIPS:
        finger = hand_landmarks.landmark[tip]
        fx = finger.x * width
        fy = finger.y * height
        total += math.hypot(fx - wx, fy - wy) / palm_size

    return total / len(FINGER_TIPS)


# -------------------------------
# Main Loop
# -------------------------------

while True:

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        release_all()
        break

    if key == ord("t"):
        running = not running
        if not running:
            release_all()

    ret, frame = camera.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape

    if not running:
        cv2.putText(
            frame, "PAUSED", (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2
        )
        cv2.imshow("Virtual Steering Wheel", frame)
        continue

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    two_hands_this_frame = False

    if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 2:
        missing_frames = 0
        two_hands_this_frame = True

        centers = []
        openness_scores = []

        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

            wrist = hand_landmarks.landmark[0]
            x = int(wrist.x * width)
            y = int(wrist.y * height)
            centers.append((x, y))

            openness_scores.append(
                hand_openness(hand_landmarks, width, height)
            )

        # Sort hands left to right (do this ONCE, after both are collected)
        centers.sort(key=lambda point: point[0])

        (x1, y1), (x2, y2) = centers

        cv2.circle(frame, (x1, y1), 10, (255, 0, 0), -1)
        cv2.circle(frame, (x2, y2), 10, (0, 0, 255), -1)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)

        # ----------------------------
        # Steering Angle
        # ----------------------------
        dx = x2 - x1
        dy = y2 - y1
        raw_angle = math.degrees(math.atan2(dy, dx))

        smoothed_angle = (
            SMOOTHING * raw_angle + (1 - SMOOTHING) * smoothed_angle
        )

        if steer_state == "STRAIGHT":
            if smoothed_angle > ENTER:
                steer_state = "RIGHT"
            elif smoothed_angle < -ENTER:
                steer_state = "LEFT"
        elif steer_state == "RIGHT":
            if smoothed_angle < EXIT:
                steer_state = "STRAIGHT"
        elif steer_state == "LEFT":
            if smoothed_angle > -EXIT:
                steer_state = "STRAIGHTQ"

        if steer_state == "LEFT":
            key_down("a")
        elif steer_state == "RIGHT":
            key_down("d")
        else:
            release_steer()

        
        raw_open = sum(openness_scores) / len(openness_scores)
        smoothed_open = (
            SMOOTHING * raw_open + (1 - SMOOTHING) * smoothed_open
        )

        if pedal_state == "COAST":
            if smoothed_open > OPEN_ENTER:
                pedal_state = "BRAKE"
            elif smoothed_open < CLOSED_ENTER:
                pedal_state = "GAS"
        elif pedal_state == "BRAKE":
            if smoothed_open < OPEN_EXIT:
                pedal_state = "COAST"
        elif pedal_state == "GAS":
            if smoothed_open > CLOSED_EXIT:
                pedal_state = "COAST"

        if pedal_state == "GAS":
            key_down("w")
        elif pedal_state == "BRAKE":
            key_down("s")
        else:
            release_pedal()

        cv2.putText(frame, f"Angle : {smoothed_angle:.1f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, f"Steering : {steer_state}", (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Pedal : {pedal_state}", (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(frame, f"Open : {smoothed_open:.2f}", (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    else:
        missing_frames += 1
        cv2.putText(frame, "Show Both Hands", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    if missing_frames > GRACE_LIMIT:
        release_all()
        steer_state = "STRAIGHT"
        pedal_state = "COAST"

   
    current_time = time.time()
    fps = 1 / (current_time - previous_time)
    previous_time = current_time

    cv2.putText(frame, f"FPS : {int(fps)}", (width - 150, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

   
    cv2.putText(frame, "RUNNING (Press T to Pause | Q to Quit)",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.imshow("Virtual Steering Wheel", frame)


release_all()
camera.release()
hands.close()
cv2.destroyAllWindows()
