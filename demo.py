import mediapipe as mp
import math
import cv2
import time
import gamepad as vg
def detect_hands(result,width,height):
    left_wrist=None
    right_wrist=None    
    if result.multi_handedness:
        for handedness,hand_landmarks in zip(
            result.multi_handedness,
            result.multi_hand_landmarks
        ):
            label=handedness.classification[0].label
            wrist=hand_landmarks.landmark[0]
            pixel_x = int(wrist.x * width)
            pixel_y = int(wrist.y * height)
            if label == "Left":
                left_wrist=(pixel_x,pixel_y)
            elif label == "Right":
                right_wrist=(pixel_x,pixel_y)
                #testing code for index open
            if is_index_open(hand_landmarks):
                print("open")
            else:
                print("close")
    
    return left_wrist,right_wrist
def is_index_open(hand_landmarks):
    tip=hand_landmarks.landmark[8]
    pip=hand_landmarks.landmark[6]
    return tip.y < pip.y

def calculate_angle(left_wrist,right_wrist):
    dx=right_wrist[0] - left_wrist[0]
    dy=right_wrist[1] - left_wrist[1]
    return math.degrees(math.atan2(dy,dx))

def apply_smoothing(current,target,alpha):
    return current + alpha*(target - current)

def draw_hands(frame,result):
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame,hand_landmarks,mp_hands.HAND_CONNECTIONS)

def draw_ui(frame,left_wrist,right_wrist,smooth_angle,fps,normalized):
    if left_wrist:
        cv2.circle(frame,left_wrist,10,(0,255,0),-1)
    if right_wrist:
        cv2.circle(frame,right_wrist,10,(0,255,0),-1)
    if left_wrist and right_wrist:
        cv2.line(frame,left_wrist,right_wrist,(255,0,0),4)
    angle_text=f"Angle:{int(smooth_angle)}"
    fps_text=f"FPS:{int(fps)}"
    normalized_text=f"Steering:{normalized:.2f}"
    cv2.putText(frame,angle_text,(20,100),cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),1)
    cv2.putText(frame,fps_text,(20,70),cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),1)
    cv2.putText(frame,normalized_text,(20,130),cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),1)

def normalize_steering(angle):
    max_angle=45
    value=angle/max_angle
    value=max(-1.0,min(value,1.0))
    return value

def process_steering(left_wrist,right_wrist,smooth_angle,alpha):
    angle=calculate_angle(left_wrist,right_wrist)
    smooth_angle=apply_smoothing(smooth_angle,angle,alpha)
    normalized=normalize_steering(smooth_angle)
    return smooth_angle,normalized
mp_hands=mp.solutions.hands
mp_draw=mp.solutions.drawing_utils
hands=mp_hands.Hands(
    max_num_hands=2
)
gamepad=vg.VX360Gamepad()
camera = cv2.VideoCapture(0,cv2.CAP_DSHOW)
current_time=time.time()
previous_time=0

smooth_angle=0
alpha=0.2
while True:
    ret, frame = camera.read()
    if not ret:
        break  
  
    frame=cv2.flip(frame,1)
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    result=hands.process(rgb)
    height=frame.shape[0]
    width=frame.shape[1]
   
    left_wrist,right_wrist=detect_hands(result,width,height)
           
   
    draw_hands(frame,result)
   
    normalized=0
    if left_wrist and right_wrist:
        smooth_angle,normalized=process_steering(left_wrist,right_wrist,smooth_angle,alpha)
   
   
    current_time=time.time()
    fps=1/(current_time-previous_time)
    previous_time=current_time
    draw_ui(frame,left_wrist,right_wrist,smooth_angle,fps,normalized)

   
    cv2.imshow("ss",frame)
    if cv2.waitKey(1) == ord('q'):
        break
camera.release()
cv2.destroyAllWindows()


