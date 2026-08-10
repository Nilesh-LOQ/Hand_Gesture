import mediapipe as mp
import vgamepad as vg
import math
import cv2
import time

def detect_hands(result,width,height):
    left_wrist=None
    right_wrist=None
    left_closed=False
    right_closed=False    
    if result.multi_handedness:
        for handedness,hand_landmarks in zip(
            result.multi_handedness,
            result.multi_hand_landmarks
        ):
            label=handedness.classification[0].label
            closed=is_hands_closed(hand_landmarks)
            wrist=hand_landmarks.landmark[0]    
            pixel_x = int(wrist.x * width)
            pixel_y = int(wrist.y * height)
            if label == "Left":
                left_wrist=(pixel_x,pixel_y)
                left_closed=closed
            elif label == "Right":
                right_wrist=(pixel_x,pixel_y)
                right_closed=closed
           
    return left_wrist,right_wrist,left_closed,right_closed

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
    cv2.putText(frame,angle_text,(10,70),cv2.FONT_HERSHEY_COMPLEX,1,(255,255,255),-1)
    cv2.putText(frame,fps_text,(10,40),cv2.FONT_HERSHEY_COMPLEX,1,(255,255,255),-1)
    cv2.putText(frame,normalized_text,(10,100),cv2.FONT_HERSHEY_COMPLEX,1,(255,255,255),-1)

def normalize_steering(angle):
    max_angle=45
    value=angle/max_angle
    value=max(-1.0,min(value,1.0))
    curve = 1.5
    value = math.copysign(abs(value) ** curve, value)
    return value

def steering_to_xbox(normalized):
    return int(normalized * 32767)

def process_steering(left_wrist,right_wrist,smooth_angle,alpha):
    angle=calculate_angle(left_wrist,right_wrist)
    smooth_angle=apply_smoothing(smooth_angle,angle,alpha)
    normalized=normalize_steering(smooth_angle)
    return smooth_angle,normalized



def is_finger_open(hand_landmarks,tip_id,pip_id):
    tip=hand_landmarks.landmark[tip_id]
    pip=hand_landmarks.landmark[pip_id]
    return tip.y < pip.y

def is_hands_closed(hand_landmarks): 
    index=is_finger_open(hand_landmarks,8,6)
    middle=is_finger_open(hand_landmarks,12,10)
    ring=is_finger_open(hand_landmarks,16,14)
    pinky=is_finger_open(hand_landmarks,20,18)
    return not(index or middle or ring or pinky)

def update_triggers(gamepad,left_closed,right_closed,left_wrist,right_wrist):
    if left_wrist is  None and right_wrist is  None:
        return
    if left_closed and right_closed:
        gamepad.right_trigger(value=190)
        gamepad.left_trigger(value=0)
    elif(left_closed):
        gamepad.right_trigger(value=255)
        gamepad.left_trigger(value=0)
    elif(right_closed):
        gamepad.right_trigger(value=255)
        gamepad.left_trigger(value=0)
    else:
        gamepad.right_trigger(value=0)
        gamepad.left_trigger(value=255)
   
        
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
   
    left_wrist,right_wrist,left_closed,right_closed=detect_hands(result,width,height)
    # print(left_closed,right_closed)       
   
    draw_hands(frame,result)
   
    normalized=0
    if left_wrist and right_wrist:
        smooth_angle,normalized=process_steering(left_wrist,right_wrist,smooth_angle,alpha)
        steering=steering_to_xbox(normalized)
        
        gamepad.left_joystick(x_value=steering,y_value=0)
    update_triggers(gamepad,left_closed,right_closed,left_wrist,right_wrist)

    gamepad.update()
   
   
    current_time=time.time()
    fps=1/(current_time-previous_time)
    previous_time=current_time
    draw_ui(frame,left_wrist,right_wrist,smooth_angle,fps,normalized)

   
    cv2.imshow("CAMEEERAA!!",frame)
    if cv2.waitKey(1) == ord('q'):
        break
camera.release()
cv2.destroyAllWindows()
