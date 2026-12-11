import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pyautogui
import math
from magnifier_for_project import MagnifierWidget
from collections import deque
from scipy.signal import find_peaks
import time

#Magnifier GUI Set Up
myMagnifier = MagnifierWidget()

#Model Setup
def calculate3dDistance(point1, point2):
    distanceM = math.dist([point1.x, point1.y, point1.z], [point2.x, point2.y, point2.z])
    return distanceM

def calculate2dDistance(point1, point2):
    distanceM = math.dist([point1.x, point1.y], [point2.x, point2.y])
    return distanceM


BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path="gesture_recognizer.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.7,
)

detector = vision.GestureRecognizer.create_from_options(options)


#Variables for General Detection
cap = cv2.VideoCapture(0)
reportedFps = cap.get(cv2.CAP_PROP_FPS)
frameRate = int(round(reportedFps)) if reportedFps and reportedFps > 0 else 30
doubleTapWindow = deque(maxlen=frameRate)
smoothWin = 5
screenWidth, screenHeight = pyautogui.size()
frameTimestamp = 0
fistClosed = False;
anchorWrist = None

finger_pairs = (
    (8, 5),    # index tip, index MCP
    (12, 9),   # middle tip, middle MCP
    (16, 13),  # ring tip, ring MCP
    (20, 17),  # pinky tip, pinky MCP
)
fingertips = (8, 12, 16, 20)
margin = 0.002

release_frames = 0
RELEASE_THRESHOLD = 3

sensitivity = 3.3
anchorMagX = myMagnifier.x
anchorMagY = myMagnifier.y

#State Machine Approach for Double Tap
pinch_state = "OPEN"
last_pinch_time = 0.0
opened_between = False
MAX_DOUBLE_TAP_INTERVAL = 1.0


#Loop
while True:
    #Preprocessing
    ret, frame = cap.read()
    h, w, c = frame.shape
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgbFrame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB);
    mpImage = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgbFrame)
    results = detector.recognize_for_video(mpImage, frameTimestamp)
    frameTimestamp += 1


    #Identification/Calculations
    if results.gestures and results.gestures[0]:
        for hand2d, hand3d, handGestureDetected, handHandedness in zip(results.hand_landmarks, results.hand_world_landmarks, results.gestures, results.handedness):
            thumbPos = hand2d[4]
            indexPos = hand2d[8]
            handedness_label = handHandedness[0].category_name if handHandedness else "Right"
            if handedness_label == "Left": handedness_label = "Right" 
            else: handedness_label = "Left"

            palmSpan3d = calculate3dDistance(hand3d[0], hand3d[9])
            

            is_fist = True
            if palmSpan3d > 1e-6:
                #for i in fingertips:
                #    currentFingerDistance = calculate3dDistance(hand3d[0], hand3d[i]) / palmSpan3d
                #    print(currentFingerDistance)
                #    if currentFingerDistance >= 1.2:
                #        is_fist = False
                #        break


                avg3dRatioFingersClosed = sum(
                    calculate3dDistance(hand3d[0], hand3d[i]) for i in fingertips
                ) / (len(fingertips) * palmSpan3d)
                is_fist = avg3dRatioFingersClosed < 0.9

            # Palm plane cross product z-component: (index_MCP -> pinky_MCP) x (wrist -> middle_MCP)
            ax = hand3d[17].x - hand3d[5].x 
            ay = hand3d[17].y - hand3d[5].y 
            az = hand3d[17].z - hand3d[5].z 
            ux = hand3d[9].x - hand3d[0].x 
            uy = hand3d[9].y - hand3d[0].y 
            uz = hand3d[9].z - hand3d[0].z 

            nx = ay * uz - az * uy
            ny = az * ux - ax * uz
            nz = ax * uy - ay * ux

            n_mag = math.sqrt(nx * nx + ny * ny + nz * nz)
            unit_nz = (nz / n_mag) if n_mag > 1e-9 else 0.0
            unit_ny = (ny / n_mag) if n_mag > 1e-9 else 0.0

            # Mirrored frame convention:
            # Right hand palm-facing -> normal_z < -margin
            # Left hand palm-facing  -> normal_z > +margin
            min_facing = 0.7

            if handedness_label == "Right":
                is_front_facing = -1.2 < unit_nz and unit_nz < 0 and -0.5 < unit_ny and unit_ny < 0.8
            else:
                is_front_facing = (0 < unit_nz and unit_nz < 1.2) and -0.8 < unit_ny and unit_ny < 0.5

            if is_fist and is_front_facing:
                release_frames = 0
                fingerGestureText = "Fist"

                # Lock the anchor ONLY on the first frame you close your fist
                if anchorWrist is None:
                    anchorWrist = hand2d[0]
                    anchorMagX = myMagnifier.x
                    anchorMagY = myMagnifier.y
            else:
                fingerGestureText = "Not Fist"
                release_frames += 1

                # Clear the anchor after releasing your fist so the magnifier stops moving
                if release_frames >= RELEASE_THRESHOLD:
                    anchorWrist = None


            #Calculate 2d distance between current hand position and anchorWrist
            if anchorWrist and (anchorWrist != hand2d[0]): #Only caluclates if difference
                xPixelDistance = int((hand2d[0].x - anchorWrist.x) * screenWidth)
                yPixelDistance = int((hand2d[0].y - anchorWrist.y) * screenHeight)

                #update the magnifier
                myMagnifier.x = anchorMagX + xPixelDistance*sensitivity
                myMagnifier.y = anchorMagY + yPixelDistance*sensitivity
                #myMagnifier.update(0, 0)

            else: 
                #myMagnifier.update(0, 0)
                anchorMagX = myMagnifier.x
                anchorMagY = myMagnifier.y
            


            

            thumbToPoint3dRatio = calculate3dDistance(hand3d[4], hand3d[8]) / palmSpan3d

            cv2.line(frame, (int(thumbPos.x*w), int(thumbPos.y*h)), (int(indexPos.x*w), int(indexPos.y*h)), (0, 255, 0), 2)
            
            cv2.circle(frame, (int(hand2d[0].x*w), int(hand2d[0].y*h)), 20, (0, 255, 0), -1)
            if anchorWrist: cv2.circle(frame, (int(anchorWrist.x*w), int(anchorWrist.y*h)), 20, (0, 0, 255), -1)

            cv2.putText(frame, str(thumbToPoint3dRatio), (int(hand2d[0].x*w), int(hand2d[0].y*h)), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), 2)

        #Double Tap Logic
        now = time.monotonic()

        if thumbToPoint3dRatio < 0.4:
            if pinch_state == "OPEN":
                # Transitioned from OPEN -> PINCHED
                pinch_state = "PINCHED"

                if opened_between and (now - last_pinch_time) <= MAX_DOUBLE_TAP_INTERVAL:
                    # Valid 2nd pinch after opening within 1 second!
                    if myMagnifier.is_visible:
                        myMagnifier.hide()
                        myMagnifier.is_visible = False
                    else:
                        myMagnifier.reopen()
                        myMagnifier.is_visible = True


                    opened_between = False
                    last_pinch_time = 0.0
                    
                else:
                    # Start tracking the 1st pinch
                    last_pinch_time = now
                    opened_between = False
        elif thumbToPoint3dRatio > 0.6:
            if pinch_state == "PINCHED":
                # Transitioned from PINCHED -> OPEN
                pinch_state = "OPEN"
                if (now - last_pinch_time) <= MAX_DOUBLE_TAP_INTERVAL:
                    opened_between = True



            
        

    if myMagnifier.is_visible: myMagnifier.update(0, 0)


    cv2.imshow("Hand detection", frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


