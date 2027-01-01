from key_points import Tracker 
from rule_based import DetectGesture
import numpy
from collections import deque
import cv2 as cv

#frames can be stored in a deque [{person1: keypoints, person2:keypoints, person3:keypoints}]
lastFrames = deque(maxlen=50)

def pipeline(recognition_method):
    tracker1 = Tracker()
    results = tracker1.run_keypoint_on_webcam(0, 0.5)               #runs continuously and outputs one frame

    for r in results:          
        annotated_frame = r.plot()
        cur = add_key_points(r)
        lastFrames.append(cur)

        if cur and recognition_method == "rule_based":
            #switch between tcn and rule_based
            gesture = DetectGesture(lastFrames[-1][0])
            action = gesture.get_action()
            if action:
                cv.putText(annotated_frame, action, (40, 40), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                # activate midi control script
                

        cv.imshow("guitar gesture board", annotated_frame)
        cv.waitKey(1)


def add_key_points(r):
    boxes = r.boxes
    keypoints = r.keypoints.xyn
    cur = {}
    for i, box_id in enumerate(boxes):
        cur[i] = keypoints[i]
    return cur

pipeline(recognition_method="rule_based")
