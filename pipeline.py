from key_points import Tracker 
from rule_based import DetectGesture
import numpy
from collections import deque
import cv2 as cv

#frames can be stored in a deque [{person1: keypoints, person2:keypoints, person3:keypoints}]
lastFrames = deque(maxlen=50)

def pipeline(mode):
    tracker1 = Tracker()
    if mode == "webcam":
        results = tracker1.run_keypoint_on_webcam(0, 0.5)

        # getting results is one frame
        for r in results:
            annotated_frame = r.plot()
            
            boxes = r.boxes
            keypoints = r.keypoints.xyn
            cur = {}
            for i, box_id in enumerate(boxes):
                cur[i] = keypoints[i]
                
            lastFrames.append(cur)
            if cur:
                gesture = DetectGesture(lastFrames[-1][0])
                action = gesture.get_action()
                if action:
                    cv.putText(annotated_frame, action, (40, 40), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            cv.imshow("guitar gesture board", annotated_frame)
            cv.waitKey(1)


        
    #test on an image 
    if mode == "test_image":
        results = tracker1.run_keypoint_on_image(image_path="images/right_arm/image1.jpg", output_path="images/right_arm/image1Output.jpg", conf=0.5) 
        for r in results:
            boxes = r.boxes
            keypoints = r.keypoints.xyn
            for i, box_id in enumerate(boxes):
                person_keypoints = keypoints[i]
                if box_id not in lastFrames:
                    lastFrames[box_id] = []
                lastFrames[box_id].append(person_keypoints.numpy())

        for k, v in lastFrames.items():
            for arr in v:
                gesture = DetectGesture(arr)
                print(gesture.get_action())

pipeline(mode ="webcam")
