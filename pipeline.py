from key_points import Tracker 
from rule_based import DetectGesture
import numpy

lastFrames = {}

def pipeline(mode):
    tracker1 = Tracker()
    if mode == "webcam":
        results = tracker1.run_keypoint_on_webcam(0, 0.5)
        
        for r in results:
            boxes = r.boxes
            keypoints = r.keypoints.xyn
            for i, box_id in enumerate(boxes):
                person_keypoints = keypoints[i]
                pose_history[track_id].append(person_pose)

    if mode == "test":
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



pipeline(mode ="test")
