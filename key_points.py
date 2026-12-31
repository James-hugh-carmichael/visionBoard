"""File to get key points from an image using YOLO26 keypoint estimation."""
from ultralytics import YOLO
import cv2

class Tracker():
    def __init__(self, model=YOLO("yolo26n-pose.pt")):
        self.model = model

    ## simple test for image
    def run_keypoint_on_image(self, image_path, output_path="output_image.jpg", conf=0.5):
        results = self.model(image_path, conf=conf)
        for result in results:
            annotated_frame = result.plot()
            cv2.imwrite(output_path, annotated_frame)
            if result.keypoints is not None:
                keypoints = result.keypoints.xy 
                print(f"Detected {len(keypoints)} person(s)")
                print(f"Keypoints shape: {keypoints.shape}")
        return results

    ## runs on webcam
    def run_keypoint_on_webcam(self, source, conf):
        results = self.model.track(source=source, stream=True, show=True, tracker="ocsort.yaml", conf=conf)
        return results



