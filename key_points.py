"""File to get key points from an image using YOLO26 keypoint estimation. runs on webcam"""
from ultralytics import YOLO
import cv2

class Tracker():
    def __init__(self, model=YOLO("yolo26n-pose.pt")):
        self.model = model

    ## runs on webcam
    def run_keypoint_on_webcam(self, source, conf):
        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield self.model.track(frame, persist=True, tracker="deepocsort.yaml", conf=conf)[0]
           



