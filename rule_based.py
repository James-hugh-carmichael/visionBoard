"""
This file awill contain simple rules
    We will need 4 different gestures 
        - kicking left foot
        - kicking right foot 
        - left arm side
        - right arm side
    Overall we will go with this for simplicity - but if we finish earlier we can go more advanced
"""
import math 
import numpy

class DetectGesture():
    def __init__(self, key_points):
        self.key_points = key_points

    def is_left_kick(self):
        left_hip, right_hip, left_foot, right_foot = self.key_points[11], self.key_points[12], self.key_points[15], self.key_points[16]
        middle = (left_hip + right_hip) / 2
        angle = getAngle(left_foot, middle, right_foot)
        # if the angle between the left -> hip -> right is great enough and if the left foot is higher than a certain point down the right leg
        if angle >= 40 and  right_foot[1] + (right_hip[1] - right_foot[1]) / 4 > left_foot[1]:
            return True

    def is_right_kick(self):
        left_hip, right_hip, left_foot, right_foot = self.key_points[11], self.key_points[12], self.key_points[15], self.key_points[16]
        middle = (left_hip + right_hip) / 2
        angle = getAngle(left_foot, middle, right_foot)
        if angle >= 40 and left_foot[1] + (left_hip[1] - left_foot[1]) / 4 > right_foot[1]:
            return True
        
    def left_arm_side(self):
        left_wrist, left_elbow, left_shoulder, left_hip = self.key_points[9], self.key_points[7], self.key_points[5], self.key_points[11]
        angle1 = getAngle(left_wrist, left_elbow, left_shoulder)
        angle2 = getAngle(left_wrist, left_shoulder, left_hip)
        # if arm is near straight and it is to the side
        print(angle1, angle2)
        if angle1 >= 150 and  60 <= angle2 <= 120:
            return True

    def right_arm_side(self):
        right_wrist, right_elbow, right_shoulder, right_hip = self.key_points[10], self.key_points[8], self.key_points[6], self.key_points[12]
        angle1 = getAngle(right_wrist, right_elbow, right_shoulder)
        angle2 = getAngle(right_wrist, right_shoulder, right_hip)
        # if arm is near straight and it is to the side
        print(angle1, angle2)
        if angle1 >= 150 and  60 <= angle2 <= 120:
            return True

    def get_action(self):
        if self.is_left_kick():
            return "left kick"
        elif self.is_right_kick():
            return "right kick"
        elif self.left_arm_side():
            return "left arm side"
        elif self.right_arm_side():
            return "right arm side"
        
def getAngle(p1, p2, p3):
    ba = p1 - p2
    bc = p3 - p2
    try: 
        cosine_angle = numpy.dot(ba, bc) / (numpy.linalg.norm(ba) * numpy.linalg.norm(bc))
    except:
        print("div by 0")
        SystemExit()
    cosine_angle = numpy.clip(cosine_angle, -1, 1) 
    cosine_angle = numpy.arccos(cosine_angle)
    return numpy.degrees(cosine_angle)
    