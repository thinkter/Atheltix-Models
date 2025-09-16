import cv2
import numpy as np
import math
from ultralytics import YOLO
import time

class SquatTracker:
    def __init__(self, model_path='yolo11n-pose.pt'):
        """
        Initialize the squat tracker with YOLO11 pose estimation model
        """
        self.model = YOLO(model_path)
        self.squat_count = 0
        self.is_squatting = False
        self.squat_threshold_down = 120  # degrees - when hip angle is less than this, person is squatting
        self.squat_threshold_up = 160    # degrees - when hip angle is more than this, person is standing
        self.previous_state = "standing"  # "standing" or "squatting"
        
        # COCO pose keypoints indices
        self.KEYPOINTS = {
            'nose': 0, 'left_eye': 1, 'right_eye': 2, 'left_ear': 3, 'right_ear': 4,
            'left_shoulder': 5, 'right_shoulder': 6, 'left_elbow': 7, 'right_elbow': 8,
            'left_wrist': 9, 'right_wrist': 10, 'left_hip': 11, 'right_hip': 12,
            'left_knee': 13, 'right_knee': 14, 'left_ankle': 15, 'right_ankle': 16
        }
    
    def calculate_angle(self, p1, p2, p3):
        """
        Calculate angle between three points
        p2 is the vertex of the angle
        """
        v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
        v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])
        
        # Calculate the angle between vectors
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)
        
        return np.degrees(angle)
    
    def get_hip_angle(self, keypoints):
        """
        Calculate hip angle using shoulder, hip, and knee points
        """
        try:
            # Get left side points
            left_shoulder = keypoints[self.KEYPOINTS['left_shoulder']]
            left_hip = keypoints[self.KEYPOINTS['left_hip']]
            left_knee = keypoints[self.KEYPOINTS['left_knee']]
            
            # Get right side points
            right_shoulder = keypoints[self.KEYPOINTS['right_shoulder']]
            right_hip = keypoints[self.KEYPOINTS['right_hip']]
            right_knee = keypoints[self.KEYPOINTS['right_knee']]
            
            # Calculate angles for both sides
            left_angle = self.calculate_angle(left_shoulder, left_hip, left_knee)
            right_angle = self.calculate_angle(right_shoulder, right_hip, right_knee)
            
            # Return average angle
            return (left_angle + right_angle) / 2
        except:
            return None
    
    def get_knee_angle(self, keypoints, side='left'):
        """
        Calculate knee angle using hip, knee, and ankle points
        """
        try:
            if side == 'left':
                hip = keypoints[self.KEYPOINTS['left_hip']]
                knee = keypoints[self.KEYPOINTS['left_knee']]
                ankle = keypoints[self.KEYPOINTS['left_ankle']]
            else:
                hip = keypoints[self.KEYPOINTS['right_hip']]
                knee = keypoints[self.KEYPOINTS['right_knee']]
                ankle = keypoints[self.KEYPOINTS['right_ankle']]
            
            angle = self.calculate_angle(hip, knee, ankle)
            return angle
        except:
            return None
    
    def detect_squat(self, keypoints):
        """
        Detect if person is performing a squat based on hip and knee angles
        """
        hip_angle = self.get_hip_angle(keypoints)
        left_knee_angle = self.get_knee_angle(keypoints, 'left')
        right_knee_angle = self.get_knee_angle(keypoints, 'right')
        
        if hip_angle is None or left_knee_angle is None or right_knee_angle is None:
            return False, hip_angle, (left_knee_angle, right_knee_angle)
        
        # Person is squatting if hip angle is small and knee angles are small
        is_squatting = (hip_angle < self.squat_threshold_down and 
                       left_knee_angle < 140 and right_knee_angle < 140)
        
        # Person is standing if hip angle is large
        is_standing = hip_angle > self.squat_threshold_up
        
        # Count squats (transition from squatting to standing)
        if self.previous_state == "squatting" and is_standing:
            self.squat_count += 1
            self.previous_state = "standing"
        elif is_squatting:
            self.previous_state = "squatting"
        
        return is_squatting, hip_angle, (left_knee_angle, right_knee_angle)
    
    def draw_pose(self, frame, keypoints, connections=None):
        """
        Draw pose keypoints and connections on the frame
        """
        # Define pose connections (skeleton)
        if connections is None:
            connections = [
                # Head
                (0, 1), (0, 2), (1, 3), (2, 4),
                # Body
                (5, 6), (5, 11), (6, 12), (11, 12),
                # Arms
                (5, 7), (7, 9), (6, 8), (8, 10),
                # Legs
                (11, 13), (13, 15), (12, 14), (14, 16)
            ]
        
        # Draw connections
        for connection in connections:
            pt1_idx, pt2_idx = connection
            if pt1_idx < len(keypoints) and pt2_idx < len(keypoints):
                pt1 = tuple(map(int, keypoints[pt1_idx][:2]))
                pt2 = tuple(map(int, keypoints[pt2_idx][:2]))
                cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
        
        # Draw keypoints
        for i, keypoint in enumerate(keypoints):
            x, y = int(keypoint[0]), int(keypoint[1])
            cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
    
    def process_frame(self, frame):
        """
        Process a single frame and detect squats
        """
        results = self.model(frame, verbose=False)
        
        for result in results:
            if result.keypoints is not None:
                keypoints = result.keypoints.data[0].cpu().numpy()
                
                # Check if we have valid keypoints
                if len(keypoints) > 0:
                    # Draw pose
                    self.draw_pose(frame, keypoints)
                    
                    # Detect squat
                    is_squatting, hip_angle, knee_angles = self.detect_squat(keypoints)
                    
                    # Draw information on frame
                    self.draw_info(frame, is_squatting, hip_angle, knee_angles)
        
        return frame
    
    def draw_info(self, frame, is_squatting, hip_angle, knee_angles):
        """
        Draw squat information on the frame
        """
        # Draw squat count
        cv2.putText(frame, f"Squats: {self.squat_count}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Draw current state
        state_text = "SQUATTING" if is_squatting else "STANDING"
        color = (0, 255, 0) if is_squatting else (255, 0, 0)
        cv2.putText(frame, f"State: {state_text}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Draw angles if available
        if hip_angle is not None:
            cv2.putText(frame, f"Hip Angle: {hip_angle:.1f}°", (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        if knee_angles[0] is not None:
            cv2.putText(frame, f"L Knee: {knee_angles[0]:.1f}°", (10, 140), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        if knee_angles[1] is not None:
            cv2.putText(frame, f"R Knee: {knee_angles[1]:.1f}°", (10, 170), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

def main():
    """
    Main function to run squat tracking
    """
    # Initialize squat tracker
    tracker = SquatTracker()
    
    # Initialize webcam (use 0 for default camera)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Starting squat tracking... Press 'q' to quit, 'r' to reset count")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Process frame
        processed_frame = tracker.process_frame(frame)
        
        # Display frame
        cv2.imshow('Squat Tracker', processed_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            tracker.squat_count = 0
            print("Squat count reset!")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print(f"Final squat count: {tracker.squat_count}")

if __name__ == "__main__":
    main()
