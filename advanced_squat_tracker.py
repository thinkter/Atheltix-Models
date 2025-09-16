import cv2
import numpy as np
from squat_tracker import SquatTracker
import json
import time
from collections import deque

class AdvancedSquatTracker(SquatTracker):
    def __init__(self, model_path='yolo11n-pose.pt'):
        super().__init__(model_path)
        self.squat_times = []  # Store squat completion times
        self.angle_history = deque(maxlen=30)  # Store angle history for smoothing
        self.form_feedback = []
        self.session_start_time = time.time()
        
        # Form analysis thresholds
        self.good_form_knee_angle_min = 70   # Minimum knee angle for good depth
        self.good_form_knee_angle_max = 120  # Maximum knee angle at bottom
        self.back_angle_threshold = 45       # Maximum forward lean
    
    def analyze_form(self, keypoints, hip_angle, knee_angles):
        """
        Analyze squat form and provide feedback
        """
        feedback = []
        
        # Check squat depth
        min_knee_angle = min(knee_angles) if all(k is not None for k in knee_angles) else None
        if min_knee_angle and min_knee_angle > self.good_form_knee_angle_max:
            feedback.append("Go deeper! Squat below parallel.")
        elif min_knee_angle and min_knee_angle < self.good_form_knee_angle_min:
            feedback.append("Great depth!")
        
        # Check back position (simplified)
        if hip_angle and hip_angle < 90:
            feedback.append("Keep your chest up!")
        
        # Check knee tracking (simplified - you could add more complex analysis)
        if knee_angles[0] and knee_angles[1]:
            knee_diff = abs(knee_angles[0] - knee_angles[1])
            if knee_diff > 20:
                feedback.append("Keep knees aligned!")
        
        return feedback
    
    def detect_squat(self, keypoints):
        """
        Enhanced squat detection with form analysis
        """
        is_squatting, hip_angle, knee_angles = super().detect_squat(keypoints)
        
        # Add to angle history for smoothing
        if hip_angle:
            self.angle_history.append(hip_angle)
        
        # Analyze form if squatting
        if is_squatting:
            form_feedback = self.analyze_form(keypoints, hip_angle, knee_angles)
            self.form_feedback = form_feedback
        
        # Record squat completion time
        if self.previous_state == "squatting" and hip_angle and hip_angle > self.squat_threshold_up:
            current_time = time.time()
            self.squat_times.append(current_time - self.session_start_time)
        
        return is_squatting, hip_angle, knee_angles
    
    def get_statistics(self):
        """
        Get workout statistics
        """
        stats = {
            'total_squats': self.squat_count,
            'session_duration': time.time() - self.session_start_time,
            'squats_per_minute': 0,
            'average_squat_time': 0
        }
        
        if len(self.squat_times) > 1:
            # Calculate squats per minute
            session_duration_minutes = stats['session_duration'] / 60
            stats['squats_per_minute'] = self.squat_count / session_duration_minutes
            
            # Calculate average time between squats
            squat_intervals = [self.squat_times[i] - self.squat_times[i-1] 
                             for i in range(1, len(self.squat_times))]
            stats['average_squat_time'] = np.mean(squat_intervals)
        
        return stats
    
    def draw_advanced_info(self, frame):
        """
        Draw advanced information including form feedback and stats
        """
        # Draw basic info
        cv2.putText(frame, f"Squats: {self.squat_count}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Draw form feedback
        y_pos = 70
        for feedback in self.form_feedback[:3]:  # Show max 3 feedback items
            cv2.putText(frame, feedback, (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            y_pos += 25
        
        # Draw statistics
        stats = self.get_statistics()
        session_minutes = int(stats['session_duration'] / 60)
        session_seconds = int(stats['session_duration'] % 60)
        
        cv2.putText(frame, f"Time: {session_minutes:02d}:{session_seconds:02d}", 
                   (10, frame.shape[0] - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        if stats['squats_per_minute'] > 0:
            cv2.putText(frame, f"Rate: {stats['squats_per_minute']:.1f}/min", 
                       (10, frame.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def save_session(self, filename="squat_session.json"):
        """
        Save session data to JSON file
        """
        session_data = {
            'total_squats': self.squat_count,
            'session_duration': time.time() - self.session_start_time,
            'squat_times': self.squat_times,
            'statistics': self.get_statistics()
        }
        
        with open(filename, 'w') as f:
            json.dump(session_data, f, indent=2)
        
        print(f"Session saved to {filename}")

def main_advanced():
    """
    Main function for advanced squat tracking
    """
    tracker = AdvancedSquatTracker()
    #cap = cv2.VideoCapture(0)
    cap = cv2.VideoCapture("output.webm")
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Advanced Squat Tracking started!")
    print("Controls:")
    print("- 'q': Quit and save session")
    print("- 'r': Reset count")
    print("- 's': Save current session")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        processed_frame = tracker.process_frame(frame)
        
        # Draw advanced info
        tracker.draw_advanced_info(processed_frame)
        
        cv2.imshow('Advanced Squat Tracker', processed_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            tracker.save_session()
            break
        elif key == ord('r'):
            tracker.squat_count = 0
            tracker.squat_times = []
            tracker.session_start_time = time.time()
            print("Session reset!")
        elif key == ord('s'):
            tracker.save_session()
    
    # tracker.save_session()
    cap.release()
    cv2.destroyAllWindows()
    
    # Print final statistics
    stats = tracker.get_statistics()
    print("\n=== Session Summary ===")
    print(f"Total Squats: {stats['total_squats']}")
    print(f"Session Duration: {stats['session_duration']:.1f} seconds")
    print(f"Average Rate: {stats['squats_per_minute']:.1f} squats/minute")

if __name__ == "__main__":
    main_advanced()
