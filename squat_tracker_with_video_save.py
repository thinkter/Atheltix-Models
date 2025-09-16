import cv2
import numpy as np
import os
import time
from datetime import datetime
from squat_tracker import SquatTracker
import json

class VideoSavingSquatTracker(SquatTracker):
    def __init__(self, model_path='yolo11n-pose.pt', save_folder='squat_sessions'):
        super().__init__(model_path)
        self.save_folder = save_folder
        self.session_id = self.generate_session_id()
        self.video_writer = None
        self.is_recording = False
        self.setup_folders()
        
    def generate_session_id(self):
        """Generate unique session ID with timestamp"""
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def setup_folders(self):
        """Create necessary folders for saving videos and data"""
        # Main folder structure
        folders = [
            self.save_folder,
            os.path.join(self.save_folder, 'videos'),
            os.path.join(self.save_folder, 'sessions'),
            os.path.join(self.save_folder, 'thumbnails')
        ]
        
        for folder in folders:
            os.makedirs(folder, exist_ok=True)
        
        print(f"Session folders created: {self.save_folder}")
    
    def start_recording(self, frame_width, frame_height, fps=30):
        """Start video recording"""
        if not self.is_recording:
            video_filename = f"squat_session_{self.session_id}.mp4"
            video_path = os.path.join(self.save_folder, 'videos', video_filename)
            
            # Use mp4v codec for better compatibility
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(video_path, fourcc, fps, (frame_width, frame_height))
            
            if self.video_writer.isOpened():
                self.is_recording = True
                print(f"Started recording: {video_path}")
                return True
            else:
                print("Failed to start video recording")
                return False
        return False
    
    def stop_recording(self):
        """Stop video recording and save session data"""
        if self.is_recording and self.video_writer:
            self.video_writer.release()
            self.video_writer = None
            self.is_recording = False
            
            # Save session data
            self.save_session_data()
            print("Recording stopped and session saved")
    
    def record_frame(self, frame):
        """Record a frame to video if recording is active"""
        if self.is_recording and self.video_writer:
            self.video_writer.write(frame)
    
    def save_session_data(self):
        """Save session statistics and metadata"""
        session_data = {
            'session_id': self.session_id,
            'total_squats': self.squat_count,
            'session_duration': time.time() - getattr(self, 'session_start_time', time.time()),
            'video_file': f"squat_session_{self.session_id}.mp4",
            'timestamp': datetime.now().isoformat(),
            'statistics': self.get_statistics() if hasattr(self, 'get_statistics') else {}
        }
        
        session_file = os.path.join(self.save_folder, 'sessions', f"session_{self.session_id}.json")
        with open(session_file, 'w') as f:
            json.dump(session_data, f, indent=2)
        
        print(f"Session data saved: {session_file}")
    
    def save_thumbnail(self, frame):
        """Save a thumbnail of the current frame"""
        thumbnail_path = os.path.join(self.save_folder, 'thumbnails', f"thumbnail_{self.session_id}.jpg")
        # Resize frame for thumbnail
        thumbnail = cv2.resize(frame, (320, 240))
        cv2.imwrite(thumbnail_path, thumbnail)
    
    def get_session_info(self):
        """Get current session information"""
        return {
            'session_id': self.session_id,
            'is_recording': self.is_recording,
            'squat_count': self.squat_count,
            'save_folder': self.save_folder
        }

def main_with_video_save():
    """
    Main function with video saving capabilities
    """
    # Initialize tracker with custom save folder
    save_folder = "squat_workouts"  # You can change this
    tracker = VideoSavingSquatTracker(save_folder=save_folder)
    tracker.session_start_time = time.time()
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    
    print("\n=== Squat Tracker with Video Recording ===")
    print("Controls:")
    print("- 'r': Start/Stop recording")
    print("- 'q': Quit (stops recording automatically)")
    print("- 'c': Reset squat count")
    print("- 't': Save thumbnail")
    print("- 's': Save session data")
    print("\nPress 'r' to start recording your squat session!")
    
    recording_started = False
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Process frame for squat detection
        processed_frame = tracker.process_frame(frame.copy())
        
        # Add recording indicator
        if tracker.is_recording:
            # Red recording dot
            cv2.circle(processed_frame, (frame_width - 30, 30), 10, (0, 0, 255), -1)
            cv2.putText(processed_frame, "REC", (frame_width - 70, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Record the processed frame
            tracker.record_frame(processed_frame)
        
        # Add session info
        session_info = tracker.get_session_info()
        cv2.putText(processed_frame, f"Session: {session_info['session_id']}", 
                   (10, frame_height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Display frame
        cv2.imshow('Squat Tracker - Video Recording', processed_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            # Quit and stop recording
            if tracker.is_recording:
                tracker.stop_recording()
            break
        
        elif key == ord('r'):
            # Toggle recording
            if not tracker.is_recording:
                if tracker.start_recording(frame_width, frame_height, fps):
                    recording_started = True
                    print("Recording started!")
            else:
                tracker.stop_recording()
                print("Recording stopped!")
        
        elif key == ord('c'):
            # Reset squat count
            tracker.squat_count = 0
            print("Squat count reset!")
        
        elif key == ord('t'):
            # Save thumbnail
            tracker.save_thumbnail(processed_frame)
            print("Thumbnail saved!")
        
        elif key == ord('s'):
            # Save session data
            tracker.save_session_data()
            print("Session data saved!")
    
    # Cleanup
    if tracker.is_recording:
        tracker.stop_recording()
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Print final session info
    print(f"\n=== Session Complete ===")
    print(f"Session ID: {tracker.session_id}")
    print(f"Total Squats: {tracker.squat_count}")
    print(f"Files saved in: {tracker.save_folder}")
    
    if recording_started:
        print(f"Video saved: {os.path.join(tracker.save_folder, 'videos', f'squat_session_{tracker.session_id}.mp4')}")

def process_existing_video_with_save(input_video_path, output_folder="processed_videos"):
    """
    Process an existing video file and save the tracked version
    """
    # Create output folder
    os.makedirs(output_folder, exist_ok=True)
    
    # Initialize tracker
    tracker = SquatTracker()
    
    # Open input video
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {input_video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create output filename
    input_filename = os.path.basename(input_video_path)
    name, ext = os.path.splitext(input_filename)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"{name}_tracked_{timestamp}.mp4"
    output_path = os.path.join(output_folder, output_filename)
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    
    if not out.isOpened():
        print("Error: Could not create output video")
        cap.release()
        return
    
    print(f"Processing video: {input_video_path}")
    print(f"Output will be saved to: {output_path}")
    
    frame_count = 0
    start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process frame
        processed_frame = tracker.process_frame(frame)
        
        # Write processed frame
        out.write(processed_frame)
        
        frame_count += 1
        
        # Show progress every 30 frames
        if frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            elapsed_time = time.time() - start_time
            estimated_total = elapsed_time * (total_frames / frame_count)
            remaining_time = estimated_total - elapsed_time
            
            print(f"Progress: {progress:.1f}% | Squats: {tracker.squat_count} | "
                  f"ETA: {remaining_time:.1f}s")
        
        # Optional: display frame (comment out for faster processing)
        # cv2.imshow('Processing', processed_frame)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break
    
    # Cleanup
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    # Save processing results
    results = {
        'input_video': input_video_path,
        'output_video': output_path,
        'total_squats': tracker.squat_count,
        'processing_time': time.time() - start_time,
        'total_frames': frame_count,
        'timestamp': datetime.now().isoformat()
    }
    
    results_file = os.path.join(output_folder, f"{name}_results_{timestamp}.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n=== Processing Complete ===")
    print(f"Output video: {output_path}")
    print(f"Results file: {results_file}")
    print(f"Total squats detected: {tracker.squat_count}")
    print(f"Processing time: {time.time() - start_time:.1f} seconds")

if __name__ == "__main__":
    # For live webcam with video saving
    main_with_video_save()
    
    # For processing existing video files (uncomment to use)
    # process_existing_video_with_save("your_video.mp4", "tracked_videos")