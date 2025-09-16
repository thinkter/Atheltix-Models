import cv2
from squat_tracker import SquatTracker

def track_squats_in_video(video_path, output_path=None):
    """
    Track squats in a video file
    """
    tracker = SquatTracker()
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Setup video writer if output path is provided
    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process frame
        processed_frame = tracker.process_frame(frame)
        
        # Write frame if output is specified
        if out:
            out.write(processed_frame)
        
        # Display progress
        frame_count += 1
        if frame_count % 30 == 0:  # Print every 30 frames
            progress = (frame_count / total_frames) * 100
            print(f"Progress: {progress:.1f}% - Squats detected: {tracker.squat_count}")
        
        # Optional: display frame (comment out for faster processing)
        cv2.imshow('Squat Tracking', processed_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()
    
    print(f"Video processing complete!")
    print(f"Total squats detected: {tracker.squat_count}")

if __name__ == "__main__":
    # Example usage
    video_path = "squat_video.mp4"  # Replace with your video path
    output_path = "squat_tracked_output.mp4"  # Optional output path
    
    track_squats_in_video(video_path, output_path)
