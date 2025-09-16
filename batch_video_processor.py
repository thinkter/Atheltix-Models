import os
import glob
from squat_tracker_with_video_save import process_existing_video_with_save

def batch_process_videos(input_folder, output_folder="batch_processed"):
    """
    Process multiple video files in a folder
    """
    # Supported video formats
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv' , '*.webm']
    
    video_files = []
    for ext in video_extensions:
        video_files.extend(glob.glob(os.path.join(input_folder, ext)))
        #video_files.extend(glob.glob(os.path.join(input_folder, ext.upper())))
    
    if not video_files:
        print(f"No video files found in {input_folder}")
        return
    
    print(f"Found {len(video_files)} video files to process:")
    for video in video_files:
        print(f"  - {os.path.basename(video)}")
    
    # Create output folder
    os.makedirs(output_folder, exist_ok=True)
    
    # Process each video
    for i, video_path in enumerate(video_files, 1):
        print(f"\n[{i}/{len(video_files)}] Processing: {os.path.basename(video_path)}")
        try:
            process_existing_video_with_save(video_path, output_folder)
        except Exception as e:
            print(f"Error processing {video_path}: {e}")
    
    print(f"\nBatch processing complete! Check {output_folder} for results.")

if __name__ == "__main__":
    # Example usage
    input_folder = "input_videos"  # Folder containing your video files
    output_folder = "tracked_videos"  # Where processed videos will be saved
    
    batch_process_videos(input_folder, output_folder)