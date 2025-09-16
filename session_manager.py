import os
import json
import shutil
from datetime import datetime
import cv2

class SquatSessionManager:
    def __init__(self, base_folder="squat_workouts"):
        self.base_folder = base_folder
        self.sessions_folder = os.path.join(base_folder, "sessions")
        self.videos_folder = os.path.join(base_folder, "videos")
        
    def list_sessions(self):
        """List all saved squat sessions"""
        if not os.path.exists(self.sessions_folder):
            print("No sessions found.")
            return []
        
        session_files = [f for f in os.listdir(self.sessions_folder) if f.endswith('.json')]
        sessions = []
        
        for session_file in session_files:
            try:
                with open(os.path.join(self.sessions_folder, session_file), 'r') as f:
                    session_data = json.load(f)
                    sessions.append(session_data)
            except Exception as e:
                print(f"Error reading {session_file}: {e}")
        
        # Sort by timestamp
        sessions.sort(key=lambda x: x.get('timestamp', ''), reverse=True)
        return sessions
    
    def display_sessions(self):
        """Display all sessions in a formatted way"""
        sessions = self.list_sessions()
        
        if not sessions:
            print("No sessions found.")
            return
        
        print("\n=== Squat Sessions ===")
        print(f"{'Session ID':<20} {'Date':<12} {'Squats':<8} {'Duration':<10} {'Video':<8}")
        print("-" * 70)
        
        for session in sessions:
            session_id = session.get('session_id', 'Unknown')[:18]
            timestamp = session.get('timestamp', '')
            date = timestamp.split('T')[0] if timestamp else 'Unknown'
            squats = session.get('total_squats', 0)
            duration = f"{session.get('session_duration', 0):.1f}s"
            has_video = "Yes" if self.has_video(session.get('video_file', '')) else "No"
            
            print(f"{session_id:<20} {date:<12} {squats:<8} {duration:<10} {has_video:<8}")
    
    def has_video(self, video_filename):
        """Check if video file exists"""
        if not video_filename:
            return False
        video_path = os.path.join(self.videos_folder, video_filename)
        return os.path.exists(video_path)
    
    def get_session_stats(self):
        """Get overall statistics"""
        sessions = self.list_sessions()
        
        if not sessions:
            return None
        
        total_squats = sum(s.get('total_squats', 0) for s in sessions)
        total_duration = sum(s.get('session_duration', 0) for s in sessions)
        total_sessions = len(sessions)
        
        # Find best session
        best_session = max(sessions, key=lambda x: x.get('total_squats', 0))
        
        stats = {
            'total_sessions': total_sessions,
            'total_squats': total_squats,
            'total_duration': total_duration,
            'average_squats_per_session': total_squats / total_sessions,
            'average_session_duration': total_duration / total_sessions,
            'best_session': {
                'session_id': best_session.get('session_id'),
                'squats': best_session.get('total_squats'),
                'date': best_session.get('timestamp', '').split('T')[0]
            }
        }
        
        return stats
    
    def display_stats(self):
        """Display overall statistics"""
        stats = self.get_session_stats()
        
        if not stats:
            print("No session data available.")
            return
        
        print("\n=== Overall Statistics ===")
        print(f"Total Sessions: {stats['total_sessions']}")
        print(f"Total Squats: {stats['total_squats']}")
        print(f"Total Workout Time: {stats['total_duration']:.1f} seconds ({stats['total_duration']/60:.1f} minutes)")
        print(f"Average Squats per Session: {stats['average_squats_per_session']:.1f}")
        print(f"Average Session Duration: {stats['average_session_duration']:.1f} seconds")
        print(f"Best Session: {stats['best_session']['squats']} squats on {stats['best_session']['date']}")
    
    def export_sessions(self, export_file="squat_sessions_export.json"):
        """Export all session data to a single file"""
        sessions = self.list_sessions()
        
        export_data = {
            'export_date': datetime.now().isoformat(),
            'total_sessions': len(sessions),
            'sessions': sessions,
            'statistics': self.get_session_stats()
        }
        
        with open(export_file, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"Sessions exported to {export_file}")
    
    def cleanup_old_sessions(self, days_old=30):
        """Remove sessions older than specified days"""
        # This is a simple implementation - you could make it more sophisticated
        print(f"Cleanup feature - would remove sessions older than {days_old} days")
        print("(Implementation depends on your specific needs)")

def main_session_manager():
    """Interactive session manager"""
    manager = SquatSessionManager()
    
    while True:
        print("\n=== Squat Session Manager ===")
        print("1. List sessions")
        print("2. Show statistics")
        print("3. Export sessions")
        print("4. Cleanup old sessions")
        print("5. Exit")
        
        choice = input("Choose an option (1-5): ").strip()
        
        if choice == '1':
            manager.display_sessions()
        elif choice == '2':
            manager.display_stats()
        elif choice == '3':
            export_file = input("Export filename (default: squat_sessions_export.json): ").strip()
            if not export_file:
                export_file = "squat_sessions_export.json"
            manager.export_sessions(export_file)
        elif choice == '4':
            days = input("Remove sessions older than how many days? (default: 30): ").strip()
            days = int(days) if days.isdigit() else 30
            manager.cleanup_old_sessions(days)
        elif choice == '5':
            break
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main_session_manager()