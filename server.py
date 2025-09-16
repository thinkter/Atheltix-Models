from fastapi import FastAPI, UploadFile, File
import os
import shutil

from squat_tracker_with_video_save import process_existing_video_with_save

app = FastAPI()

BUCKET_DIR = "input_videos"
os.makedirs(BUCKET_DIR, exist_ok=True)

@app.post("/upload/")
async def upload_file(file: UploadFile = File(...)):
    file_path = os.path.join(BUCKET_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    process_existing_video_with_save(file_path, "tracked_videos")  #this is fucking inefficient and should be optimized
    return {"message": f"Saved {file.filename} to {BUCKET_DIR} and processed it."}

@app.get("/")
async def root():
    return {"message": "Welcome to the file upload API"}