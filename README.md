# Athletix Pose Models

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/video-OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Status](https://img.shields.io/badge/status-prototype-f59e0b)

Computer-vision prototypes for counting squats, evaluating movement, and processing workout videos.

</div>

## Processing pipeline

```mermaid
flowchart LR
  INPUT["Camera or video"] --> POSE["Pose landmarks"]
  POSE --> ANGLES["Joint-angle analysis"]
  ANGLES --> STATE["Squat phase tracking"]
  STATE --> METRICS["Reps and session metrics"]
  METRICS --> OUTPUT["Annotated video / API result"]
```

## What is included

- `squat_tracker.py` — the base tracking implementation.
- `advanced_squat_tracker.py` — extended tracking and feedback logic.
- `squat_tracker_video.py` and `squat_tracker_with_video_save.py` — video-oriented processing paths.
- `batch_video_processor.py` — processes a folder of input videos.
- `session_manager.py` — collects metrics across a workout session.
- `server.py` — a small FastAPI upload service.
- `main.py` — an Ultralytics YOLO pose-tracking experiment.

## Setup

The project metadata currently lists only OpenCV, while some entry points also import FastAPI, Uvicorn, and Ultralytics. Install the dependencies required by the script you plan to run:

```bash
uv sync
uv add fastapi uvicorn python-multipart ultralytics
```

## Run

Process videos placed in `input_videos/`:

```bash
uv run python batch_video_processor.py
```

Start the upload API:

```bash
uv run uvicorn server:app --reload
```

## Status

This repository collects active prototypes rather than a single packaged model. Interfaces and dependency requirements may change as the tracking pipeline is consolidated.
