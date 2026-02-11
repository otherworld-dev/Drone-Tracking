# Drone Detection and Tracking System

Real-time drone detection and tracking using a YOLOv11n model and a USB camera (Camo). The system operates in two modes: **SCANNING** (searching for drones) and **TRACKING** (following a detected drone and logging its position relative to the camera centre).

## System Overview

```
Camera (Camo via USB-C)          Trained YOLOv11n Model (best.pt)
         \                              /
          \                            /
           v                          v
     +------------------------------------+
     | SCANNING MODE                      |
     | Run inference on camera frames     |
     | looking for drones                 |
     +------------------------------------+
                    |
              Drone detected?
              /            \
           No               Yes
            |                |
        Loop back     +--------------------+
                      | TRACKING MODE      |
                      | Draw bounding box, |
                      | calculate offset   |
                      | from frame centre, |
                      | log to CSV         |
                      +--------------------+
                               |
                        Drone lost for
                        ~1 second?
                        /          \
                     No             Yes
                      |              |
                  Continue      Return to
                  tracking      SCANNING
```

## Requirements

- Python 3.11
- A USB camera (tested with Camo virtual webcam over USB-C)
- A trained YOLOv11n model file (`best.pt`)

## Setup

1. **Install dependencies:**

   ```
   pip install -r requirements.txt
   ```

2. **Place the model file:**

   Copy `best.pt` into the project directory (same folder as `drone_detector.py`).

## Usage

**Basic (auto-detect camera):**

```
python drone_detector.py
```

**With options:**

```
python drone_detector.py --model path/to/best.pt --camera 1 --confidence 0.4
```

| Argument       | Default    | Description                                  |
|----------------|------------|----------------------------------------------|
| `--model`      | `best.pt`  | Path to the YOLO model file                  |
| `--camera`     | Auto-detect| Camera index (skips interactive selection)    |
| `--confidence` | `0.5`      | Minimum detection confidence threshold       |

**Controls:**

- Press `q` to quit.

## Display Overlay

When running, the video feed shows:

- **Green crosshair** at the frame centre (reference point)
- **Mode label** in the top-left corner (green for SCANNING, red for TRACKING)
- When a drone is detected:
  - **Red bounding box** around the drone
  - **Red dot** at the bounding box centre
  - **Blue line** from frame centre to drone centre
  - **Confidence score** above the bounding box
  - **Offset values** below the bounding box: `dx`, `dy` (pixels from frame centre), and Euclidean distance

## CSV Output

Each session produces a timestamped log file (e.g., `tracking_log_2026-02-11_14-30-00.csv`) containing:

| Column             | Description                                      |
|--------------------|--------------------------------------------------|
| `timestamp`        | ISO 8601 timestamp of the detection              |
| `drone_center_x`   | X coordinate of the drone bounding box centre    |
| `drone_center_y`   | Y coordinate of the drone bounding box centre    |
| `dx`               | Horizontal offset from frame centre (pixels)     |
| `dy`               | Vertical offset from frame centre (pixels)       |
| `euclidean_distance`| Straight-line distance from frame centre (pixels)|
| `confidence`       | Model confidence score for the detection         |

## Configuration

Key constants in `drone_detector.py`:

| Constant             | Value  | Description                                         |
|----------------------|--------|-----------------------------------------------------|
| `FRAME_WIDTH`        | 1280   | Requested camera resolution width                   |
| `FRAME_HEIGHT`       | 720    | Requested camera resolution height                  |
| `LOST_THRESHOLD`     | 15     | Inference frames without detection before reverting to SCANNING (~1 second) |
| `CONFIDENCE_THRESHOLD`| 0.5   | Default minimum confidence for detections           |

## Project Structure

```
Ed Drone Tracking/
├── drone_detector.py       # Main application
├── requirements.txt        # Python dependencies
├── best.pt                 # YOLOv11n trained model (user-provided)
├── tracking_log_*.csv      # Generated tracking logs (one per session)
└── README.md
```
