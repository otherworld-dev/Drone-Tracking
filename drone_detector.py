import cv2
import csv
import json
import math
import argparse
import numpy as np
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO

# Constants
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
LOST_THRESHOLD = 15  # inference frames without detection before returning to SCANNING
CONFIDENCE_THRESHOLD = 0.5

# Camera selector
CONFIG_FILE = Path(__file__).parent / "camera_config.json"
PREVIEW_WIDTH = 640
PREVIEW_HEIGHT = 480
KEY_ENTER = 13
KEY_ESC = 27
KEY_LEFT = 2424832
KEY_RIGHT = 2555904

# States
SCANNING = "SCANNING"
TRACKING = "TRACKING"


def enumerate_cameras(max_index=10):
    """Try opening cameras 0..max_index, return list of working indices."""
    available = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(i)
            cap.release()
    return available


def load_camera_config():
    """Read saved camera index from config file. Returns int or None."""
    try:
        data = json.loads(CONFIG_FILE.read_text())
        return data["camera_index"]
    except (FileNotFoundError, KeyError, json.JSONDecodeError, ValueError):
        return None


def save_camera_config(camera_index):
    """Persist camera index to config file."""
    try:
        CONFIG_FILE.write_text(json.dumps({"camera_index": camera_index}, indent=2))
    except OSError as e:
        print(f"WARNING: Could not save camera config: {e}")


def _draw_preview_overlay(frame, text_lines):
    """Draw semi-transparent overlay bar with text lines at the bottom of a frame."""
    h, w = frame.shape[:2]
    bar_height = 40 * len(text_lines) + 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_height), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    for i, line in enumerate(text_lines):
        y = h - bar_height + 30 + i * 40
        cv2.putText(frame, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def preview_camera_selector(cameras):
    """Show live camera previews; user picks with arrow keys + Enter.

    Returns selected camera index, or None if the user presses Esc.
    """
    current = 0
    cap = None
    window_name = "Select Camera"

    try:
        while True:
            # (Re)open capture when switching cameras
            if cap is None:
                cap = cv2.VideoCapture(cameras[current], cv2.CAP_DSHOW)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, PREVIEW_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, PREVIEW_HEIGHT)

            ret, frame = False, None
            if cap.isOpened():
                ret, frame = cap.read()

            if not ret:
                frame = np.zeros((PREVIEW_HEIGHT, PREVIEW_WIDTH, 3), dtype=np.uint8)
                cv2.putText(frame, "Camera not available", (50, PREVIEW_HEIGHT // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            _draw_preview_overlay(frame, [
                f"Camera {cameras[current]}  ({current + 1}/{len(cameras)})",
                "Left/Right: switch | Enter: select | Esc: cancel",
            ])

            cv2.imshow(window_name, frame)
            key = cv2.waitKeyEx(30)

            if key == KEY_ENTER:
                return cameras[current]
            if key == KEY_ESC:
                return None
            if key in (KEY_LEFT, KEY_RIGHT):
                cap.release()
                cap = None
                if key == KEY_RIGHT:
                    current = (current + 1) % len(cameras)
                else:
                    current = (current - 1) % len(cameras)
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyWindow(window_name)


def confirm_saved_camera(saved_index, cameras):
    """Show saved camera preview; Enter to accept, C for full selector, Esc to cancel.

    Returns the camera index to use, or None (Esc), or -1 sentinel meaning
    'go to full selector'.
    """
    cap = cv2.VideoCapture(saved_index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, PREVIEW_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, PREVIEW_HEIGHT)
    window_name = "Confirm Camera"

    if not cap.isOpened():
        cap.release()
        return -1  # fall through to full selector

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                # Camera stopped working — fall through
                return -1

            _draw_preview_overlay(frame, [
                f"Saved camera (index {saved_index})",
                "Enter: use | C: choose different | Esc: cancel",
            ])

            cv2.imshow(window_name, frame)
            key = cv2.waitKeyEx(30)

            if key == KEY_ENTER:
                return saved_index
            if key == KEY_ESC:
                return None
            if key in (ord("c"), ord("C")):
                return -1
    finally:
        cap.release()
        cv2.destroyWindow(window_name)


def select_camera():
    """Interactive camera selection with preview and saved preferences."""
    print("Searching for cameras...")
    cameras = enumerate_cameras()

    if not cameras:
        print("ERROR: No cameras found.")
        return None

    if len(cameras) == 1:
        print(f"Found 1 camera (index {cameras[0]}), using it.")
        save_camera_config(cameras[0])
        return cameras[0]

    # Multiple cameras — check for saved preference
    print(f"Found {len(cameras)} cameras: {cameras}")
    saved = load_camera_config()
    result = None

    if saved is not None and saved in cameras:
        print(f"Saved camera preference: index {saved}")
        result = confirm_saved_camera(saved, cameras)
        if result == -1:
            result = None  # user wants full selector

    if result is None:
        result = preview_camera_selector(cameras)

    if result is not None:
        save_camera_config(result)
        print(f"Selected camera index {result}.")

    return result


def create_csv_logger(output_dir):
    """Create a timestamped CSV file for tracking data."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filepath = output_dir / f"tracking_log_{timestamp}.csv"
    file_handle = open(filepath, "w", newline="")
    writer = csv.writer(file_handle)
    writer.writerow([
        "timestamp",
        "drone_center_x", "drone_center_y",
        "dx", "dy",
        "euclidean_distance",
        "confidence",
    ])
    print(f"Logging to: {filepath}")
    return file_handle, writer


def draw_crosshair(frame, cx, cy):
    """Draw a small crosshair marking the frame center."""
    size = 20
    colour = (0, 255, 0)
    cv2.line(frame, (cx - size, cy), (cx + size, cy), colour, 1)
    cv2.line(frame, (cx, cy - size), (cx, cy + size), colour, 1)


def draw_detection(frame, box, confidence, frame_cx, frame_cy):
    """Draw bounding box, confidence, centre point, and offset vector."""
    x1, y1, x2, y2 = map(int, box)

    # Bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

    # Drone bbox centre
    drone_cx = (x1 + x2) // 2
    drone_cy = (y1 + y2) // 2
    cv2.circle(frame, (drone_cx, drone_cy), 5, (0, 0, 255), -1)

    # Offset from frame centre
    dx = drone_cx - frame_cx
    dy = drone_cy - frame_cy
    dist = math.sqrt(dx ** 2 + dy ** 2)

    # Line from frame centre to drone centre
    cv2.line(frame, (frame_cx, frame_cy), (drone_cx, drone_cy), (255, 0, 0), 1)

    # Text labels
    cv2.putText(
        frame, f"Conf: {confidence:.2f}", (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2,
    )
    cv2.putText(
        frame, f"dx:{dx:+d} dy:{dy:+d} dist:{dist:.0f}px", (x1, y2 + 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2,
    )

    return drone_cx, drone_cy, dx, dy, dist


def main():
    parser = argparse.ArgumentParser(description="Drone Detection and Tracking System")
    parser.add_argument("--model", type=str, default="best.pt",
                        help="Path to YOLO model file (default: best.pt)")
    parser.add_argument("--camera", type=int, default=None,
                        help="Camera index (auto-detect if omitted)")
    parser.add_argument("--confidence", type=float, default=CONFIDENCE_THRESHOLD,
                        help="Detection confidence threshold (default: 0.5)")
    args = parser.parse_args()

    # --- Camera setup ---
    cam_index = args.camera if args.camera is not None else select_camera()
    if cam_index is None:
        return

    # --- Load model ---
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: Model file not found: {model_path.resolve()}")
        print("Place best.pt in the same directory as this script, or use --model <path>")
        return

    print(f"Loading model: {model_path}")
    model = YOLO(str(model_path))

    # --- Open camera ---
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print(f"ERROR: Failed to open camera index {cam_index}")
        return

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera opened: {actual_w}x{actual_h}")

    frame_cx = actual_w // 2
    frame_cy = actual_h // 2

    # --- CSV logger ---
    output_dir = Path(__file__).parent
    csv_file, csv_writer = create_csv_logger(output_dir)

    # --- State machine ---
    state = SCANNING
    frames_without_detection = 0
    frame_count = 0
    last_detections = []

    print("Starting drone detection. Press 'q' to quit.")
    print("-" * 50)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to read frame from camera.")
                break

            frame_count += 1
            run_inference = (frame_count % 2 == 0)

            # --- Inference (every other frame) ---
            if run_inference:
                results = model(frame, conf=args.confidence, verbose=False)
                last_detections = []

                for result in results:
                    for box in result.boxes:
                        coords = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0])
                        last_detections.append((coords, conf))

            # --- Draw frame centre crosshair ---
            draw_crosshair(frame, frame_cx, frame_cy)

            # --- State logic ---
            if last_detections:
                frames_without_detection = 0

                if state == SCANNING:
                    state = TRACKING
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] DRONE DETECTED — switching to TRACKING")

                for coords, conf in last_detections:
                    drone_cx, drone_cy, dx, dy, dist = draw_detection(
                        frame, coords, conf, frame_cx, frame_cy,
                    )

                    # Log to CSV only on inference frames to avoid duplicates
                    if run_inference:
                        csv_writer.writerow([
                            datetime.now().isoformat(),
                            drone_cx, drone_cy,
                            dx, dy,
                            f"{dist:.1f}",
                            f"{conf:.4f}",
                        ])

                # Flush CSV so data is not lost on crash
                if run_inference:
                    csv_file.flush()
            else:
                frames_without_detection += 1
                if state == TRACKING and frames_without_detection >= LOST_THRESHOLD:
                    state = SCANNING
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] Drone lost — switching to SCANNING")

            # --- Status overlay ---
            status_colour = (0, 255, 0) if state == SCANNING else (0, 0, 255)
            cv2.putText(
                frame, f"Mode: {state}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_colour, 2,
            )

            if state == TRACKING and last_detections:
                cv2.putText(
                    frame, f"Drones: {len(last_detections)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
                )

            # --- Display ---
            cv2.imshow("Drone Detector", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        csv_file.close()
        cap.release()
        cv2.destroyAllWindows()
        print("-" * 50)
        print("Shutdown complete.")


if __name__ == "__main__":
    main()
