"""
recognize.py — Phase 2: Live Face Recognition + Attendance Logging using OpenCV LBPH.
"""

import cv2
import csv
from datetime import date, datetime
from pathlib import Path

from database import init_db, get_all_faces, log_attendance, get_attendance
from face_utils import detect_faces, draw_results

ATTENDANCE_DIR = Path(__file__).parent / "attendance_logs"
MODEL_PATH = Path(__file__).parent / "recognizer.yml"


def export_attendance_csv(target_date=None):
    if target_date is None:
        target_date = date.today().isoformat()

    records = get_attendance(target_date)
    if not records:
        print(f"[INFO] No attendance records for {target_date}.")
        return None

    ATTENDANCE_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = ATTENDANCE_DIR / f"attendance_{target_date}.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Timestamp", "Date"])
        for name, timestamp, rec_date in records:
            writer.writerow([name, timestamp, rec_date])

    print(f"[EXPORT] Attendance exported to: {csv_path}")
    return csv_path


def start_recognition(camera_index=0, frame_skip=3, tolerance=0.6):
    """
    Start live face recognition using OpenCV LBPH.
    
    Note: The `tolerance` parameter from the old system (0.6) is mapped to an
    LBPH distance threshold (e.g., 0.6 -> ~80 distance).
    """
    init_db()

    if not MODEL_PATH.exists():
        print("\n[WARNING] No trained LBPH model found.")
        print("  Run 'python main.py register --webcam' first to train the model.")
        return

    # Load LBPH model
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_PATH))

    # Load ID -> Name mapping
    faces = get_all_faces()
    id_to_name = {face_id: name for face_id, name in faces}
    
    if not id_to_name:
        print("\n[WARNING] Database has no registered names.")
        return

    print(f"\n[INFO] Loaded LBPH model with {len(id_to_name)} registered face(s).")
    
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("[ERROR] Could not open camera.")
        return

    print("\n" + "=" * 50)
    print("  LIVE FACE RECOGNITION (OpenCV LBPH)")
    print("=" * 50)
    print("\nControls:")
    print("  q — Quit")
    print("  a — Export today's attendance to CSV")
    
    # Map old 0.6 tolerance to LBPH distance (lower is better, typically < 85 is good)
    # We'll use 100 as a base max threshold.
    lbph_threshold = 100.0 - (tolerance * 50.0) 
    print(f"\nSettings: frame_skip={frame_skip}, lbph_threshold={lbph_threshold:.1f}")
    print("Starting...\n")

    frame_count = 0
    current_locations = []
    current_names = []
    attendance_logged_today = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        if frame_count % frame_skip == 0:
            small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            gray_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)

            locations = detect_faces(gray_small)
            
            # Scale back up for drawing
            current_locations = [
                (top * 2, right * 2, bottom * 2, left * 2)
                for (top, right, bottom, left) in locations
            ]

            current_names = []
            for (top, right, bottom, left) in locations:
                face_roi = gray_small[top:bottom, left:right]
                
                if face_roi.size > 0:
                    face_roi = cv2.resize(face_roi, (200, 200))
                    
                    # Predict using LBPH
                    predicted_id, distance = recognizer.predict(face_roi)
                    
                    if distance <= lbph_threshold and predicted_id in id_to_name:
                        name = id_to_name[predicted_id]
                    else:
                        name = "Unknown"
                        
                    current_names.append(name)

                    if name != "Unknown" and name not in attendance_logged_today:
                        was_logged = log_attendance(name)
                        if was_logged:
                            attendance_logged_today.add(name)

        display_frame = draw_results(frame, current_locations, current_names)

        today_str = date.today().isoformat()
        time_str = datetime.now().strftime("%H:%M:%S")
        cv2.putText(display_frame, f"Date: {today_str}  Time: {time_str}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(display_frame, f"Faces: {len(current_locations)}  |  Logged: {len(attendance_logged_today)}",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(display_frame, "Press 'q' to quit | 'a' to export CSV",
                    (10, display_frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (150, 150, 150), 1)

        cv2.imshow("Face Recognition - Attendance System", display_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('a'):
            export_attendance_csv()
        elif key == ord('r'):
            faces = get_all_faces()
            id_to_name = {face_id: name for face_id, name in faces}
            if MODEL_PATH.exists():
                recognizer.read(str(MODEL_PATH))
            print(f"[INFO] Reloaded {len(id_to_name)} face(s) from database and model.")

    cap.release()
    cv2.destroyAllWindows()

    print(f"\n{'=' * 50}")
    print(f"  SESSION SUMMARY")
    print(f"{'=' * 50}")
    print(f"  Date: {date.today().isoformat()}")
    print(f"  Frames processed: {frame_count}")
    print(f"  Attendance logged: {len(attendance_logged_today)} person(s)")
    if attendance_logged_today:
        for name in sorted(attendance_logged_today):
            print(f"    ✓ {name}")
    print()
