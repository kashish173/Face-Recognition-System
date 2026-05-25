"""
register.py — Phase 1: Face Registration using OpenCV LBPH.

Two modes:
  1. Webcam capture: Opens camera, detects face, prompts for name,
     captures multiple frames, crops and stores them in the LBPH model.
  2. Folder batch: Reads images from known_faces/, uses filename as name,
     extracts faces and updates the LBPH model.
"""

import cv2
import numpy as np
from pathlib import Path

from database import init_db, get_or_create_face, list_registered_names
from face_utils import detect_faces, draw_results, load_and_convert_image

KNOWN_FACES_DIR = Path(__file__).parent / "known_faces"
MODEL_PATH = Path(__file__).parent / "recognizer.yml"


def get_recognizer():
    """Load the existing LBPH model or create a new one."""
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    if MODEL_PATH.exists():
        recognizer.read(str(MODEL_PATH))
    return recognizer


def save_recognizer(recognizer):
    """Save the LBPH model to disk."""
    recognizer.write(str(MODEL_PATH))


def train_faces(recognizer, faces_data, face_id):
    """
    Train or update the recognizer with new face images.
    
    Args:
        recognizer: cv2 LBPH recognizer instance
        faces_data: List of grayscale numpy arrays (cropped faces)
        face_id: Integer ID corresponding to the person
    """
    labels = np.array([face_id] * len(faces_data), dtype=np.int32)
    
    # If the model already has data, we can update it instead of re-training from scratch
    # However, LBPH update() only works if there is already trained data.
    # To check if it's trained, we can try/except or check if the file existed.
    if MODEL_PATH.exists():
        try:
            recognizer.update(faces_data, labels)
            return
        except cv2.error:
            pass # Fall back to train if update fails
            
    recognizer.train(faces_data, labels)


def register_webcam(camera_index=0, num_captures=15):
    """
    Register a face using the webcam.

    Opens the camera, detects a face, captures multiple frames,
    crops the face, and trains the LBPH model.
    """
    init_db()

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("[ERROR] Could not open camera. Check your camera connection.")
        return

    print("\n" + "=" * 50)
    print("  FACE REGISTRATION — WEBCAM MODE (OpenCV LBPH)")
    print("=" * 50)
    print("\nInstructions:")
    print("  1. Position your face clearly in the frame")
    print("  2. Press SPACE to start capturing")
    print("  3. Press 'q' to quit without registering")
    print()

    name = input("Enter the person's name: ").strip()
    if not name:
        print("[ERROR] Name cannot be empty.")
        cap.release()
        cv2.destroyAllWindows()
        return

    print(f"\nRegistering: {name}")
    print(f"Will capture {num_captures} frames. Look at the camera and slowly turn your head.")
    print("Press SPACE when ready to start capturing...")

    face_id = get_or_create_face(name)
    capturing = False
    captured_faces = []
    capture_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read from camera.")
            break

        # Convert to grayscale for Haar Cascade and LBPH
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        locations = detect_faces(gray_frame)

        # Draw boxes
        if locations:
            display_names = ["Detected"] * len(locations)
            frame = draw_results(frame, locations, display_names)

        # Status overlay
        status_text = f"Captures: {capture_count}/{num_captures}"
        if capturing:
            cv2.putText(frame, status_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, "CAPTURING...", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        else:
            cv2.putText(frame, "Press SPACE to start", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("Register Face", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("\n[INFO] Registration cancelled.")
            break

        if key == ord(' '):
            capturing = True

        if capturing and locations:
            # Take the first detected face
            top, right, bottom, left = locations[0]
            face_roi = gray_frame[top:bottom, left:right]
            
            # Ensure ROI is valid
            if face_roi.size > 0:
                # Resize to a standard size for LBPH consistency
                face_roi = cv2.resize(face_roi, (200, 200))
                captured_faces.append(face_roi)
                capture_count += 1
                print(f"  Captured frame {capture_count}/{num_captures}")

                if capture_count >= num_captures:
                    break

            cv2.waitKey(150) # Delay between captures

    cap.release()
    cv2.destroyAllWindows()

    if captured_faces:
        recognizer = get_recognizer()
        train_faces(recognizer, captured_faces, face_id)
        save_recognizer(recognizer)
        print(f"\n[SUCCESS] Registered '{name}' with {len(captured_faces)} captures.")
        print(f"[INFO] LBPH Model saved to {MODEL_PATH.name}")
    else:
        print("\n[WARNING] No face images captured. Registration failed.")


def register_folder():
    """
    Register faces from images in the known_faces/ directory.
    """
    init_db()

    if not KNOWN_FACES_DIR.exists():
        KNOWN_FACES_DIR.mkdir(parents=True)
        print(f"[INFO] Created '{KNOWN_FACES_DIR}' directory.")
        print(f"[INFO] Place images named as the person (e.g., john_doe.jpg) and run again.")
        return

    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    image_files = [
        f for f in KNOWN_FACES_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in extensions
    ]

    if not image_files:
        print(f"[WARNING] No images found in '{KNOWN_FACES_DIR}'.")
        return

    print("\n" + "=" * 50)
    print("  FACE REGISTRATION — FOLDER MODE")
    print("=" * 50)
    
    recognizer = get_recognizer()
    registered = 0
    failed = 0

    for image_path in sorted(image_files):
        name = image_path.stem.replace("_", " ").title()
        print(f"Processing: {image_path.name} → '{name}'...", end=" ")

        gray_image, _ = load_and_convert_image(image_path)
        if gray_image is None:
            failed += 1
            continue

        locations = detect_faces(gray_image)
        if not locations:
            print("NO FACE DETECTED")
            failed += 1
            continue

        top, right, bottom, left = locations[0]
        face_roi = gray_image[top:bottom, left:right]
        
        if face_roi.size > 0:
            face_roi = cv2.resize(face_roi, (200, 200))
            face_id = get_or_create_face(name)
            
            try:
                train_faces(recognizer, [face_roi], face_id)
                registered += 1
                print("OK")
            except Exception as e:
                print(f"TRAINING FAILED: {e}")
                failed += 1
        else:
            print("INVALID CROP")
            failed += 1

    if registered > 0:
        save_recognizer(recognizer)
        print(f"[INFO] LBPH Model saved to {MODEL_PATH.name}")

    print(f"\n{'=' * 50}")
    print(f"  Results: {registered} registered, {failed} failed")
    print(f"{'=' * 50}\n")


def show_registered():
    init_db()
    names = list_registered_names()
    if not names:
        print("\n[INFO] No faces registered yet.")
        return

    print(f"\n{'=' * 50}")
    print(f"  REGISTERED FACES ({len(names)})")
    print(f"{'=' * 50}")
    for i, name in enumerate(names, 1):
        print(f"  {i}. {name}")
    print()
