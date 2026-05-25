"""
face_utils.py — Face detection and drawing utilities using pure OpenCV.

Uses Haar Cascades for face detection.
"""

import cv2


# Load OpenCV's pre-trained Haar Cascade for face detection
HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)


def detect_faces(image):
    """
    Detect face locations in an image using OpenCV Haar Cascades.

    Args:
        image: Grayscale or BGR image (numpy array).

    Returns:
        List of face location tuples in (top, right, bottom, left) format
        to maintain compatibility with the previous API.
    """
    # Convert to grayscale if not already
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Detect faces
    # scaleFactor=1.1, minNeighbors=5, minSize=(30, 30) are standard good defaults
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    locations = []
    for (x, y, w, h) in faces:
        # Convert from (x, y, w, h) to (top, right, bottom, left)
        top = y
        right = x + w
        bottom = y + h
        left = x
        locations.append((top, right, bottom, left))

    return locations


def draw_results(frame, locations, names):
    """
    Draw bounding boxes and name labels on the frame.

    - Recognized faces: green box + name
    - Unknown faces: red box + "Unknown"

    Args:
        frame: BGR image (OpenCV format).
        locations: List of (top, right, bottom, left) face locations.
        names: List of name strings corresponding to each location.

    Returns:
        Frame with annotations drawn.
    """
    for (top, right, bottom, left), name in zip(locations, names):
        # Choose color: green for recognized, red for unknown
        if name == "Unknown":
            color = (0, 0, 255)  # Red (BGR)
        else:
            color = (0, 200, 0)  # Green (BGR)

        # Draw bounding box
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

        # Draw label background
        label_height = 25
        cv2.rectangle(
            frame,
            (left, bottom),
            (right, bottom + label_height),
            color,
            cv2.FILLED
        )

        # Draw name text
        cv2.putText(
            frame,
            name,
            (left + 6, bottom + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),  # White text
            1,
            cv2.LINE_AA
        )

    return frame


def load_and_convert_image(image_path):
    """
    Load an image from file and return both grayscale and BGR versions.

    Args:
        image_path: Path to the image file.

    Returns:
        (gray_image, bgr_image) tuple, or (None, None) if loading fails.
    """
    bgr_image = cv2.imread(str(image_path))
    if bgr_image is None:
        print(f"[ERROR] Could not load image: {image_path}")
        return None, None

    gray_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    return gray_image, bgr_image
