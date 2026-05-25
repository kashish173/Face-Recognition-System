# Face Recognition Attendance System

A two-phase face recognition system: **Registration** (enroll faces) and **Recognition** (live camera attendance logging), built with Python, OpenCV, `face_recognition`, and SQLite.

## Prerequisites

- **Python 3.9+**
- **CMake** — Required by dlib (used internally by `face_recognition`)
- **C++ Compiler** — Visual Studio Build Tools on Windows, or `gcc`/`g++` on Linux/macOS

### Windows Setup (dlib)

The `face_recognition` library depends on `dlib`, which must be compiled from source. Install the prerequisites:

1. Install [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (select "Desktop development with C++")
2. Install [CMake](https://cmake.org/download/) and ensure it's in your PATH
3. Then install the Python dependencies (see below)

Alternatively, search for a pre-built `dlib` wheel for your Python version:
```bash
pip install dlib-<version>-cp<python_version>-win_amd64.whl
```

### Linux / macOS

```bash
# Ubuntu/Debian
sudo apt-get install build-essential cmake python3-dev

# macOS
brew install cmake
```

## Installation

```bash
# Clone or navigate to the project directory
cd "Face Recognition Attendance System"

# (Recommended) Create a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Register Faces

**Via Webcam** — capture your face live:
```bash
python main.py register --webcam
```
- Position your face in the camera frame
- Press `SPACE` to start capturing (takes 5 frames at different angles)
- The system averages the encodings for better accuracy

**Via Image Folder** — batch register from photos:
```bash
python main.py register --folder
```
- Place images in the `known_faces/` directory
- Name each file as the person: `john_doe.jpg`, `jane_smith.png`
- Underscores are converted to spaces, names are title-cased

**List Registered Faces:**
```bash
python main.py register --list
```

### 2. Live Recognition

```bash
python main.py recognize
```

| Key | Action |
|-----|--------|
| `q` | Quit recognition |
| `a` | Export today's attendance to CSV |
| `r` | Reload faces from database (if new faces were registered) |

**Options:**
```bash
python main.py recognize --camera 1          # Use camera index 1
python main.py recognize --skip 5            # Process every 5th frame
python main.py recognize --tolerance 0.5     # Stricter matching
```

### 3. View / Export Attendance

```bash
python main.py attendance                     # View today's attendance
python main.py attendance --date 2025-01-15   # View a specific date
python main.py attendance --export            # Export to CSV
python main.py attendance --date 2025-01-15 --export
```

CSV files are saved to `attendance_logs/attendance_YYYY-MM-DD.csv`.

## Project Structure

```
Face Recognition Attendance System/
├── main.py               # CLI entry point (argparse)
├── database.py           # SQLite setup & queries (faces + attendance)
├── face_utils.py         # Detection, encoding, comparison helpers
├── register.py           # Phase 1: Face registration (webcam / folder)
├── recognize.py          # Phase 2: Live recognition + attendance
├── requirements.txt      # Python dependencies
├── known_faces/          # Place images here for batch registration
├── attendance_logs/      # Auto-generated CSV exports
├── attendance.db         # SQLite database (auto-created)
└── README.md             # This file
```

## How It Works

1. **Registration**: Face images → HOG detection → 128-dimensional embedding → stored as BLOB in SQLite
2. **Recognition**: Live camera → detect faces each frame → encode → compare via Euclidean distance (threshold: 0.6) → draw bounding boxes → log attendance

### Performance Notes

- Frames are scaled to 50% for faster processing
- Only every Nth frame is processed (default: 3)
- Results are cached and drawn on intermediate frames for smooth display

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `dlib` won't install | Install Visual Studio Build Tools + CMake (Windows) |
| Camera not opening | Try `--camera 1` or check device connections |
| Low recognition accuracy | Register more frames, or lower `--tolerance` to 0.5 |
| Slow performance | Increase `--skip` value (e.g., `--skip 5`) |
| `ModuleNotFoundError` | Activate your virtual environment and run `pip install -r requirements.txt` |

## License

This project is provided as-is for educational purposes.
