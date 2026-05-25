"""
main.py — CLI entry point for the Face Recognition Attendance System.

Usage:
    python main.py register --webcam          # Register via webcam
    python main.py register --folder          # Register from known_faces/
    python main.py register --list            # List registered faces
    python main.py recognize                  # Start live recognition
    python main.py attendance                 # View today's attendance
    python main.py attendance --date DATE     # View attendance for a specific date
    python main.py attendance --export        # Export today's attendance to CSV
"""

import argparse
import sys
from datetime import date

from database import init_db, get_attendance
from register import register_webcam, register_folder, show_registered
from recognize import start_recognition, export_attendance_csv


def cmd_register(args):
    """Handle the 'register' subcommand."""
    if args.list:
        show_registered()
    elif args.folder:
        register_folder()
    else:
        # Default to webcam
        register_webcam(camera_index=args.camera)


def cmd_recognize(args):
    """Handle the 'recognize' subcommand."""
    start_recognition(
        camera_index=args.camera,
        frame_skip=args.skip,
        tolerance=args.tolerance
    )


def cmd_attendance(args):
    """Handle the 'attendance' subcommand."""
    target_date = args.date if args.date else date.today().isoformat()

    if args.export:
        export_attendance_csv(target_date)
        return

    records = get_attendance(target_date)

    if not records:
        print(f"\nNo attendance records for {target_date}.")
        return

    print(f"\n{'=' * 55}")
    print(f"  ATTENDANCE LOG — {target_date}")
    print(f"{'=' * 55}")
    print(f"  {'#':<5} {'Name':<25} {'Time':<25}")
    print(f"  {'-'*4} {'-'*24} {'-'*24}")

    for i, (name, timestamp, rec_date) in enumerate(records, 1):
        print(f"  {i:<5} {name:<25} {timestamp:<25}")

    print(f"\n  Total: {len(records)} record(s)")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Face Recognition Attendance System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py register --webcam          Register a face via webcam
  python main.py register --folder          Register faces from known_faces/
  python main.py register --list            List all registered faces
  python main.py recognize                  Start live recognition
  python main.py attendance                 View today's attendance
  python main.py attendance --date 2025-01-15 --export
                                            Export attendance for a specific date
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # --- Register subcommand ---
    register_parser = subparsers.add_parser(
        "register",
        help="Register faces for recognition"
    )
    register_group = register_parser.add_mutually_exclusive_group()
    register_group.add_argument(
        "--webcam", action="store_true", default=True,
        help="Register via webcam capture (default)"
    )
    register_group.add_argument(
        "--folder", action="store_true",
        help="Register from images in known_faces/ directory"
    )
    register_group.add_argument(
        "--list", action="store_true",
        help="List all registered faces"
    )
    register_parser.add_argument(
        "--camera", type=int, default=0,
        help="Camera device index (default: 0)"
    )

    # --- Recognize subcommand ---
    recognize_parser = subparsers.add_parser(
        "recognize",
        help="Start live face recognition and attendance logging"
    )
    recognize_parser.add_argument(
        "--camera", type=int, default=0,
        help="Camera device index (default: 0)"
    )
    recognize_parser.add_argument(
        "--skip", type=int, default=3,
        help="Process every Nth frame for performance (default: 3)"
    )
    recognize_parser.add_argument(
        "--tolerance", type=float, default=0.6,
        help="Face match tolerance — lower is stricter (default: 0.6)"
    )

    # --- Attendance subcommand ---
    attendance_parser = subparsers.add_parser(
        "attendance",
        help="View or export attendance records"
    )
    attendance_parser.add_argument(
        "--date",
        help="Date to query (YYYY-MM-DD format, default: today)"
    )
    attendance_parser.add_argument(
        "--export", action="store_true",
        help="Export attendance to CSV file"
    )

    # Parse arguments
    args = parser.parse_args()

    # Initialize database
    init_db()

    # Route to appropriate command
    if args.command == "register":
        cmd_register(args)
    elif args.command == "recognize":
        cmd_recognize(args)
    elif args.command == "attendance":
        cmd_attendance(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
