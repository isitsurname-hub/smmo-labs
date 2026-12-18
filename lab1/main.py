"""Compatibility entry point for the existing lab1 commands."""
from pathlib import Path
from runpy import run_path
import sys

if __name__ == "__main__":
    source_dir = Path(__file__).resolve().parent / "src"
    sys.path.insert(0, str(source_dir))
    run_path(str(source_dir / "main.py"), run_name="__main__")
