"""Open Duck Mini V2: gravity_wrench_compensation."""
if __package__ in (None, ""):
    # Direct script: put the repository root on the import path.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from capture_point.model_based.run_common import run
else:
    from .run_common import run

if __name__ == "__main__":
    run("gravity_wrench_compensation")
