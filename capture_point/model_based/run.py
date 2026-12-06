"""Open Duck Mini V6: model-based walking with BAM M5."""
if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from capture_point.model_based.run_common import run
else:
    from .run_common import run

if __name__ == "__main__":
    run()
