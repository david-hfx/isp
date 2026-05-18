"""Compatibility wrapper for examples.compare_metrics."""

try:
    from .compare_metrics import main
except ImportError:
    from compare_metrics import main


if __name__ == "__main__":
    main()
