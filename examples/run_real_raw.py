"""Compatibility wrapper for examples.real_raw."""

try:
    from .real_raw import main
except ImportError:
    from real_raw import main


if __name__ == "__main__":
    main()
