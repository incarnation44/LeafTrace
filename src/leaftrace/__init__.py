__version__ = "0.1.0"
DISCLAIMER_CODE = "NON_DIAGNOSTIC_V1"


def main() -> None:
    """Print package version and non-diagnostic scope code."""
    print(f"LeafTrace {__version__} ({DISCLAIMER_CODE})")
