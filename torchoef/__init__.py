from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .oef import OneEuroFilter, OneEuroFilterModule

try:
    __version__ = version("torchoef")
except PackageNotFoundError:
    _version_file = Path(__file__).resolve().parent.parent / "VERSION"
    __version__ = _version_file.read_text(encoding="utf-8").strip() if _version_file.is_file() else "0.0.0+unknown"

__all__ = ["OneEuroFilter", "OneEuroFilterModule", "__version__"]
