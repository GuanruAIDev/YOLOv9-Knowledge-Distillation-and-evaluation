"""Paths to the vendored yolov9/ tree and release weights.

Upstream uses top-level package names (models, utils), so yolov9/ has to be
at the front of sys.path. Keep all path handling in this file.
"""
import importlib.util
import subprocess
import sys
import urllib.request
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
YOLOV9_DIR = REPO_ROOT / "yolov9"
YOLOV9_COMMIT = "5b1ea9a8b3f0ffe4fe0e203ec6232d788bb3fcff"  # upstream main, 2024-06-10
WEIGHTS_DIR = REPO_ROOT / "weights"
RELEASE_URL = "https://github.com/WongKinYiu/yolov9/releases/download/v0.1/"
RELEASE_ASSETS = {
    # training checkpoints (PGI: DualDDetect with the auxiliary branch, train with train_dual.py)
    "yolov9-s.pt", "yolov9-m.pt", "yolov9-c.pt", "yolov9-e.pt",
    # deploy checkpoints (auxiliary branch removed, same architecture as gelan-*)
    "yolov9-t-converted.pt", "yolov9-s-converted.pt", "yolov9-m-converted.pt", "yolov9-c-converted.pt",
    "yolov9-e-converted.pt",
    # GELAN (single DDetect head, train with train.py)
    "gelan-s.pt", "gelan-m.pt", "gelan-c.pt", "gelan-e.pt",
}

_val_modules = {}


def ensure_importable() -> None:
    if not (YOLOV9_DIR / "models" / "yolo.py").is_file():
        raise ImportError(f"Official YOLOv9 code not found at {YOLOV9_DIR}. It is checked in next to kd/; "
                          "see patches/README.md.")
    path = str(YOLOV9_DIR)
    if sys.path[:1] != [path]:
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)
    for name in ("models", "utils"):
        mod = sys.modules.get(name)
        origin = getattr(mod, "__file__", None) or ""
        if mod is not None and not origin.startswith(path):
            raise ImportError(f"a different top-level module {name!r} ({origin or mod}) was imported before kd; "
                              "the official YOLOv9 code needs that name. Import kd first.")
    # upstream deprecation noise on torch 2.5 / setuptools
    warnings.filterwarnings("ignore", message=r".*torch\.meshgrid.*indexing", category=UserWarning)
    warnings.filterwarnings("ignore", message=r".*weights_only=False.*", category=FutureWarning)
    warnings.filterwarnings("ignore", message=r".*torch\.cuda\.amp\..*is deprecated", category=FutureWarning)
    warnings.filterwarnings("ignore", message=r".*pkg_resources is deprecated.*", category=UserWarning)


def official_val(dual: bool = False):
    """val.py (single head) or val_dual.py (PGI dual head), loaded by path."""
    name = "val_dual" if dual else "val"
    if name not in _val_modules:
        spec = importlib.util.spec_from_file_location(f"yolov9_official_{name}", YOLOV9_DIR / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _val_modules[name] = module
    return _val_modules[name]


def download_release(name: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {RELEASE_URL + name} -> {dest}")
    urllib.request.urlretrieve(RELEASE_URL + name, tmp)
    tmp.rename(dest)
    return dest


def resolve_weight(value, default_name: str):
    """True -> weights/<default_name>. Release asset names are downloaded if missing."""
    if value in (None, False, "", "none", "null"):
        return None
    path = WEIGHTS_DIR / default_name if value is True else Path(str(value))
    if not path.is_absolute():
        path = (WEIGHTS_DIR / path) if path.parent == Path(".") and path.name in RELEASE_ASSETS else REPO_ROOT / path
    if not path.is_file():
        if path.name in RELEASE_ASSETS:
            download_release(path.name, path)
        else:
            raise FileNotFoundError(f"checkpoint not found: {path}")
    return path


def git_info() -> dict:
    def _git(*args):
        try:
            return subprocess.run(
                ["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, timeout=10, check=True
            ).stdout.strip()
        except Exception:
            return None

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "commit": commit or "unknown",
        "dirty": bool(status) if status is not None else None,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "yolov9_commit": YOLOV9_COMMIT,
    }
