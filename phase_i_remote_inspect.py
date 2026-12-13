from pathlib import Path
import sys

ROOT = Path("/content/worldnav")
sys.path.insert(0, str(ROOT))
from worldnav.scripts.generate_phase_h_submission import cache_paths

cache_dir = Path("/content/drive/MyDrive/RoboWorld/cache_preds")
print("CACHE_PATHS")
for split in ("val_seen", "val_unseen", "test"):
    for path in cache_paths(cache_dir, split):
        print(path, path.is_file(), path.stat().st_size if path.is_file() else 0)
print("DRIVE_ROOT")
for path in sorted(Path("/content/drive/MyDrive/RoboWorld").iterdir()):
    if path.is_file():
        print(path.name, path.stat().st_size)
print("CACHE_ALL")
for path in sorted(cache_dir.glob("*.npz")):
    print(path.name, path.stat().st_size, "symlink", path.is_symlink(), "->", path.resolve() if path.is_symlink() else "")
