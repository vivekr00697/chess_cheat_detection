"""One-time setup: create the folder structure, move files, write config files."""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent

for d in ["src", "data/raw", "data/processed", "reports/figures", "experiments", "docs"]:
    (ROOT / d).mkdir(parents=True, exist_ok=True)

def move(pattern, dest):
    for f in ROOT.glob(pattern):
        if f.is_file() and f.name != "setup_project.py":
            shutil.move(str(f), str(ROOT / dest / f.name))
            print("moved", f.name, "->", dest)

move("*.pgn", "data/raw")
move("*.csv", "data/processed")
move("usernames.txt", "data/processed")
move("flagged.txt", "data/processed")
move("clean.txt", "data/processed")
move("step*.py", "experiments")

(ROOT / "requirements.txt").write_text(
    "chess\nrequests\npandas\nscikit-learn\nmatplotlib\n", encoding="utf-8")

(ROOT / ".gitignore").write_text(
    "data/raw/\n*.pgn\n*.zst\nstockfish*/\n__pycache__/\n"
    "data/processed/features_raw.csv\n"
    "data/processed/features_labeled.csv\n"
    "data/processed/features_labeled_v2.csv\n"
    "data/processed/features_flagged_file.csv\n"
    "data/processed/label_cache.csv\n"
    "data/processed/usernames.txt\n"
    "data/processed/flagged.txt\n"
    "data/processed/clean.txt\n", encoding="utf-8")

print("\nDone. Folder structure ready.")