import csv
import os
import pathlib
import sys

# Fixed PDF creation date, so rerunning a script reproduces its figure byte for byte.
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA, FIGS = ROOT / "data", ROOT / "figures"
DATA.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)


def write_csv(name, header, rows):
    path = DATA / name
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")
    return path
