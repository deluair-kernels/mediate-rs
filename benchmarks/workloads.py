"""Project the checked-in observations onto a common, lossless CSV schema."""

import csv
import gzip
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def project(name, dest):
    with dest.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["t", "m", "y"])
        if name in ("sipp", "binary"):
            with (DATA / "sipp1991_401k.csv").open() as f:
                for r in csv.DictReader(f):
                    if name == "binary":
                        writer.writerow([r["e401"], r["pira"], r["hown"]])
                    else:
                        writer.writerow(
                            [
                                r["e401"],
                                float(r["inc"]) / 10000,
                                float(r["net_tfa"]) / 10000,
                            ]
                        )
        elif name == "industry":
            with gzip.open(DATA / "ff49_daily_2000_2026.csv.gz", "rt") as f:
                rows = list(csv.reader(f))[1:]
            for col in list(zip(*rows, strict=True))[1:]:
                for prev, m, y in zip(col, col[1:], col[2:]):
                    writer.writerow([int(float(prev) < 0), m, y])
        else:
            raise ValueError(name)
