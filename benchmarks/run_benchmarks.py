#!/usr/bin/env python3
"""Same-host process and in-process timings for the two linear equations."""

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime

import numpy
from workloads import DATA, ROOT, project

BENCH = ROOT / "benchmarks"
FILE = BENCH / "results.json"
KEYS = ["TE", "PNDE", "TNIE", "SE_TE", "SE_PNDE", "SE_TNIE"]
ENGINES = ["Rust", "Clang", "Python", "R", "Stata"]
CASES = ["sipp", "binary", "industry"]
STATA = os.getenv("STATA", "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se")
R = os.getenv("RSCRIPT", "Rscript")
FLAGS = ["-O3", "-mcpu=native"]
BIN = ROOT / "target/release/mediate"
for var in [
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
]:
    os.environ[var] = "1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {p.name: sha(p) for p in sorted(DATA.glob("*.csv*"))}


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def measure(engine, tmp):
    cmd = {
        "Rust": [tmp / "mediate", "linear", "--input", "input.csv"],
        "Clang": [tmp / "bench_c"],
        "Python": [sys.executable, BENCH / "bench_python.py"],
        "R": [R, "--vanilla", BENCH / "bench.R"],
        "Stata": [STATA, "-b", "do", BENCH / "bench_stata.do"],
    }[engine]
    receipt = tmp / "stata.txt"
    receipt.unlink(missing_ok=True)
    start = time.perf_counter_ns()
    out = subprocess.check_output(cmd, cwd=tmp, text=True)
    wall = (time.perf_counter_ns() - start) / 1e6
    version = None
    if engine == "Rust":
        d = json.loads(out)
        compute = d["compute_ms"]
        vals = [d[k] for k in KEYS]
    else:
        if engine == "Stata":
            if not receipt.exists():
                raise RuntimeError((tmp / "bench_stata.log").read_text()[-400:])
            out, v, se = receipt.read_text().splitlines()
            if se != "1":
                raise ValueError("expected Stata SE")
            version = f"StataNow {v} SE"
        compute, *vals = map(float, out.split())
    return compute, wall, dict(zip(KEYS, vals, strict=True)), version


def diff(a, b):
    return {k: abs(a[k] - b[k]) for k in KEYS}


def tables(d):
    rows = [
        "| Sample | Rows | TE | PNDE | TNIE | SE of TE | SE of PNDE | SE of TNIE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in CASES:
        case = d["cases"][name]
        v = case["engines"]["Rust"]["values"]
        rows.append(
            f"| {name} | {case['n']:,} | "
            + " | ".join(f"{v[k]:.10g}" for k in KEYS)
            + " |"
        )
    rows.extend(
        [
            "",
            "### Seven-run medians",
            "",
            "Ratios divide each engine’s median by Rust’s median. Errors are the largest absolute differences from Rust across the three estimates or the three standard errors.",
            "",
            "| Sample | Engine | Compute ms | Wall ms | Compute ratio | Wall ratio | Max effect error | Max SE error |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in CASES:
        engines = d["cases"][name]["engines"]
        for k, e in engines.items():
            c = e["median_compute_ms"]
            w = e["median_wall_ms"]
            rc = c / engines["Rust"]["median_compute_ms"]
            rw = w / engines["Rust"]["median_wall_ms"]
            errors = e["abs_diff"]
            x = max(errors[key] for key in KEYS[:3])
            y = max(errors[key] for key in KEYS[3:])
            rows.append(
                f"| {name} | {k} | {c:.6f} | {w:.6f} | {rc:.3f}× | {rw:.3f}× | {x:.3g} | {y:.3g} |"
            )
    rows.extend(
        [
            "",
            "### Native kernel cross-check",
            "",
            "A separate 31-round comparison on the industry panel alternates which executable starts first. It uses the same input, compiler flags and timers. These medians are separate from the five-engine comparison.",
            "",
            "| Engine | Compute ms | Wall ms | Max absolute error |",
            "|---|---:|---:|---:|",
        ]
    )
    for k, e in d["paired_industry"]["engines"].items():
        rows.append(
            f"| {k} | {e['median_compute_ms']:.6f} | {e['median_wall_ms']:.6f} | {max(e['abs_diff'].values()):.3g} |"
        )
    return "\n".join(rows)


def general(tmp):
    cmd = [
        tmp / "mediate",
        "single",
        "--input",
        "input.csv",
        "--options",
        '{"vce":"hc0"}',
    ]
    result = json.loads(subprocess.check_output(cmd, cwd=tmp, text=True))
    vals = {r["name"]: r for r in result["effects"]}
    return {
        k: vals[k.removeprefix("SE_")][
            "std_error" if k.startswith("SE_") else "estimate"
        ]
        for k in KEYS
    }


def validate(d, tmp):
    if d["sha256"] != sources() or set(d["cases"]) != set(CASES):
        raise ValueError("unexpected data")
    for name, c in d["cases"].items():
        src = tmp / "input.csv"
        project(name, src)
        if sha(src) != c["sha256"] or c["n"] != src.read_bytes().count(b"\n") - 1:
            raise ValueError(name)
        live = measure("Rust", tmp)[2]
        baseline = c["engines"]["Rust"]["values"]
        for label, observed in [
            ("Rust", live),
            ("general", general(tmp)),
            ("NumPy", measure("Python", tmp)[2]),
        ]:
            errors = diff(observed, baseline)
            if not all(x <= 1e-10 for x in errors.values()):
                raise ValueError((name, label, errors))
        if set(c["engines"]) != set(ENGINES):
            raise ValueError("missing engine")
        verify_engines(c["engines"], baseline, 7)
    native = d["paired_industry"]["engines"]
    if set(native) != {"Rust", "Clang"}:
        raise ValueError("missing native measurements")
    verify_engines(native, d["cases"]["industry"]["engines"]["Rust"]["values"], 31)


def verify_engines(engines, baseline, count):
    for engine, e in engines.items():
        for key in ["compute_ms", "wall_ms"]:
            v = e[key]
            if (
                len(v) != count
                or not all(math.isfinite(x) and x > 0 for x in v)
                or statistics.median(v) != e["median_" + key]
            ):
                raise ValueError((engine, key))
        errors = diff(e["values"], baseline)
        if errors != e["abs_diff"] or not all(x <= 1e-10 for x in errors.values()):
            raise ValueError((engine, errors))


def paired(d, tmp):
    project("industry", tmp / "input.csv")
    ref = d["cases"]["industry"]["engines"]["Rust"]["values"]
    engines = {k: {"compute_ms": [], "wall_ms": []} for k in ["Rust", "Clang"]}
    for i in range(31):
        for k in engines if i % 2 == 0 else reversed(engines):
            ms, wall, vals, _ = measure(k, tmp)
            e = engines[k]
            if e.setdefault("values", vals) != vals:
                raise ValueError(k)
            e["compute_ms"].append(ms)
            e["wall_ms"].append(wall)
    for e in engines.values():
        e.update(
            median_compute_ms=statistics.median(e["compute_ms"]),
            median_wall_ms=statistics.median(e["wall_ms"]),
            abs_diff=diff(e["values"], ref),
        )
    d["paired_industry"] = {
        "measured_utc": datetime.now(UTC).isoformat(),
        "engines": engines,
    }


def build_native(tmp):
    subprocess.run(
        ["cargo", "build", "--locked", "--release"],
        cwd=ROOT,
        env=dict(os.environ, RUSTFLAGS="-C target-cpu=native"),
        check=True,
    )
    shutil.copy2(BIN, tmp / "mediate")
    subprocess.run(
        ["clang", *FLAGS, BENCH / "bench.c", "-o", tmp / "bench_c"], check=True
    )


def run(tmp):
    build_native(tmp)
    versions = {
        "Rust": command("rustc", "-V"),
        "Clang": command("clang", "--version").splitlines()[0],
        "Python": platform.python_version() + " NumPy " + numpy.__version__,
        "R": command(
            R,
            "--vanilla",
            "-e",
            'cat(R.version.string,"data.table",as.character(packageVersion("data.table")))',
        ),
    }
    d = {
        "started_utc": datetime.now(UTC).isoformat(),
        "host": {
            "cpu": command("sysctl", "-n", "machdep.cpu.brand_string"),
            "logical_cpus": os.cpu_count(),
            "memory_bytes": int(command("sysctl", "-n", "hw.memsize")),
            "os": command("sw_vers", "-productVersion"),
            "arch": platform.machine(),
        },
        "versions": versions,
        "protocol": "7 rotating launches per engine, medians in ms, compute excludes CSV and startup. Wall includes process launch, CSV, estimation and output. Common CSV projection excluded.",
        "model": "OLS M ~ T, Y ~ T*M. TE, PNDE and TNIE, stacked HC0. Stata mediate default robust.",
        "threads": "Single-thread kernels, BLAS limits 1. Rust plain CSV up to 8 parser threads over 512 KiB, R fread nThread=8. C and Python serial readers. Stata SE.",
        "workload_sources": {
            "sipp": "e401,inc/10000,net_tfa/10000",
            "binary": "e401,pira,hown",
            "industry": "per industry, lag<0, current, lead",
        },
        "clang_flags": FLAGS,
        "rust_flags": "release -C target-cpu=native",
        "sha256": sources(),
        "cases": {},
    }
    for name in CASES:
        src = tmp / "input.csv"
        project(name, src)
        engines = {k: {"compute_ms": [], "wall_ms": []} for k in ENGINES}
        for i in range(7):
            for k in ENGINES[i % 5 :] + ENGINES[: i % 5]:
                ms, wall, vals, v = measure(k, tmp)
                if v:
                    versions[k] = v
                e = engines[k]
                if e.setdefault("values", vals) != vals:
                    raise ValueError(f"nonrepeatable {k} {name}")
                e["compute_ms"].append(ms)
                e["wall_ms"].append(wall)
            print(name, i + 1, flush=True)
        for k, e in engines.items():
            e.update(
                median_compute_ms=statistics.median(e["compute_ms"]),
                median_wall_ms=statistics.median(e["wall_ms"]),
                abs_diff=diff(e["values"], engines["Rust"]["values"]),
            )
            print(
                k,
                e["median_compute_ms"],
                e["median_wall_ms"],
                max(e["abs_diff"].values()),
                flush=True,
            )
        d["cases"][name] = {
            "n": src.read_bytes().count(b"\n") - 1,
            "sha256": sha(src),
            "engines": engines,
        }
    paired(d, tmp)
    d["finished_utc"] = datetime.now(UTC).isoformat()
    return d


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=FILE)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        if args.check:
            shutil.copy2(BIN, tmp / "mediate")
            data = json.loads(args.out.read_text())
        else:
            data = run(tmp)
        validate(data, tmp)
        if args.check and tables(data) not in (ROOT / "README.md").read_text():
            raise ValueError("README benchmark tables are stale")
        if not args.check:
            args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
