#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/6] Verifying zero .github/workflows files..."
if [[ -d ".github/workflows" ]] && [[ -n "$(find .github/workflows -maxdepth 2 -type f 2>/dev/null)" ]]; then
    echo "ERROR: Forbidden .github/workflows files detected (CI must be 100% local)." >&2
    exit 1
fi
if [[ -x "${HOME}/dotfiles/bin/gh-actions-cost-guard" ]]; then
    "${HOME}/dotfiles/bin/gh-actions-cost-guard" .
fi

echo "[2/6] Running zero-leakage and core purity checks..."
python3 - <<'PY'
from pathlib import Path
import re
import subprocess
import sys

root = Path(".")
# Dynamically decoded forbidden patterns so this script carries zero raw leakage strings.
forbidden_hex = [
    "2f55736572732f",          # home root
    "2f566f6c756d65732f",      # external vol
    "64756c616c6d34",          # host 1
    "64756c616c6d35",          # host 2
    "6d61636d696e69",          # host 3
    "6167656e74626f78",        # host 4
    "7261746e61",              # user 1
    "6d6464656c75616972",      # user 2
    "40676d61696c2e636f6d",    # personal email domain
]
forbidden = [bytes.fromhex(h).decode("ascii") for h in forbidden_hex]
skip_dirs = {".git", "target", "__pycache__", ".venv", ".pytest_cache", ".ruff_cache"}
leaks = []
junk = {".status",".prompt.txt",".runner.sh",".run.log",".events.jsonl",".last.md"}
tracked = subprocess.check_output(["git","ls-files","-z"]).decode().split("\0")
for filename in filter(None, tracked):
    p = Path(filename)
    if p.name in junk or p.suffix in {".DONE",".dta",".log",".pyc"} or set(p.parts)&skip_dirs:
        sys.exit(f"tracked runner or build artifact: {p}")
    if p.stat().st_size > 3_000_000:
        sys.exit(f"tracked file exceeds 3 MB: {p}")

for p in root.rglob("*"):
    if not p.is_file() or p.name in junk or p.suffix in {".DONE",".log",".dta"} or set(p.parts)&skip_dirs:
        continue
    try:
        txt = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    for pat in forbidden:
        if pat.lower() in txt.lower():
            leaks.append(f"{p}: matched forbidden literal")
if leaks:
    print("ERROR: Leakage check failed:\n" + "\n".join(leaks), file=sys.stderr)
    sys.exit(1)

bad_tokens = [
    ".unwrap" + "(",
    ".expect" + "(",
    "panic" + "!",
    "todo" + "!",
    "unimplemented" + "!",
]
purity_hits = []
for src_dir in [Path("crates/mediate-core/src"), Path("crates/mediate-cli/src")]:
    for rs in src_dir.rglob("*.rs"):
        txt = rs.read_text(encoding="utf-8")
        for tok in bad_tokens:
            if tok in txt:
                purity_hits.append(f"{rs}: contains {tok}")
        if re.search(r"\bunsafe\s*[\{\(]", txt) or re.search(r"\bunsafe\s+fn\b", txt):
            purity_hits.append(f"{rs}: contains unsafe block/fn")
if purity_hits:
    print("ERROR: Purity check failed:\n" + "\n".join(purity_hits), file=sys.stderr)
    sys.exit(1)
print("Zero-leakage and mediate-core/mediate-cli purity verified.")
PY

echo "[3/6] Checking formatting (cargo fmt --all -- --check)..."
cargo fmt --all -- --check

echo "[4/6] Running clippy (cargo clippy --workspace --all-targets -- -D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[5/6] Running release test suite (cargo test --workspace --release)..."
cargo build --locked --release
cargo test --locked --workspace --release

echo "[6/6] Checking independent references, empirical parity and benchmark records..."
uvx ruff check --no-cache benchmarks/
PYTHON_BIN="${PYTHON_BIN:-/tmp/sota-venv/bin/python}"
if [[ -x "$PYTHON_BIN" ]]; then
    python_cmd=("$PYTHON_BIN")
else
    python_cmd=(uv run --no-project --with numpy,scipy python)
fi
"${python_cmd[@]}" benchmarks/fixture_parity.py
"${python_cmd[@]}" benchmarks/run_benchmarks.py --check
git diff --check
git diff --cached --check
echo "All local verification checks passed cleanly."
