#!/usr/bin/env python3
"""Parity and performance benchmark runner for mediate-rs.

Compares the compiled release `mediate` binary against independent Python (NumPy/SciPy)
references across single-mediator (Linear x Linear, Logit x Linear, Weibull PH x Linear),
VanderWeele 4-way decomposition (`med4way`), Imai-Keele-Tingley sensitivity (`medsens`),
and Stata-19 sequential dual-mediator pathways (`mediate multiple`), writing
`benchmarks/results.json` unless `--check` or `--out <path>` is passed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from generate_data import (
    generate_linear_fixture,
    generate_logit_linear_fixture,
    generate_sequential_dual_fixture,
    generate_weibull_fixture,
)
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "mediate"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -35.0, 35.0)
    return np.where(x_c >= 0.0, 1.0 / (1.0 + np.exp(-x_c)), np.exp(x_c) / (1.0 + np.exp(x_c)))


def _gh31_probabilists() -> tuple[np.ndarray, np.ndarray]:
    """31-point probabilists' Gauss-Hermite nodes and normalized weights via symmetric tridiagonal eigensolver."""
    n = 31
    off = np.sqrt(np.arange(1, n, dtype=np.float64))
    mat = np.diag(off, 1) + np.diag(off, -1)
    vals, vecs = np.linalg.eigh(mat)
    weights = vecs[0, :] ** 2
    weights /= np.sum(weights)
    return vals, weights


def python_ref_linear_suite(payload: dict) -> dict:
    """Independent NumPy reference for Linear x Linear mediation + med4way + medsens."""
    d = payload["data"]
    y = np.asarray(d["y"], dtype=np.float64)
    m = np.asarray(d["m"], dtype=np.float64)
    t = np.asarray(d["t"], dtype=np.float64)
    x = np.asarray(d["x"], dtype=np.float64)
    n = len(y)
    m_star = float(payload["options"]["m_control"])

    dm = np.column_stack([np.ones(n), t, x])
    alpha, *_ = np.linalg.lstsq(dm, m, rcond=None)
    rm = m - dm @ alpha
    sig_m2 = float(np.dot(rm, rm) / (n - dm.shape[1]))

    dy = np.column_stack([np.ones(n), t, m, t * m, x])
    beta, *_ = np.linalg.lstsq(dy, y, rcond=None)
    ry = y - dy @ beta
    sig_y2 = float(np.dot(ry, ry) / (n - dy.shape[1]))

    x_bar = np.mean(x, axis=0)
    m0 = alpha[0] + float(np.dot(alpha[2:], x_bar))
    cde = beta[1] + beta[3] * m_star
    int_ref = beta[3] * (m0 - m_star)
    int_med = beta[3] * alpha[1]
    pie = beta[2] * alpha[1]
    te = cde + int_ref + int_med + pie

    # medsens critical rho*
    b2_avg = beta[2] + 0.5 * beta[3]
    c = (b2_avg * np.sqrt(sig_m2)) / np.sqrt(sig_y2)
    rho_crit = float(c / np.sqrt(1.0 + c * c))

    return {
        "te": float(te),
        "pnde": float(cde + int_ref),
        "pnie": float(pie),
        "tnie": float(pie + int_med),
        "cde": float(cde),
        "int_ref": float(int_ref),
        "int_med": float(int_med),
        "pie": float(pie),
        "rho_critical": rho_crit,
    }


def python_ref_sequential_dual(payload: dict) -> dict:
    """Independent NumPy reference for Stata-19 sequential dual-mediator pathway."""
    d = payload["data"]
    y = np.asarray(d["y"], dtype=np.float64)
    m1 = np.asarray(d["m1"], dtype=np.float64)
    m2 = np.asarray(d["m2"], dtype=np.float64)
    t = np.asarray(d["t"], dtype=np.float64)
    x = np.asarray(d["x"], dtype=np.float64)
    n = len(y)

    dm1 = np.column_stack([np.ones(n), t, x])
    a1, *_ = np.linalg.lstsq(dm1, m1, rcond=None)
    dm2 = np.column_stack([np.ones(n), t, m1, x])
    a2, *_ = np.linalg.lstsq(dm2, m2, rcond=None)
    dy = np.column_stack([np.ones(n), t, m1, m2, x])
    b, *_ = np.linalg.lstsq(dy, y, rcond=None)

    pde = b[1]
    nie_m1_dir = a1[1] * b[2]
    nie_m1_seq_m2 = a1[1] * a2[2] * b[3]
    nie_m2_dir = a2[1] * b[3]
    te = pde + nie_m1_dir + nie_m1_seq_m2 + nie_m2_dir
    return {
        "TE": float(te),
        "PDE": float(pde),
        "NIE_M1_direct": float(nie_m1_dir),
        "NIE_M1_seq_M2": float(nie_m1_seq_m2),
        "NIE_M2_direct": float(nie_m2_dir),
    }


def python_ref_logit_linear(payload: dict) -> dict:
    """Independent NumPy/SciPy reference for Logit outcome x Linear mediator (GH31 + IF VCE)."""
    d = payload["data"]
    y = np.asarray(d["y"], dtype=np.float64)
    m = np.asarray(d["m"], dtype=np.float64)
    t = np.asarray(d["t"], dtype=np.float64)
    x = np.asarray(d["x"], dtype=np.float64)
    n = len(y)
    p_x = x.shape[1]

    # 1. Fit Linear mediator M | T, X
    dm = np.column_stack([np.ones(n), t, x])
    p_m = dm.shape[1]
    xtx_m = dm.T @ dm
    alpha = np.linalg.solve(xtx_m, dm.T @ m)
    rm = m - dm @ alpha
    sig2_mle = float(np.dot(rm, rm) / n)
    sig_m = float(np.sqrt(np.dot(rm, rm) / (n - p_m)))
    bread_m = np.linalg.inv(xtx_m)
    scores_m = dm * rm[:, None]

    # 2. Fit Logit outcome Y | T, M, T*M, X via Newton-Raphson IRLS
    dy = np.column_stack([np.ones(n), t, m, t * m, x])
    p_y = dy.shape[1]
    beta = np.zeros(p_y, dtype=np.float64)
    p_bar = np.clip(np.mean(y), 1e-4, 1.0 - 1e-4)
    beta[0] = np.log(p_bar / (1.0 - p_bar))
    for _ in range(40):
        eta = dy @ beta
        prob = _sigmoid(eta)
        grad = dy.T @ (y - prob)
        if np.max(np.abs(grad)) < 1e-10:
            break
        w = np.maximum(prob * (1.0 - prob), 1e-12)
        hess = (dy * w[:, None]).T @ dy
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-11:
            break
    prob = _sigmoid(dy @ beta)
    w = np.maximum(prob * (1.0 - prob), 1e-12)
    bread_y = np.linalg.inv((dy * w[:, None]).T @ dy)
    scores_y = dy * (y - prob)[:, None]

    gh_z, gh_w = _gh31_probabilists()

    def eval_poms(a: np.ndarray, s_m: float, b: np.ndarray, return_obs: bool = False):
        cov_m = a[0] + x @ a[2:]
        m_t0 = cov_m[:, None] + s_m * gh_z[None, :]
        m_t1 = (cov_m + a[1])[:, None] + s_m * gh_z[None, :]
        cov_y = b[0] + x @ b[4:]

        y00_obs = _sigmoid(cov_y[:, None] + b[2] * m_t0) @ gh_w
        y10_obs = _sigmoid((cov_y + b[1])[:, None] + (b[2] + b[3]) * m_t0) @ gh_w
        y01_obs = _sigmoid(cov_y[:, None] + b[2] * m_t1) @ gh_w
        y11_obs = _sigmoid((cov_y + b[1])[:, None] + (b[2] + b[3]) * m_t1) @ gh_w
        c1_obs = _sigmoid(cov_y + b[1])
        c0_obs = _sigmoid(cov_y)
        obs = np.column_stack([y00_obs, y10_obs, y01_obs, y11_obs, c1_obs, c0_obs])
        means = np.mean(obs, axis=0)
        return (means, obs) if return_obs else means

    pom_means, obs_poms = eval_poms(alpha, sig_m, beta, return_obs=True)

    # Central-diff Jacobian wrt theta = [alpha, sig_m, beta]
    theta = np.concatenate([alpha, [sig_m], beta])
    k_tot = len(theta)
    j_pom = np.zeros((6, k_tot), dtype=np.float64)
    for col in range(k_tot):
        h = 1e-6 * (1.0 + abs(theta[col]))
        tp = theta.copy()
        tm = theta.copy()
        tp[col] += h
        tm[col] -= h
        vp = eval_poms(tp[:p_m], tp[p_m], tp[p_m + 1 :])
        vm = eval_poms(tm[:p_m], tm[p_m], tm[p_m + 1 :])
        j_pom[:, col] = (vp - vm) / (2.0 * h)

    if_m = scores_m @ bread_m.T
    if_sig = ((rm**2 - sig2_mle) / n) / (2.0 * sig_m)
    if_y = scores_y @ bread_y.T
    if_th = np.column_stack([if_m, if_sig, if_y])
    if_pom = (obs_poms - pom_means[None, :]) / n + if_th @ j_pom.T
    v_pom = (n / (n - 1.0)) * (if_pom.T @ if_pom)

    te = float(pom_means[3] - pom_means[0])
    pnde = float(pom_means[1] - pom_means[0])
    tnde = float(pom_means[3] - pom_means[2])
    pnie = float(pom_means[2] - pom_means[0])
    tnie = float(pom_means[3] - pom_means[1])
    cde = float(pom_means[4] - pom_means[5])

    j_eff = np.array(
        [
            [-1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, -1.0],
        ]
    )
    v_eff = j_eff @ v_pom @ j_eff.T
    ses = np.sqrt(np.diag(v_eff))
    _ = p_x

    return {
        "estimates": [te, pnde, tnde, pnie, tnie, cde],
        "std_errors": ses.tolist(),
    }


def python_ref_weibull_linear(payload: dict) -> dict:
    """Independent SciPy MLE reference for Weibull PH survival outcome x Linear mediator."""
    d = payload["data"]
    y_t = np.asarray(d["y"], dtype=np.float64)
    ev = np.asarray(d["event"], dtype=np.float64)
    m = np.asarray(d["m"], dtype=np.float64)
    t = np.asarray(d["t"], dtype=np.float64)
    x = np.asarray(d["x"], dtype=np.float64)
    n = len(y_t)
    t_hor = float(payload["options"]["survival_horizon"])

    dm = np.column_stack([np.ones(n), t, x])
    alpha, *_ = np.linalg.lstsq(dm, m, rcond=None)
    rm = m - dm @ alpha
    sig_m = float(np.sqrt(np.dot(rm, rm) / (n - dm.shape[1])))

    dy = np.column_stack([np.ones(n), t, m, t * m, x])
    log_t = np.log(y_t)

    def neg_ll(th):
        b = th[:-1]
        gam = np.clip(th[-1], -4.0, 4.0)
        p = np.exp(gam)
        xb = dy @ b
        u = np.exp(np.clip(p * log_t + xb, -30.0, 30.0))
        return -float(np.sum(ev * (gam + (p - 1.0) * log_t + xb) - u))

    res = minimize(neg_ll, np.zeros(dy.shape[1] + 1), method="BFGS", options={"gtol": 1e-10})
    beta = res.x[:-1]
    p_shape = float(np.exp(res.x[-1]))

    gh_z, gh_w = _gh31_probabilists()
    cov_m = alpha[0] + x @ alpha[2:]
    m_t0 = cov_m[:, None] + sig_m * gh_z[None, :]
    m_t1 = (cov_m + alpha[1])[:, None] + sig_m * gh_z[None, :]
    cov_y = beta[0] + x @ beta[4:]

    def surv_prob(t_val, m_grid):
        eta = cov_y[:, None] + beta[1] * t_val + (beta[2] + beta[3] * t_val) * m_grid
        return np.exp(-(t_hor**p_shape) * np.exp(np.clip(eta, -25.0, 25.0))) @ gh_w

    y00 = float(np.mean(surv_prob(0.0, m_t0)))
    y10 = float(np.mean(surv_prob(1.0, m_t0)))
    y01 = float(np.mean(surv_prob(0.0, m_t1)))
    y11 = float(np.mean(surv_prob(1.0, m_t1)))
    return {
        "TE": y11 - y00,
        "PNDE": y10 - y00,
        "PNIE": y01 - y00,
        "TNIE": y11 - y10,
    }


def _measure_cmd(cmd: list[str], runs: int = 5) -> tuple[float, float, bytes]:
    use_time_l = sys.platform == "darwin" and Path("/usr/bin/time").exists()
    subprocess.run(cmd, capture_output=True, check=True)
    times_ms: list[float] = []
    rss_mibs: list[float] = []
    last_stdout = b""
    for _ in range(runs):
        full_cmd = ["/usr/bin/time", "-l", *cmd] if use_time_l else cmd
        t0 = time.perf_counter()
        proc = subprocess.run(full_cmd, capture_output=True, check=True)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        last_stdout = proc.stdout
        if use_time_l:
            stderr_txt = proc.stderr.decode("utf-8", errors="replace")
            m = re.search(r"(\d+)\s+maximum resident set size", stderr_txt)
            if m:
                rss_mibs.append(int(m.group(1)) / (1024.0 * 1024.0))
    return (
        float(statistics.median(times_ms)),
        float(statistics.median(rss_mibs)) if rss_mibs else 0.0,
        last_stdout,
    )


def _eff_map(rows: list[dict]) -> dict[str, dict]:
    return {r["name"]: r for r in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Parity and scale benchmark runner for mediate-rs.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify parity and scale timings without mutating benchmarks/results.json.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for receipt JSON (defaults to benchmarks/results.json unless --check is set).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="Worker threads for Rust CLI (0 = auto).",
    )
    args = parser.parse_args()

    if not RUST_BIN.exists():
        subprocess.run(["cargo", "build", "--release", "-p", "mediate-cli"], cwd=REPO_ROOT, check=True)

    thread_args = ["--threads", str(args.threads)] if args.threads > 0 else []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        diffs_abs: list[float] = []
        rels: list[float] = []

        # 1. Parity Suite A: Linear x Linear (single + med4way + medsens, N=2,000)
        lin_payload = generate_linear_fixture(2000, p_x=3, seed=20261230)
        lin_in = tmp / "lin_in.json"
        lin_in.write_text(json.dumps(lin_payload), encoding="utf-8")
        lin_proc = subprocess.run(
            [str(RUST_BIN), "run", "--input", str(lin_in), *thread_args],
            capture_output=True,
            check=True,
            text=True,
        )
        rust_lin = json.loads(lin_proc.stdout)
        py_lin = python_ref_linear_suite(lin_payload)
        rs_s = _eff_map(rust_lin["single"]["effects"])
        rs_4 = _eff_map(rust_lin["med4way"]["decomposition"])
        lin_pairs = [
            (rs_s["TE"]["estimate"], py_lin["te"]),
            (rs_s["PNDE"]["estimate"], py_lin["pnde"]),
            (rs_s["PNIE"]["estimate"], py_lin["pnie"]),
            (rs_s["TNIE"]["estimate"], py_lin["tnie"]),
            (rs_s["CDE"]["estimate"], py_lin["cde"]),
            (rs_4["INT_ref"]["estimate"], py_lin["int_ref"]),
            (rs_4["INT_med"]["estimate"], py_lin["int_med"]),
            (rs_4["PIE"]["estimate"], py_lin["pie"]),
            (rust_lin["medsens"]["rho_critical"], py_lin["rho_critical"]),
        ]
        for a, b in lin_pairs:
            d = abs(a - b)
            diffs_abs.append(d)
            rels.append(d / max(abs(b), 1e-15))
        linear_max_diff = max(abs(a - b) for a, b in lin_pairs)

        # 2. Parity Suite B: Logit x Linear (GH31 + IF SEs, N=2,000)
        log_payload = generate_logit_linear_fixture(2000, p_x=4, seed=20261231)
        log_in = tmp / "log_in.json"
        log_in.write_text(json.dumps(log_payload), encoding="utf-8")
        log_proc = subprocess.run(
            [str(RUST_BIN), "single", "--input", str(log_in), *thread_args],
            capture_output=True,
            check=True,
            text=True,
        )
        rust_log = json.loads(log_proc.stdout)
        py_log = python_ref_logit_linear(log_payload)
        rs_l = _eff_map(rust_log["effects"])
        log_pairs = []
        for idx, nm in enumerate(["TE", "PNDE", "TNDE", "PNIE", "TNIE", "CDE"]):
            log_pairs.append((rs_l[nm]["estimate"], py_log["estimates"][idx]))
            log_pairs.append((rs_l[nm]["std_error"], py_log["std_errors"][idx]))
        for a, b in log_pairs:
            d = abs(a - b)
            diffs_abs.append(d)
            rels.append(d / max(abs(b), 1e-15))
        logit_max_diff = max(abs(a - b) for a, b in log_pairs)

        # 3. Parity Suite C: Stata-19 Sequential Dual Mediator (N=2,000)
        seq_payload = generate_sequential_dual_fixture(2000, seed=20261229)
        seq_in = tmp / "seq_in.json"
        seq_in.write_text(json.dumps(seq_payload), encoding="utf-8")
        seq_proc = subprocess.run(
            [str(RUST_BIN), "multiple", "--input", str(seq_in), *thread_args],
            capture_output=True,
            check=True,
            text=True,
        )
        rust_seq = json.loads(seq_proc.stdout)
        py_seq = python_ref_sequential_dual(seq_payload)
        rs_sq = _eff_map(rust_seq["effects"])
        seq_pairs = [(rs_sq[k]["estimate"], v) for k, v in py_seq.items()]
        for a, b in seq_pairs:
            d = abs(a - b)
            diffs_abs.append(d)
            rels.append(d / max(abs(b), 1e-15))
        sequential_max_diff = max(abs(a - b) for a, b in seq_pairs)

        # 4. Parity Suite D: Weibull PH Survival x Linear Mediator (N=1,500)
        weib_payload = generate_weibull_fixture(1500, seed=20261228)
        weib_in = tmp / "weib_in.json"
        weib_in.write_text(json.dumps(weib_payload), encoding="utf-8")
        weib_proc = subprocess.run(
            [str(RUST_BIN), "single", "--input", str(weib_in), *thread_args],
            capture_output=True,
            check=True,
            text=True,
        )
        rust_weib = json.loads(weib_proc.stdout)
        py_weib = python_ref_weibull_linear(weib_payload)
        rs_w = _eff_map(rust_weib["effects"])
        weib_pairs = [(rs_w[k]["estimate"], v) for k, v in py_weib.items()]
        for a, b in weib_pairs:
            d = abs(a - b)
            diffs_abs.append(d)
            rels.append(d / max(abs(b), 1e-15))
        weibull_max_diff = max(abs(a - b) for a, b in weib_pairs)

        max_abs_diff = float(max(diffs_abs))
        max_rel_diff = float(max(rels))
        if max_abs_diff > 1e-6:
            raise RuntimeError(
                f"Parity failed: max_abs_diff={max_abs_diff:.3e} "
                f"(lin={linear_max_diff:.3e}, logit={logit_max_diff:.3e}, "
                f"seq={sequential_max_diff:.3e}, weib={weibull_max_diff:.3e})"
            )

        # 5. Scale Workload (N=50,000 Logit x Linear with T*M interaction + 4 covariates + IF VCE)
        scale_payload = generate_logit_linear_fixture(50000, p_x=4, seed=20261231)
        scale_in = tmp / "scale_in.json"
        scale_in.write_text(json.dumps(scale_payload), encoding="utf-8")

        rust_ms, rust_rss, rust_scale_raw = _measure_cmd(
            [str(RUST_BIN), "single", "--input", str(scale_in), *thread_args], runs=5
        )
        rust_threads_used = int(json.loads(rust_scale_raw)["threads_used"])

        py_bench_script = tmp / "py_scale.py"
        py_bench_script.write_text(
            f"""
import json, sys
sys.path.insert(0, {str(REPO_ROOT / "benchmarks")!r})
from run_benchmarks import python_ref_logit_linear
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    payload = json.load(fh)
print(json.dumps(python_ref_logit_linear(payload)))
""",
            encoding="utf-8",
        )
        py_ms, py_rss, _ = _measure_cmd([sys.executable, str(py_bench_script), str(scale_in)], runs=5)

        engines = {
            "rust_m5": {
                "median_ms": round(rust_ms, 3),
                "scale_ms_median": round(rust_ms, 3),
                "peak_rss_mib": round(rust_rss, 3),
                "n_obs": 50000,
                "threads": rust_threads_used,
            },
            "python_m5": {
                "median_ms": round(py_ms, 3),
                "scale_ms_median": round(py_ms, 3),
                "peak_rss_mib": round(py_rss, 3),
                "n_obs": 50000,
                "threads": 1,
            },
        }
        speedups = {
            "rust_vs_python": round(py_ms / rust_ms, 2) if rust_ms > 0 else 0.0,
        }

        if shutil.which("Rscript"):
            r_check = subprocess.run(
                ["Rscript", "-e", "quit(status=ifelse(requireNamespace('jsonlite', quietly=TRUE), 0, 1))"],
                capture_output=True,
                check=False,
            )
            if r_check.returncode == 0:
                r_script = tmp / "r_scale.R"
                r_script.write_text(
                    """
args <- commandArgs(trailingOnly = TRUE)
d <- jsonlite::fromJSON(args[1])$data
y <- as.numeric(d$y); m <- as.numeric(d$m); t <- as.numeric(d$t)
x <- as.matrix(d$x)
fit_m <- lm(m ~ t + x)
fit_y <- glm(y ~ t * m + x, family = binomial())
cat(jsonlite::toJSON(list(a = coef(fit_m), b = coef(fit_y))), "\\n")
""",
                    encoding="utf-8",
                )
                r_ms, r_rss, _ = _measure_cmd(["Rscript", str(r_script), str(scale_in)], runs=5)
                engines["r_m5"] = {
                    "median_ms": round(r_ms, 3),
                    "scale_ms_median": round(r_ms, 3),
                    "peak_rss_mib": round(r_rss, 3),
                    "n_obs": 50000,
                    "threads": 1,
                }
                speedups["rust_vs_r"] = round(r_ms / rust_ms, 2) if rust_ms > 0 else 0.0

        receipt = {
            "repo": "mediate-rs",
            "crate": "mediate",
            "domain": "econometrics",
            "measured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "primary_host": "m5",
            "workload_description": "N=50,000 Logit outcome x Linear mediator with T*M interaction, 4 covariates, 31-pt Gauss-Hermite potential outcomes, and influence-function VCE",
            "thread_disclosure": {
                "rust_threads": rust_threads_used,
                "python_threads": 1,
                "host_logical_cpus": os.cpu_count() or 1,
            },
            "engines": engines,
            "speedups": speedups,
            "parity": {
                "max_abs_diff": max_abs_diff,
                "max_rel_diff": max_rel_diff,
                "linear_suite_max_diff": linear_max_diff,
                "logit_linear_max_diff": logit_max_diff,
                "sequential_dual_max_diff": sequential_max_diff,
                "weibull_ph_max_diff": weibull_max_diff,
            },
        }

        out_target = args.out if args.out is not None else (None if args.check else RESULTS_PATH)
        if out_target is not None:
            out_target.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
