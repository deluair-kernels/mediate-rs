#!/usr/bin/env python3
"""Deterministic synthetic dataset generator for mediate-rs parity & scale benchmarks."""

from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def generate_linear_fixture(n: int, p_x: int = 3, seed: int = 20261230) -> dict:
    """Generates a seeded Linear outcome x Linear mediator dataset with T*M interaction."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n, p_x))
    t_prob = _sigmoid(-0.15 + 0.35 * x[:, 0] - 0.2 * x[:, 1])
    t = (rng.uniform(0.0, 1.0, size=n) < t_prob).astype(np.float64)

    m = 0.3 + 0.85 * t + 0.5 * x[:, 0] - 0.3 * x[:, 1] + 0.2 * x[:, 2 % p_x] + rng.normal(0.0, 0.75, size=n)
    y = (
        1.1
        + 0.9 * t
        + 0.65 * m
        + 0.4 * t * m
        + 0.55 * x[:, 0]
        - 0.25 * x[:, 1]
        + 0.15 * x[:, 2 % p_x]
        + rng.normal(0.0, 0.85, size=n)
    )
    return {
        "mode": "suite",
        "options": {
            "outcome_family": "linear",
            "mediator_family": "linear",
            "interaction": True,
            "t0": 0.0,
            "t1": 1.0,
            "m_control": 0.5,
            "vce": "if",
            "robust": True,
        },
        "data": {
            "y": y.tolist(),
            "m": m.tolist(),
            "t": t.tolist(),
            "x": x.tolist(),
        },
    }


def generate_logit_linear_fixture(n: int, p_x: int = 4, seed: int = 20261231) -> dict:
    """Generates a seeded Logit outcome x Linear mediator dataset with T*M interaction."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n, p_x))
    t_prob = _sigmoid(-0.1 + 0.4 * x[:, 0] - 0.25 * x[:, 1])
    t = (rng.uniform(0.0, 1.0, size=n) < t_prob).astype(np.float64)

    m = 0.25 + 0.8 * t + 0.45 * x[:, 0] - 0.3 * x[:, 1] + 0.2 * x[:, 2] + rng.normal(0.0, 0.7, size=n)
    eta_y = -0.6 + 0.75 * t + 0.6 * m + 0.25 * t * m + 0.35 * x[:, 0] - 0.2 * x[:, 1] + 0.15 * x[:, 3]
    y = (rng.uniform(0.0, 1.0, size=n) < _sigmoid(eta_y)).astype(np.float64)
    return {
        "mode": "single",
        "options": {
            "outcome_family": "logit",
            "mediator_family": "linear",
            "interaction": True,
            "t0": 0.0,
            "t1": 1.0,
            "m_control": 0.0,
            "vce": "if",
            "robust": True,
        },
        "data": {
            "y": y.tolist(),
            "m": m.tolist(),
            "t": t.tolist(),
            "x": x.tolist(),
        },
    }


def generate_sequential_dual_fixture(n: int, seed: int = 20261229) -> dict:
    """Generates a seeded Stata-19 sequential dual-mediator dataset (T -> M1 -> M2 -> Y)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n, 2))
    t = (rng.uniform(0.0, 1.0, size=n) < _sigmoid(0.2 * x[:, 0])).astype(np.float64)
    m1 = 0.2 + 0.75 * t + 0.4 * x[:, 0] - 0.2 * x[:, 1] + rng.normal(0.0, 0.65, size=n)
    m2 = 0.15 + 0.5 * t + 0.55 * m1 + 0.3 * x[:, 0] + 0.25 * x[:, 1] + rng.normal(0.0, 0.6, size=n)
    y = 0.9 + 0.65 * t + 0.45 * m1 + 0.85 * m2 + 0.35 * x[:, 0] - 0.15 * x[:, 1] + rng.normal(0.0, 0.75, size=n)
    return {
        "options": {
            "pathway": "sequential",
            "outcome_family": "linear",
            "m1_family": "linear",
            "m2_family": "linear",
            "interaction_tm": False,
            "interaction_m1m2": False,
            "interaction_m2_tm1": False,
            "vce": "delta",
            "robust": False,
        },
        "data": {
            "y": y.tolist(),
            "m1": m1.tolist(),
            "m2": m2.tolist(),
            "t": t.tolist(),
            "x": x.tolist(),
        },
    }


def generate_weibull_fixture(n: int, seed: int = 20261228) -> dict:
    """Generates a seeded Weibull PH survival outcome x Linear mediator dataset."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n, 2))
    t = (rng.uniform(0.0, 1.0, size=n) < 0.5).astype(np.float64)
    m = 0.2 + 0.7 * t + 0.4 * x[:, 0] + rng.normal(0.0, 0.7, size=n)
    eta = -0.4 + 0.5 * t + 0.35 * m + 0.15 * t * m + 0.25 * x[:, 0] - 0.2 * x[:, 1]
    p_shape = 1.35
    u = np.clip(rng.uniform(0.0, 1.0, size=n), 1e-12, 1.0)
    t_ev = (-np.log(u) / np.exp(eta)) ** (1.0 / p_shape)
    t_cens = rng.uniform(1.8, 4.5, size=n)
    y = np.maximum(np.minimum(t_ev, t_cens), 1e-4)
    event = (t_ev <= t_cens).astype(np.float64)
    return {
        "mode": "single",
        "options": {
            "outcome_family": "weibull_ph",
            "mediator_family": "linear",
            "interaction": True,
            "survival_target": "survival_prob",
            "survival_horizon": 1.0,
            "vce": "if",
        },
        "data": {
            "y": y.tolist(),
            "event": event.tolist(),
            "m": m.tolist(),
            "t": t.tolist(),
            "x": x.tolist(),
        },
    }
