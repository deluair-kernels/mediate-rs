"""Independent full two-equation least squares and stacked sandwich."""

import time

import numpy as np

t, m, y = np.loadtxt("input.csv", delimiter=",", skiprows=1, unpack=True)
start = time.perf_counter_ns()


def ols(x, response):
    beta, _, rank, _ = np.linalg.lstsq(x, response, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("singular")
    scores = (response - x @ beta)[:, None] * x
    return beta, scores @ np.linalg.inv(x.T @ x)


a, da = ols(np.column_stack((np.ones(len(t)), t)), m)
b, db = ols(np.column_stack((np.ones(len(t)), t, m, t * m)), y)
slope = b[2] + b[3]
nie = slope * a[1]
nde = b[1] + b[3] * a[0]
i = slope * da[:, 1] + a[1] * (db[:, 2] + db[:, 3])
j = db[:, 1] + b[3] * da[:, 0] + a[0] * db[:, 3]
se = np.sqrt(np.sum(np.square([i + j, j, i]), axis=1))
print((time.perf_counter_ns() - start) / 1e6, nie + nde, nde, nie, *se)
