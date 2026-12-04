#!/usr/bin/env python3
"""Global dynamo metrics from SPH-EXA constants.txt (Pakmor et al. 2026, Table 1, Figs 1-4).

Usage: timeseries.py constants.txt [more constants.txt ...] [--labels a b ...] [--plot out.png]
"""

import argparse

import numpy as np

np.seterr(divide="ignore", invalid="ignore")

# constants.txt columns written by TimeAndEnergy for MHD runs
COLUMNS = ["iteration", "ttot", "minDt", "etot", "ecin", "eint", "egrav", "linmom", "angmom", "eMag",
           "meanDivBError", "maxDivBError", "resHeating"]

M_TOT = 1.0  # total mass in the box
C_S = 1.0  # isothermal sound speed
SAT_WINDOW = (80.0, 100.0)
THRESHOLDS = (1e-4, 1e-2)


def load(fname):
    data = np.atleast_2d(np.loadtxt(fname))
    d = {c: data[:, i] for i, c in enumerate(COLUMNS[:data.shape[1]])}
    d["ratio"] = d["eMag"] / d["ecin"]
    d["mach"] = np.sqrt(2 * d["ecin"] / (M_TOT * C_S**2))
    return d


def first_crossing(t, y, level):
    """first time y crosses level from below, linear interpolation in log(y)"""
    above = np.nonzero(y >= level)[0]
    if len(above) == 0 or above[0] == 0:
        return np.nan
    i = above[0]
    ly0, ly1 = np.log(y[i - 1]), np.log(y[i])
    return t[i - 1] + (np.log(level) - ly0) / (ly1 - ly0) * (t[i] - t[i - 1])


def time_average(t, y, window):
    """time-weighted average over window (iterations have variable dt)"""
    m = (t >= window[0]) & (t <= window[1])
    if m.sum() < 2:
        return np.nan
    return np.trapezoid(y[m], t[m]) / (t[m][-1] - t[m][0])


def metrics(d):
    t = d["ttot"]
    t0, t1 = (first_crossing(t, d["ratio"], lvl) for lvl in THRESHOLDS)
    gamma = np.log(THRESHOLDS[1] / THRESHOLDS[0]) / (t1 - t0)
    return {"mach": time_average(t, d["mach"], SAT_WINDOW),
            "emag_ekin": time_average(t, d["ratio"], SAT_WINDOW),
            "gamma": gamma, "t0": t0, "t1": t1,
            "tend": t[-1], "linmom_max": np.max(d["linmom"])}


def plot(runs, labels, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for d, lab in zip(runs, labels):
        ax[0].semilogy(d["ttot"], d["ratio"], label=lab)
        ax[1].semilogy(d["ttot"], d["ecin"], label=lab)
    for lvl in THRESHOLDS:
        ax[0].axhline(lvl, color="0.7", lw=2, zorder=0)
    ax[0].axvspan(*SAT_WINDOW, color="0.93", zorder=0)
    ax[0].set(xlabel="t", ylabel=r"$E_\mathrm{mag}/E_\mathrm{kin}$", ylim=(1e-6, 1.5))
    ax[1].set(xlabel="t", ylabel=r"$E_\mathrm{kin}$")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--labels", nargs="+")
    p.add_argument("--plot")
    args = p.parse_args()

    labels = args.labels or args.files
    runs = [load(f) for f in args.files]
    keys = ["mach", "emag_ekin", "gamma", "t0", "t1", "tend", "linmom_max"]
    print("label," + ",".join(keys))
    for d, lab in zip(runs, labels):
        m = metrics(d)
        print(lab + "," + ",".join("%.4g" % m[k] for k in keys))
    if args.plot:
        plot(runs, labels, args.plot)
