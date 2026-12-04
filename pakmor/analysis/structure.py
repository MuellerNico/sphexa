#!/usr/bin/env python3
"""Field structure diagnostics from SPH-EXA HDF5 dumps (Pakmor et al. 2026).

Wave numbers follow eqs. 10-14, histograms Figs 7-8 (volume-weighted, Gaussian units).
Needs dumps written with
  -f vx,vy,vz,xm,kx,Bx,By,Bz,dBxdx,dBxdy,dBxdz,dBydx,dBydy,dBydz,dBzdx,dBzdy,dBzdz,
     dvxdx,dvxdy,dvxdz,dvydx,dvydy,dvydz,dvzdx,dvzdy,dvzdz

Usage: structure.py dump.h5 [dump.h5 ...] [--window 80 100] [--save out.npz]
"""

import argparse

import h5py
import numpy as np

np.seterr(divide="ignore", invalid="ignore")

B_FIELDS = ["magneto::B" + c for c in "xyz"]
DB_FIELDS = ["magneto::dB%sd%s" % (a, b) for a in "xyz" for b in "xyz"]
DV_FIELDS = ["magneto::dv%sd%s" % (a, b) for a in "xyz" for b in "xyz"]
FIELDS = ["vx", "vy", "vz", "xm", "kx"] + B_FIELDS + DB_FIELDS + DV_FIELDS

SUM_NAMES = ["V", "B2", "B4", "BgradB2", "BxJ2", "BdotJ2", "gradB2", "v2", "gradV2", "J2", "K"]

# log10 range and number of bins, plus underflow (incl. x <= 0) and overflow entries
BINS = {"B": (-7, 1, 160), "J2": (-14, 8, 220), "K": (-6, 7, 130), "2d_K": (-2, 5, 70), "2d_B": (-5, 1, 60)}

CHUNK = 1 << 22


def bin_index(x, bins):
    lo, hi, n = bins
    with np.errstate(divide="ignore"):
        l = np.log10(np.where(x > 0, x, np.nan))
    idx = np.floor((l - lo) / (hi - lo) * n).astype(np.int64) + 1
    idx = np.where(np.isnan(l), 0, np.clip(idx, 0, n + 1))
    return idx


def bin_centres(bins):
    lo, hi, n = bins
    edges = np.linspace(lo, hi, n + 1)
    return 10 ** (0.5 * (edges[1:] + edges[:-1]))


def chunk_stats(c, g, sums, hist):
    V = c["xm"] / c["kx"]
    B = g * np.stack([c[f] for f in B_FIELDS])
    gB = g * np.stack([c[f] for f in DB_FIELDS]).reshape(3, 3, -1)  # gB[a, b] = dB_a/dx_b
    v = np.stack([c["vx"], c["vy"], c["vz"]])

    BgradB = np.einsum("bi,abi->ai", B, gB)
    J = np.stack([gB[2, 1] - gB[1, 2], gB[0, 2] - gB[2, 0], gB[1, 0] - gB[0, 1]])

    B2 = np.sum(B * B, axis=0)
    J2 = np.sum(J * J, axis=0)
    BJ = np.sum(B * J, axis=0)
    T2 = np.sum(BgradB * BgradB, axis=0)
    BT = np.sum(B * BgradB, axis=0)
    # |(b.grad)b| = |T_perp| / B^2 with T = (B.grad)B
    K = np.where(B2 > 0, np.sqrt(np.maximum(0, T2 - BT * BT / B2)) / B2, 0)
    absB = np.sqrt(B2)

    terms = {"V": 1, "B2": B2, "B4": B2 * B2, "BgradB2": T2, "BxJ2": np.sum(np.cross(B, J, axis=0) ** 2, axis=0),
             "BdotJ2": BJ * BJ, "gradB2": np.sum(gB * gB, axis=(0, 1)), "v2": np.sum(v * v, axis=0),
             "gradV2": sum(c[f] ** 2 for f in DV_FIELDS), "J2": J2, "K": K}
    for k in SUM_NAMES:
        sums[k] += np.sum(V * terms[k])

    for k, x in (("B", absB), ("J2", J2), ("K", K)):
        hist[k] += np.bincount(bin_index(x, BINS[k]), weights=V, minlength=BINS[k][2] + 2)
    nB = BINS["2d_B"][2] + 2
    idx2d = bin_index(K, BINS["2d_K"]) * nB + bin_index(absB, BINS["2d_B"])
    hist["BK"] += np.bincount(idx2d, weights=V, minlength=hist["BK"].size).reshape(hist["BK"].shape)


def step_stats(step):
    """volume-weighted sums and histograms of one dump step"""
    g = np.sqrt(4 * np.pi / float(step.attrs["mu_0"][0]))
    sums = dict.fromkeys(SUM_NAMES, 0.0)
    hist = {k: np.zeros(BINS[k][2] + 2) for k in ("B", "J2", "K")}
    hist["BK"] = np.zeros((BINS["2d_K"][2] + 2, BINS["2d_B"][2] + 2))

    missing = [f for f in FIELDS if f not in step]
    if missing:
        raise KeyError("missing fields in dump: " + ", ".join(missing))

    n = step["xm"].shape[0]
    for i in range(0, n, CHUNK):
        chunk_stats({f: step[f][i:i + CHUNK].astype(np.float64) for f in FIELDS}, g, sums, hist)
    return sums, hist


def load_dumps(files):
    """all steps of the given dumps, sorted by time; repeated times keep the last occurrence"""
    records = {}
    for fname in files:
        with h5py.File(fname, "r") as f:
            for name in f:
                if not name.startswith("Step#"):
                    continue
                t = float(f[name].attrs["time"][0])
                records[t] = step_stats(f[name])
    t = np.array(sorted(records))
    sums = {k: np.array([records[ti][0][k] for ti in t]) for k in SUM_NAMES}
    hist = {k: np.array([records[ti][1][k] for ti in t]) for k in records[t[0]][1]}
    return t, sums, hist


def wave_numbers(sums):
    avg = {k: sums[k] / sums["V"] for k in SUM_NAMES}
    return {"k_par": np.sqrt(avg["BgradB2"] / avg["B4"]),
            "k_BxJ": np.sqrt(avg["BxJ2"] / avg["B4"]),
            "k_BdotJ": np.sqrt(avg["BdotJ2"] / avg["B4"]),
            "k_rms": np.sqrt(avg["gradB2"] / avg["B2"]),
            "k_lambda": np.sqrt(avg["gradV2"] / avg["v2"])}


def stacked(t, hist, key, window):
    """volume fraction per bin (in range bins only), stacked over all steps in window"""
    m = (t >= window[0]) & (t <= window[1])
    stack = hist[key][m].sum(axis=0)
    inner = stack[1:-1, 1:-1] if key == "BK" else stack[1:-1]
    return inner / stack.sum()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dumps", nargs="+")
    p.add_argument("--window", nargs=2, type=float, default=(80.0, 100.0))
    p.add_argument("--save", help="store per-step sums and histograms in a .npz file")
    args = p.parse_args()

    t, sums, hist = load_dumps(args.dumps)
    k = wave_numbers(sums)
    m = (t >= args.window[0]) & (t <= args.window[1])

    keys = list(k)
    print("t," + ",".join(keys))
    for i in range(len(t)):
        print("%.4g," % t[i] + ",".join("%.4g" % k[key][i] for key in keys))
    if m.any():
        print("mean %g-%g (%d steps)," % (*args.window, m.sum()) + ",".join("%.4g" % np.mean(k[key][m]) for key in keys))

    if args.save:
        np.savez(args.save, t=t, **{"sum_" + n: v for n, v in sums.items()}, **{"hist_" + n: v for n, v in hist.items()},
                 **{"bins_" + n: np.array(b) for n, b in BINS.items()})
