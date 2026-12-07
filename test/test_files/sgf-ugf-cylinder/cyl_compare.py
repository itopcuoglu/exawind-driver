#!/usr/bin/env python3
"""Compare cylinder sweep runs (cyl_sweep.py) without an exact solution.

  order:  for each series, the difference between successive dt at the window
          end (fields on field points; lift and drag over the window), and
          the observed order between successive pairs;
  passes: for each series, the difference from a reference series (many
          passes) at the same dt: the error of the fixed pass count.

    cyl_compare.py OUT [--ref nl16_ptl_kf1_log] [--series ...]

Fields: SGF cells and UGF nodes with iblank = 1, final plotfile / Exodus step
(ctv/ctv_selfconv.py readers). Forces: UGF wall forces (forces.dat), lift =
Fpy + Fvy and drag = Fpx + Fvx, compared at the times of the coarsest dt.
"""

import argparse
import glob
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctv"))
import ctv_selfconv as sc  # noqa: E402


def cases(series):
    return sorted(glob.glob(os.path.join(series, "dt*")),
                  key=lambda c: int(c.rsplit("dt", 1)[1]))


def forces(case):
    fn = os.path.join(case, "forces.dat")
    if not os.path.isfile(fn):
        return None
    a = np.loadtxt(fn, skiprows=1, ndmin=2)
    t = a[:, 0]
    return t, a[:, 1] + a[:, 4], a[:, 2] + a[:, 5]  # time, drag, lift


def fields(case):
    out = {}
    try:
        s = sc.sgf_fields(case)
        if s:
            for k, v in s[0].items():
                out["sgf_" + k] = (v, None)
        u = sc.ugf_fields(case)
        if u:
            f, w = u
            for k, v in f.items():
                out["ugf_" + k] = (v, w)
    except Exception as e:  # missing or diverged run
        print(f"  {case}: unreadable ({e})")
        return None
    return out


def diff(a, b, fa, fb):
    """RMS differences of two runs: fields at the end, forces over the window."""
    r = {}
    if a and b:
        for k in a:
            if k in b and k != "sgf_gpx":
                (va, w), (vb, _) = a[k], b[k]
                d = va - vb
                r[k] = sc.rms(d, w)
    if fa and fb:
        ta, da, la = fa
        tb, db, lb = fb
        # common times: those of the run with the larger step
        tc = ta if len(ta) <= len(tb) else tb
        for name, xa, xb in (("drag", da, db), ("lift", la, lb)):
            ia = np.interp(tc, ta, xa)
            ib = np.interp(tc, tb, xb)
            r[name] = float(np.max(np.abs(ia - ib)))
    return r


KEYS = ["sgf_u", "sgf_v", "sgf_p", "ugf_u", "ugf_v", "ugf_p", "drag", "lift"]


def table(title, rows, labels):
    print(title)
    print("    " + f"{'':10}" + "".join(f"{k:>16}" for k in KEYS))
    prev = None
    for lab, r in zip(labels, rows):
        if r is None:
            print(f"    {lab:10}  (missing)")
            prev = None
            continue
        cells = []
        for k in KEYS:
            v = r.get(k)
            if v is None:
                cells.append(f"{'-':>16}")
                continue
            s = f"{v:.2e}"
            if prev and prev.get(k) and v > 0:
                s += f"({math.log2(prev[k] / v):+.1f})"
            else:
                s += "      "
            cells.append(f"{s:>16}")
        print(f"    {lab:10}" + "".join(cells))
        prev = r


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--ref", help="reference series (many passes) for the pass table")
    p.add_argument("--series", nargs="*", help="series to report (default: all)")
    args = p.parse_args()
    series = args.series or sorted(
        os.path.basename(d) for d in glob.glob(os.path.join(args.out, "nl*")))
    load = {}

    def get(c):
        if c not in load:
            load[c] = (fields(c), forces(c))
        return load[c]

    for s in series:
        cs = cases(os.path.join(args.out, s))
        print(f"== {s}")
        rows, labels = [], []
        for a, b in zip(cs, cs[1:]):
            fa, ga = get(a)
            fb, gb = get(b)
            rows.append(diff(fa, fb, ga, gb) if (fa or ga) and (fb or gb) else None)
            labels.append(f"{os.path.basename(a)}-{os.path.basename(b)[2:]}")
        table("  successive dt (order in brackets)", rows, labels)
        if args.ref and s != args.ref:
            rows, labels = [], []
            for c in cs:
                rc = os.path.join(args.out, args.ref, os.path.basename(c))
                fa, ga = get(c)
                fb, gb = get(rc) if os.path.isdir(rc) else (None, None)
                rows.append(diff(fa, fb, ga, gb) if (fa or ga) and (fb or gb) else None)
                labels.append(os.path.basename(c))
            print(f"  against {args.ref} at the same dt (order in brackets)")
            table("", rows, labels)


if __name__ == "__main__":
    main()
