#!/usr/bin/env python3
"""Velocity error against the exact CTV solution, from the final-time output
of ctv_sweep series, with the time error removed by Richardson extrapolation.

For each series and each dt the x-velocity error is computed on field points
(SGF cells with iblank_cell == 1, unweighted as in the SGF log; UGF nodes with
iblank == 1, weighted by the dual volume). For the two finest dt the
Richardson value u_R = u(dt/2) + (u(dt/2) - u(dt)) / (2**p - 1) is also
compared with the exact solution: with p the time order of the series this
removes the leading time error, leaving the spatial error (plus O(dt^(p+1))).

    ctv_spatial.py [--p 1] SERIES_DIR [SERIES_DIR ...]

Series of different meshes then give the spatial order from the Richardson
(or, for converged series, the finest-dt) errors.
"""
import argparse
import glob
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ctv_selfconv import read_plotfile  # noqa: E402


def params(case):
    s = open(os.path.join(case, "ctv-sgf.inp")).read()
    g = lambda k, d: float(m.group(1)) if (m := re.search(rf"^\s*{re.escape(k)}\s*=\s*(\S+)", s, re.M)) else d
    return g("CTV.u0", 1.0), g("CTV.v0", 1.0), g("transport.viscosity", 0.001)


def u_exact(x, y, t, u0, v0, nu):
    om = math.pi ** 2 * nu
    return u0 - np.cos(math.pi * (x - u0 * t)) * np.sin(math.pi * (y - v0 * t)) * np.exp(-2 * om * t)


def sgf(case):
    plts = sorted(p for p in glob.glob(os.path.join(case, "plt*"))
                  if os.path.isfile(os.path.join(p, "Header")))
    plt = plts[-1]
    d, _ = read_plotfile(plt)
    with open(os.path.join(plt, "Header")) as f:
        lines = f.read().split("\n")
    nvar = int(lines[1])
    t = float(lines[2 + nvar + 1])
    lo = [float(v) for v in lines[2 + nvar + 3].split()]
    i = next(j for j in range(2 + nvar, len(lines)) if lines[j].startswith("(("))
    dx = [float(v) for v in lines[i + 2].split()]
    n = d["velocityx"].shape
    x = lo[0] + (np.arange(n[0]) + 0.5) * dx[0]
    y = lo[1] + (np.arange(n[1]) + 0.5) * dx[1]
    X, Y = np.meshgrid(x, y, indexing="ij")
    X = np.repeat(X[:, :, None], n[2], 2)
    Y = np.repeat(Y[:, :, None], n[2], 2)
    m = d["iblank_cell"] == 1
    return t, X[m], Y[m], d["velocityx"][m], None


def ugf(case):
    import netCDF4
    ids, xs, ys, us, ibs, vols, t = [], [], [], [], [], [], None
    for fn in sorted(glob.glob(os.path.join(case, "out/*.e.*"))):
        with netCDF4.Dataset(fn) as nc:
            names = ["".join(c.decode() for c in row if c).strip()
                     for row in nc.variables["name_nod_var"][:].filled(b"").astype("S1")]
            g = lambda v: np.asarray(nc.variables[f"vals_nod_var{names.index(v) + 1}"][-1, :])
            ids.append(np.asarray(nc.variables["node_num_map"][:]))
            xs.append(np.asarray(nc.variables["coordx"][:]))
            ys.append(np.asarray(nc.variables["coordy"][:]))
            us.append(g("velocity_x"))
            ibs.append(g("iblank"))
            vols.append(g("dual_nodal_volume"))
            t = float(nc.variables["time_whole"][-1])
    gid = np.concatenate(ids)
    gid, first = np.unique(gid, return_index=True)
    c = lambda a: np.concatenate(a)[first]
    m = c(ibs) == 1
    return t, c(xs)[m], c(ys)[m], c(us)[m], c(vols)[m]


def l2(e, w):
    return math.sqrt(np.mean(e * e)) if w is None else math.sqrt(np.sum(w * e * e) / np.sum(w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=float, default=1.0, help="time order for Richardson")
    ap.add_argument("series", nargs="+")
    a = ap.parse_args()
    for s in a.series:
        cases = sorted(glob.glob(os.path.join(s, "dt*")), key=lambda c: int(c.rsplit("dt", 1)[1]))
        cases = [c for c in cases if glob.glob(os.path.join(c, "plt*"))]
        u0, v0, nu = params(cases[0])
        row = {}
        for name, rd in (("SGF", sgf), ("UGF", ugf)):
            res = []
            for c in cases:
                t, x, y, u, w = rd(c)
                res.append((t, x, y, u, w))
            errs = [l2(u - u_exact(x, y, t, u0, v0, nu), w) for t, x, y, u, w in res]
            (t1, x1, y1, u1, w1), (t2, x2, y2, u2, w2) = res[-2], res[-1]
            assert np.allclose(x1, x2) and abs(t1 - t2) < 1e-9
            ur = u2 + (u2 - u1) / (2 ** a.p - 1)
            rich = l2(ur - u_exact(x2, y2, t2, u0, v0, nu), w2)
            row[name] = (errs, rich)
        print(os.path.basename(os.path.normpath(s)))
        for name, (errs, rich) in row.items():
            print(f"  {name} u: " + " ".join(f"{e:.3e}" for e in errs) + f" | Richardson(p={a.p:g}) {rich:.3e}")


if __name__ == "__main__":
    main()
