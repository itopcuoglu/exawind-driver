#!/usr/bin/env python3
"""Time self-convergence of a ctv_sweep series from its final-time output.

For each pair of successive time steps (dt, dt/2) of one series, compare the
solutions at the end time point by point on field points (iblank == 1):
SGF cells from the last AMReX plotfile, UGF nodes from the last step of the
decomposed Exodus output (matched by global node id). The difference is
dominated by the time error of the coarser run, so successive differences
shrink by 2**p for a scheme of order p, without the spatial error floor that
hides p in the error against the exact solution.

Pressure is compared raw and with its field-point mean removed ("p-mean"):
if the two differ a lot, the runs differ mainly by a constant pressure level.

    ctv_selfconv.py SERIES_DIR [SERIES_DIR ...]

where SERIES_DIR holds dt0, dt1, ... as written by ctv_sweep.py setup.
"""
import glob
import math
import os
import re
import sys

import numpy as np


def read_plotfile(plt):
    """Return ({var: 3D array}, cell volume) for a single-level plotfile."""
    with open(os.path.join(plt, "Header")) as f:
        lines = f.read().split("\n")
    nvar = int(lines[1])
    names = lines[2 : 2 + nvar]
    # dim, time, finest level, prob_lo, prob_hi, ref ratios (empty for one
    # level), domain box, level steps, cell size
    i = next(j for j in range(2 + nvar, len(lines)) if lines[j].startswith("(("))
    m = re.findall(r"-?\d+", lines[i])
    lo, hi = np.array(m[0:3], int), np.array(m[3:6], int)
    n = hi - lo + 1
    dx = [float(v) for v in lines[i + 2].split()]
    out = {v: np.full(n, np.nan) for v in names}
    lev = os.path.join(plt, "Level_0")
    with open(os.path.join(lev, "Cell_H")) as f:
        h = f.read()
    boxes = re.findall(r"\(\((\d+),(\d+),(\d+)\) \((\d+),(\d+),(\d+)\)", h)
    fods = re.findall(r"FabOnDisk: (\S+) (\d+)", h)
    for b, (fn, off) in zip(boxes, fods):
        b = [int(v) for v in b]
        with open(os.path.join(lev, fn), "rb") as f:
            f.seek(int(off))
            hdr = f.readline().decode()
            if "(8, (8 7 6 5 4 3 2 1))" in hdr:  # reversed: little-endian
                dt = "<f8"
            elif "(8, (1 2 3 4 5 6 7 8))" in hdr:
                dt = ">f8"
            else:
                raise RuntimeError(f"unsupported FAB header: {hdr}")
            bn = [b[3] - b[0] + 1, b[4] - b[1] + 1, b[5] - b[2] + 1]
            nc = int(hdr.split()[-1])
            a = np.fromfile(f, dtype=dt, count=nc * np.prod(bn))
            a = a.reshape(nc, bn[2], bn[1], bn[0])
        for c, v in enumerate(names[:nc]):
            out[v][b[0] : b[3] + 1, b[1] : b[4] + 1, b[2] : b[5] + 1] = a[
                c
            ].transpose(2, 1, 0)
    return out, dx[0] * dx[1] * dx[2]


def sgf_fields(case, plt_glob="plt*"):
    plts = sorted(
        p for p in glob.glob(os.path.join(case, plt_glob))
        if os.path.isfile(os.path.join(p, "Header"))
    )
    if not plts:
        return None
    d, _ = read_plotfile(plts[-1])
    mask = d["iblank_cell"] == 1
    p = d["p"]  # cell-averaged nodal pressure
    return {
        "u": d["velocityx"][mask],
        "v": d["velocityy"][mask],
        "gpx": d["gpx"][mask],
        "p": p[mask],
    }, None


def ugf_fields(case, exo_glob="out/*.e.*"):
    import netCDF4

    files = sorted(glob.glob(os.path.join(case, exo_glob)))
    if not files:
        return None
    want = {
        "u": "velocity_x",
        "v": "velocity_y",
        "dpdx": "dpdx_x",
        "p": "pressure",
        "ib": "iblank",
        "vol": "dual_nodal_volume",
    }
    ids, vals = [], {}
    for fn in files:
        with netCDF4.Dataset(fn) as nc:
            names = [
                "".join(c.decode() for c in row if c).strip()
                for row in nc.variables["name_nod_var"][:]
                .filled(b"")
                .astype("S1")
            ]
            ids.append(np.asarray(nc.variables["node_num_map"][:]))
            for k, v in want.items():
                if v not in names:
                    continue  # optional output (dpdx)
                vals.setdefault(k, []).append(
                    np.asarray(
                        nc.variables[f"vals_nod_var{names.index(v) + 1}"][-1, :]
                    )
                )
    gid = np.concatenate(ids)
    gid, first = np.unique(gid, return_index=True)  # shared nodes once
    fields = {k: np.concatenate(v)[first] for k, v in vals.items()}
    vol = fields.pop("vol")
    mask = fields.pop("ib") == 1
    return {k: v[mask] for k, v in fields.items()}, vol[mask]


def rms(a, w=None):
    if w is None:
        return math.sqrt(np.mean(a * a))
    return math.sqrt(np.sum(w * a * a) / np.sum(w))


def mean(a, w=None):
    return np.mean(a) if w is None else np.sum(w * a) / np.sum(w)


def series(sdir):
    cases = sorted(
        glob.glob(os.path.join(sdir, "dt*")), key=lambda c: int(c.rsplit("dt", 1)[1])
    )
    print(f"== {os.path.basename(os.path.normpath(sdir))}")
    for solver, reader in (("sgf", sgf_fields), ("ugf", ugf_fields)):
        sols = []
        for c in cases:
            try:
                sols.append(reader(c))
            except Exception as e:  # missing or diverged run
                print(f"  {solver} {os.path.basename(c)}: unreadable ({e})")
                sols.append(None)
        rows = []
        for k in range(len(sols) - 1):
            a, b = sols[k], sols[k + 1]
            if a is None or b is None:
                rows.append(None)
                continue
            (fa, w), (fb, _) = a, b
            r = {}
            for key in fa:
                d = fa[key] - fb[key]
                r[key] = rms(d, w)
                if key == "p":
                    r["p-mean"] = rms(d - mean(d, w), w)
            rows.append(r)
        keys = next((list(r) for r in rows if r), [])
        print(f"  {solver}  ||x(dt_k) - x(dt_k+1)||_rms   (order in brackets)")
        print("    pair  " + "".join(f"{k:>18}" for k in keys))
        for k, r in enumerate(rows):
            if r is None:
                print(f"    {k}-{k + 1}   (missing)")
                continue
            cells = []
            for key in keys:
                s = f"{r[key]:.3e}"
                prev = rows[k - 1] if k > 0 else None
                if prev and prev[key] > 0 and r[key] > 0:
                    s += f"({math.log2(prev[key] / r[key]):+.2f})"
                else:
                    s += "       "
                cells.append(f"{s:>18}")
            print(f"    {k}-{k + 1}   " + "".join(cells))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for s in sys.argv[1:]:
        series(s)
