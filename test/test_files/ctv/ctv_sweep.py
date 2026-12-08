#!/usr/bin/env python3
"""Temporal convergence sweeps for the coupled SGF/UGF convecting Taylor vortex.

The ctv1/2/3 inputs refine h and dt together (dt ~ h^2), which mostly measures
spatial order. This script keeps the mesh fixed and refines only dt, at a fixed
end time, for several outer-iteration settings, so the time accuracy of the
coupling can be measured on its own.

  setup:   write one run directory per (nonlinear_its, picard_its, dt) case
  collect: read the error logs at the final time and print observed orders

With --standalone, setup writes SGF-only runs (no UGF, no TIOGA) on the same
mesh, with incflo.fixed_point_iterations taken from --nonlin. Run those with
the kynema_sgf binary on ctv-sgf.inp.

Example:
  ./ctv_sweep.py setup --mesh 1 --levels 3 --nonlin 1 2 4 --picard 0 --out runs
  (run every runs/*/ctv.yaml with kynema_driver from inside its directory)
  ./ctv_sweep.py collect --out runs
"""

import argparse
import math
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
NCELL = {1: "64 64 32", 2: "128 128 64", 3: "256 256 128"}


def sub(text, pattern, repl, path):
    new, n = re.subn(pattern, repl, text, flags=re.M)
    if n != 1:
        sys.exit(f"{path}: expected one match for {pattern!r}, found {n}")
    return new


def setup(args):
    out = pathlib.Path(args.out).resolve()
    mesh = args.mesh
    exo = HERE / f"ctv_mesh{mesh}.exo"
    sgf_tmpl = (HERE / f"ctv-sgf{mesh}.inp").read_text()
    ugf_tmpl = (HERE / f"ctv-ugf{mesh}.yaml").read_text()
    drv_tmpl = (HERE / "ctv1.yaml").read_text()

    for nl in args.nonlin:
        for pic in args.picard:
            for k in range(args.levels):
                dt = args.dt0 / 2**k
                nsteps = round(args.end_time / dt)
                if abs(nsteps * dt - args.end_time) > 1e-12:
                    sys.exit(f"end time {args.end_time} is not a multiple of dt {dt}")
                tag = "" if args.nonlin_solvers == "both" else f"_{args.nonlin_solvers}only"
                tag += {"received": "", "first": "_pfrozen", "average": "_pavg"}[args.sgf_later_pressure]
                if args.pressure_time_levels:
                    tag += "_ptl"
                    if (args.ptl_sgf_first, args.ptl_ugf_first) != ("on", "extrapolate"):
                        tag += f"_s{args.ptl_sgf_first}_u{args.ptl_ugf_first}"
                tag += f"_kf{args.sgf_keep_fringe}" if args.sgf_keep_fringe else ""
                tag += "_pm" if args.sgf_pin_pressure_mean else ""
                tag += "_pinc" if args.sgf_project_increment else ""
                tag += {"none": "", "both": "_xv", "ugf": "_xvu", "sgf": "_xvs"}[args.extrap_vel]
                if args.relax == "fixed":
                    tag += f"_fixp{args.omega_p:g}" + (f"u{args.omega_u:g}" if args.omega_u != 1 else "")
                tag += "_log" if args.log_exchange else ""
                tag += "_div" if args.log_div else ""
                tag += "_tsdiag" if args.ugf_timescale == "momentum_diag_inv" else ""
                series = f"m{mesh}_sgf_fp{nl}" if args.standalone else f"m{mesh}_nl{nl}_pic{pic}{tag}"
                case = out / series / f"dt{k}"
                case.mkdir(parents=True, exist_ok=True)

                sgf = sgf_tmpl
                sgf = sub(sgf, r"^time\.fixed_dt\s*=.*$", f"time.fixed_dt = {dt!r}", "sgf")
                sgf = sub(sgf, r"^time\.plot_interval\s*=.*$", f"time.plot_interval = {nsteps}", "sgf")
                sgf = sub(sgf, r"^amr\.n_cell\s*=.*$", f"amr.n_cell = {NCELL[mesh]}", "sgf")
                sgf = sub(sgf, r'^CTV\.error_log_file\s*=.*$', 'CTV.error_log_file = "ctv_sgf.log"', "sgf")
                if args.sgf_keep_fringe:
                    sgf += f"incflo.overset_keep_fringe_velocity = {args.sgf_keep_fringe}\n"
                if args.sgf_pin_pressure_mean:
                    sgf += "incflo.overset_pin_pressure_mean = 1\n"
                if args.sgf_project_increment:
                    sgf += "incflo.project_velocity_increment = 1\n"
                if args.extrap_vel in ("both", "sgf"):
                    sgf += "incflo.overset_extrapolate_fringe_velocity = 1\n"
                if args.standalone:
                    sgf = sub(sgf, r"^time\.stop_time\s*=.*$", f"time.stop_time = {args.end_time!r}", "sgf")
                    sgf = sub(sgf, r"^time\.max_step\s*=.*$", f"time.max_step = {nsteps}", "sgf")
                    sgf += f"incflo.fixed_point_iterations = {nl}\n"
                    (case / "ctv-sgf.inp").write_text(sgf)
                    print(case.relative_to(out), f"dt={dt!r} steps={nsteps}")
                    continue
                (case / "ctv-sgf.inp").write_text(sgf)

                ugf = ugf_tmpl
                ugf = sub(ugf, r"^(\s*mesh:).*$", rf"\1 {exo}", "ugf")
                ugf = sub(ugf, r"^(\s*output_data_base_name:).*$", r"\1 out/ctv.e", "ugf")
                ugf = sub(ugf, r"^(\s*output_frequency:) 10$", rf"\1 {nsteps}", "ugf")
                ugf = sub(ugf, r"^(\s*file_name:).*$", r"\1 ctv_ugf.dat", "ugf")
                ugf = sub(ugf, r"^(\s*time_step:).*$", rf"\1 {dt!r}", "ugf")
                if args.ugf_timescale != "default":
                    ugf = sub(ugf, r"^(\s*)name: myOptions$",
                              rf"\1name: myOptions\n\1projected_timescale_type: {args.ugf_timescale}", "ugf")
                ugf = sub(ugf, r"^(\s*termination_step_count:).*$", rf"\1 {2 * nsteps}", "ugf")
                (case / "ctv-ugf.yaml").write_text(ugf)

                drv = drv_tmpl
                drv = sub(drv, r"^(\s*-) ctv-ugf1\.yaml$", r"\1 ctv-ugf.yaml", "driver")
                drv = sub(drv, r"^(\s*kynema_sgf_inp:).*$", r"\1 ctv-sgf.inp", "driver")
                drv = sub(drv, r"^(\s*num_timesteps:).*$", rf"\1 {nsteps}", "driver")
                drv = sub(
                    drv,
                    r"^(\s*)additional_picard_iterations:.*$",
                    rf"\1additional_picard_iterations: {pic}\n\1nonlinear_iterations: {nl}"
                    + (rf"\n\1nonlinear_iteration_solvers: {args.nonlin_solvers}"
                       if args.nonlin_solvers != "both" else "")
                    + (rf"\n\1sgf_later_pass_pressure: {args.sgf_later_pressure}"
                       if args.sgf_later_pressure != "received" else "")
                    + (r"\n\1pressure_time_levels: true" if args.pressure_time_levels else "")
                    + (r"\n\1log_exchange_changes: true" if args.log_exchange else "")
                    + (r"\n\1log_fringe_divergence: true" if args.log_div else "")
                    + (r"\n\1ugf_extrapolate_fringe_velocity: true" if args.extrap_vel in ("both", "ugf") else "")
                    + (rf"\n\1exchange_relaxation: fixed\n\1exchange_relaxation_omega_pressure: {args.omega_p:g}"
                       rf"\n\1exchange_relaxation_omega_velocity: {args.omega_u:g}"
                       if args.relax == "fixed" else "")
                    + (r"\n\1ptl_sgf_first_pass: false"
                       if args.pressure_time_levels and args.ptl_sgf_first == "off" else "")
                    + (rf"\n\1ptl_ugf_first_pass: {args.ptl_ugf_first}"
                       if args.pressure_time_levels and args.ptl_ugf_first != "extrapolate" else ""),
                    "driver",
                )
                (case / "ctv.yaml").write_text(drv)
                print(case.relative_to(out), f"dt={dt!r} steps={nsteps}")


def last_sgf(path):
    rows = [l.split() for l in path.read_text().splitlines()[1:] if l.strip()]
    t, *vals = rows[-1]
    return float(t), dict(zip(["u", "v", "w", "gpx", "gpy", "gpz"], map(float, vals)))


def last_ugf(path):
    """Final-step L2 norm for each field component in a UGF solution_norm file."""
    out, last = {}, -1
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) == 7 and p[1].isdigit():
            step = int(p[1])
            if step > last:
                out, last = {}, step
            if step == last:
                out[p[0]] = float(p[6])
    return last, out


def collect(args):
    out = pathlib.Path(args.out).resolve()
    for series in sorted(p for p in out.iterdir() if p.is_dir()):
        cases = sorted(series.glob("dt*"), key=lambda p: int(p.name[2:]))
        print(f"\n== {series.name}")
        prev = None
        for c in cases:
            row = {}
            try:
                t, s = last_sgf(c / "ctv_sgf.log")
                row.update({f"sgf_{k}": v for k, v in s.items()})
                if (c / "ctv.yaml").exists():
                    _, u = last_ugf(c / "ctv_ugf.dat")
                    row.update({f"ugf_{k}": v for k, v in u.items()})
            except (FileNotFoundError, IndexError):
                print(f"  {c.name}: missing or incomplete output")
                prev = None
                continue
            except ValueError:
                # Overflowed values run together in the fixed-width log
                print(f"  {c.name}: unreadable error log (run likely diverged)")
                prev = None
                continue
            if abs(t - args.end_time) > 1e-9:
                print(f"  {c.name}: not finished (t={t:g} < {args.end_time:g})")
                prev = None
                continue
            keys = ["sgf_u", "sgf_v", "ugf_velocity[0]", "ugf_velocity[1]", "sgf_gpx", "ugf_dpdx[0]"]
            cells = []
            for key in keys:
                v = row.get(key, math.nan)
                rate = ""
                if prev and prev.get(key, 0) > 0 and v > 0:
                    rate = f"({math.log2(prev[key] / v):+.2f})"
                cells.append(f"{key}={v:.3e}{rate}")
            print(f"  {c.name} t={t:g}  " + "  ".join(cells))
            prev = row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("setup")
    s.add_argument("--mesh", type=int, choices=[1, 2, 3], default=1)
    s.add_argument("--dt0", type=float, default=0.0125)
    s.add_argument("--levels", type=int, default=4)
    s.add_argument("--end-time", type=float, default=0.125)
    s.add_argument("--nonlin", type=int, nargs="+", default=[1, 2, 4])
    s.add_argument("--picard", type=int, nargs="+", default=[0])
    s.add_argument("--nonlin-solvers", choices=["both", "sgf", "ugf"], default="both",
                   help="solvers that re-solve on outer iterations after the first (driver debug option)")
    s.add_argument("--sgf-later-pressure", choices=["received", "first", "average"], default="received",
                   help="fringe pressure SGF uses on outer iterations after the first (driver option)")
    s.add_argument("--pressure-time-levels", action="store_true",
                   help="time-consistent pressure exchange (driver option pressure_time_levels)")
    s.add_argument("--ptl-sgf-first", choices=["on", "off"], default="on",
                   help="with --pressure-time-levels: SGF first-pass rule")
    s.add_argument("--ptl-ugf-first", choices=["extrapolate", "gentle", "none"], default="extrapolate",
                   help="with --pressure-time-levels: UGF first-pass rule")
    s.add_argument("--sgf-pin-pressure-mean", action="store_true",
                   help="SGF incflo.overset_pin_pressure_mean = 1: remove the pressure mean after each projection")
    s.add_argument("--sgf-keep-fringe", type=int, choices=[0, 1, 2], default=0,
                   help="SGF incflo.overset_keep_fringe_velocity (1: after predictor RHS, 2: also after projection)")
    s.add_argument("--omega-p", type=float, default=0.25,
                   help="pressure relaxation factor for --relax fixed")
    s.add_argument("--omega-u", type=float, default=1.0,
                   help="velocity relaxation factor for --relax fixed")
    s.add_argument("--sgf-project-increment", action="store_true",
                   help="SGF incflo.project_velocity_increment = 1: project U* - U^n + dt Gp")
    s.add_argument("--log-div", action="store_true",
                   help="log the velocity divergence next to the fringe on every exchange")
    s.add_argument("--extrap-vel", nargs="?", const="both", default="none",
                   choices=["none", "both", "ugf", "sgf"],
                   help="first pass: fringe velocity 2 u^n - u^{n-1} in both solvers "
                        "(needs --sgf-keep-fringe >= 1)")
    s.add_argument("--ugf-timescale", choices=["default", "momentum_diag_inv"], default="default",
                   help="UGF projected_timescale_type (default: dt/gamma1 everywhere)")
    s.add_argument("--relax", choices=["none", "fixed"], default="none",
                   help="relaxation of received fringe values on outer iterations")
    s.add_argument("--log-exchange", action="store_true",
                   help="log per-exchange fringe-value changes (exchange_sgf.log, exchange_ugf.log)")
    s.add_argument("--standalone", action="store_true",
                   help="SGF-only runs; --nonlin sets incflo.fixed_point_iterations")
    s.add_argument("--out", default="runs")
    c = sp.add_parser("collect")
    c.add_argument("--out", default="runs")
    c.add_argument("--end-time", type=float, default=0.125)
    a = ap.parse_args()
    setup(a) if a.cmd == "setup" else collect(a)


if __name__ == "__main__":
    main()
