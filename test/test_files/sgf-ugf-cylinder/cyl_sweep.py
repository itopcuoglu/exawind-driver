#!/usr/bin/env python3
"""Time-step and outer-iteration sweeps for the coupled SGF/UGF cylinder.

A non-periodic counterpart of the CTV sweeps (ctv/ctv_sweep.py): uniform
inflow, pressure outflow, slip side walls, Re = 200 (D = 1, U = 1,
nu = 0.005), vortex shedding. There is no exact solution, so accuracy is
measured between runs (see cyl_compare.py):

  - time order: runs at successive dt, same pass count;
  - error of a fixed pass count: runs against a many-pass run at the same dt.

Runs restart from one developed shedding state so that all of them start
from the same flow:

  spinup: one run from a perturbed uniform flow (v = 0.1 in the initial
          condition only) that writes an SGF checkpoint and UGF restart files
          at its last step;
  sweep:  one run per (passes, dt), restarted from the spin-up, over a window
          of the same length for every dt, with output at the window's end.

SGF plot and UGF output are written when the step count is a multiple of the
interval, so the spin-up step count must be a multiple of every window's step
count. UGF restart files are decomposed, so sweeps must use the same number
of UGF ranks as the spin-up.

Example:
  ./cyl_sweep.py spinup --dt 0.04 --steps 4096 --nonlin 4 --out runs
  ./cyl_sweep.py sweep --spinup runs/spinup --window 5.12 --dt0 0.04 \\
      --levels 4 --nonlin 1 2 4 16 --out runs
"""

import argparse
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
MESH = (HERE / ".." / ".." / "meshes" / "cylinder3d.g").resolve()


def sub(text, pattern, repl, what, count=1):
    new, n = re.subn(pattern, repl, text, flags=re.M)
    if n != count:
        sys.exit(f"{what}: expected {count} match(es) for {pattern!r}, found {n}")
    return new


def tag_of(args):
    tag = ""
    if args.pressure_time_levels:
        tag += "_ptl"
    tag += f"_kf{args.sgf_keep_fringe}" if args.sgf_keep_fringe else ""
    tag += "_pm" if args.sgf_pin_pressure_mean else ""
    tag += f"_ait{args.omega_max:g}" if args.relax == "aitken" else ""
    if args.relax == "fixed":
        tag += f"_fixp{args.omega_p:g}" + (f"u{args.omega_u:g}" if args.omega_u != 1 else "")
    tag += "_log" if args.log_exchange else ""
    return tag


def write_case(case, args, dt, nsteps, nl, out_every, spinup=None):
    """One run directory. spinup: None for the spin-up itself, else a dict
    with the spin-up directory, its step count and end time."""
    case.mkdir(parents=True, exist_ok=True)
    restart = spinup is not None

    # --- SGF ---
    sgf = (HERE / "cylinder-sgf.inp").read_text()
    sgf = sub(sgf, r"^time\.fixed_dt\s*=.*$", f"time.fixed_dt = {dt!r}", "sgf")
    sgf = sub(sgf, r"^time\.plot_interval\s*=.*$", f"time.plot_interval = {out_every}", "sgf")
    sgf = sub(
        sgf, r"^time\.checkpoint_interval\s*=.*$",
        f"time.checkpoint_interval = {-1 if restart else nsteps}", "sgf")
    if restart:
        chk = spinup["dir"] / f"chk{spinup['steps']:05d}"
        sgf += f'io.restart_file = "{chk}"\n'
    else:
        # Break the symmetry so that shedding starts early; the inflow stays
        # (1, 0, 0)
        sgf = sub(sgf, r"^incflo\.velocity\s*=.*$", "incflo.velocity = 1.0 0.1 0.0", "sgf")
    if args.sgf_keep_fringe:
        sgf += f"incflo.overset_keep_fringe_velocity = {args.sgf_keep_fringe}\n"
    if args.sgf_pin_pressure_mean:
        sgf += "incflo.overset_pin_pressure_mean = 1\n"
    (case / "cylinder-sgf.inp").write_text(sgf)

    # --- UGF ---
    ugf = (HERE / "cylinder-ugf.yaml").read_text()
    # Solver settings as in the CTV study: no under-relaxation of the update
    # (it would lag every pass), linear solves tight enough not to pollute
    # differences between time steps
    ugf = sub(ugf, r"^\s*- relaxation_factor:\n(?:\s+\w+: [\d.]+\n)+", "", "ugf")
    ugf = sub(ugf, r"^(\s*tolerance:) 1e-5$", rf"\1 {args.ugf_tol:g}", "ugf", count=2)
    ugf = sub(ugf, r"^\s*nonlinear_iterations: \d+\n", "", "ugf")
    ugf = sub(ugf, r"^(\s*time_step:).*$", rf"\1 {dt!r}", "ugf")
    ugf = sub(ugf, r"^(\s*termination_step_count:).*$", r"\1 100000000", "ugf")
    ugf = sub(ugf, r"^(\s*output_frequency:) 10$", rf"\1 {out_every}", "ugf")
    ugf = sub(ugf, r"^(\s*output_file_name:).*$", r"\1 forces.dat", "ugf")
    ugf = sub(ugf, r"^(\s*)- velocity\n(\s*- pressure\n\s*- dpdx\n)",
              r"\1- velocity\n\2\1- dual_nodal_volume\n", "ugf")
    if restart:
        rst = spinup["dir"] / "rst" / "cylinder.rst"
        ugf = sub(ugf, r"^(\s*mesh:).*$", rf"\1 {rst}", "ugf")
        # Restart files are already decomposed
        ugf = sub(ugf, r"^\s*automatic_decomposition_type:.*\n", "", "ugf")
        restart_block = (
            "    restart:\n"
            "      restart_data_base_name: rst/cylinder.rst\n"
            "      restart_frequency: 100000000\n"
            f"      restart_time: {spinup['time']!r}\n\n")
    else:
        ugf = sub(ugf, r"^(\s*mesh:).*$", rf"\1 {MESH}", "ugf")
        ugf = sub(ugf, r"velocity: \[1\.0,0\.0,0\.0\]", "velocity: [1.0,0.1,0.0]", "ugf")
        restart_block = (
            "    restart:\n"
            "      restart_data_base_name: rst/cylinder.rst\n"
            f"      restart_frequency: {nsteps}\n\n")
    ugf = sub(ugf, r"^(    output:\n)", restart_block + r"\1", "ugf")
    (case / "cylinder-ugf.yaml").write_text(ugf)

    # --- driver ---
    drv = (HERE / "sgf-ugf-cylinder.yaml").read_text()
    drv = sub(drv, r"^(\s*num_timesteps:).*$", rf"\1 {nsteps}", "driver")
    opts = [f"additional_picard_iterations: 0", f"nonlinear_iterations: {nl}"]
    if args.pressure_time_levels:
        opts += ["pressure_time_levels: true", "ptl_sgf_first_pass: false",
                 "ptl_ugf_first_pass: none"]
    if args.log_exchange:
        opts += ["log_exchange_changes: true"]
    if args.relax == "aitken":
        opts += ["exchange_relaxation: aitken",
                 f"exchange_relaxation_omega_max: {args.omega_max:g}"]
    if args.relax == "fixed":
        opts += ["exchange_relaxation: fixed",
                 f"exchange_relaxation_omega_pressure: {args.omega_p:g}",
                 f"exchange_relaxation_omega_velocity: {args.omega_u:g}"]
    drv = sub(drv, r"^(\s*)additional_picard_iterations:.*$",
              "\n".join(r"\1" + o for o in opts), "driver")
    (case / "cylinder.yaml").write_text(drv)


def spinup(args):
    out = pathlib.Path(args.out).resolve()
    case = out / "spinup"
    write_case(case, args, args.dt, args.steps, args.nonlin[0],
               out_every=args.plot_every or args.steps)
    print(case, f"dt={args.dt!r} steps={args.steps} t_end={args.dt * args.steps!r}")


def sweep(args):
    out = pathlib.Path(args.out).resolve()
    sdir = pathlib.Path(args.spinup).resolve()
    drv = (sdir / "cylinder.yaml").read_text()
    s_steps = int(re.search(r"num_timesteps:\s*(\d+)", drv).group(1))
    sgf = (sdir / "cylinder-sgf.inp").read_text()
    s_dt = float(re.search(r"^time\.fixed_dt\s*=\s*(\S+)", sgf, re.M).group(1))
    sp = {"dir": sdir, "steps": s_steps, "time": s_dt * s_steps}
    for nl in args.nonlin:
        for k in range(args.levels):
            dt = args.dt0 / 2**k
            n = round(args.window / dt)
            if abs(n * dt - args.window) > 1e-9:
                sys.exit(f"window {args.window} is not a multiple of dt {dt}")
            if s_steps % n:
                sys.exit(f"spin-up steps {s_steps} not a multiple of {n} (dt {dt})")
            if dt < 0.1 * s_dt:
                sys.exit(f"dt {dt} < 0.1 x spin-up dt {s_dt}: SGF would switch "
                         "to its small-dt projection on the first step")
            case = out / f"nl{nl}{tag_of(args)}" / f"dt{k}"
            write_case(case, args, dt, n, nl, out_every=n, spinup=sp)
            print(case.relative_to(out), f"dt={dt!r} steps={n}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    for name in ("spinup", "sweep"):
        s = sp.add_parser(name)
        s.add_argument("--out", default="runs")
        s.add_argument("--nonlin", type=int, nargs="+", default=[4])
        s.add_argument("--pressure-time-levels", action=argparse.BooleanOptionalAction,
                       default=True, help="later-pass pressure rules, first-pass rules off")
        s.add_argument("--sgf-keep-fringe", type=int, choices=[0, 1, 2], default=1)
        s.add_argument("--sgf-pin-pressure-mean", action="store_true")
        s.add_argument("--relax", choices=["none", "aitken", "fixed"], default="none")
        s.add_argument("--omega-p", type=float, default=0.25)
        s.add_argument("--omega-u", type=float, default=1.0)
        s.add_argument("--omega-max", type=float, default=5.0)
        s.add_argument("--log-exchange", action="store_true")
        s.add_argument("--ugf-tol", type=float, default=1e-8,
                       help="UGF linear solver tolerance (test input: 1e-5)")
    s = sp.choices["spinup"]
    s.add_argument("--dt", type=float, default=0.04)
    s.add_argument("--steps", type=int, default=4096)
    s.add_argument("--plot-every", type=int, default=0,
                   help="SGF plot / UGF output interval (default: last step only)")
    s = sp.choices["sweep"]
    s.add_argument("--spinup", required=True, help="spin-up run directory")
    s.add_argument("--window", type=float, default=5.12)
    s.add_argument("--dt0", type=float, default=0.04)
    s.add_argument("--levels", type=int, default=4)
    args = p.parse_args()
    {"spinup": spinup, "sweep": sweep}[args.cmd](args)


if __name__ == "__main__":
    main()
