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

A spin-up can be continued at its own dt (spinup --from), for example with
many passes so that the sweeps restart from a converged coupled state:
restarting with a smaller dt from a state whose fringe and donor values still
disagree gives a first-step pressure spike of order mismatch/dt and a lasting
disturbance that does not shrink with dt. UGF restart files are decomposed,
so all runs must use the same number of UGF ranks.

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
    tag += "_pinc" if args.sgf_project_increment else ""
    tag += {"none": "", "both": "_xv", "ugf": "_xvu", "sgf": "_xvs",
            "sgf2": "_xvs2"}[args.extrap_vel]
    tag += "" if args.motion == "none" else f"_{args.motion}"
    if args.relax == "fixed":
        tag += f"_fixp{args.omega_p:g}" + (f"u{args.omega_u:g}" if args.omega_u != 1 else "")
    tag += "_log" if args.log_exchange else ""
    tag += "_div" if args.log_div else ""
    return tag


def read_info(sdir):
    """Total step count, end time and dt of a spin-up directory."""
    info = sdir / "spinup.info"
    if info.is_file():
        steps, time, dt = info.read_text().split()
        return int(steps), float(time), float(dt)
    # Spin-ups written before spinup.info: one run from t = 0
    drv = (sdir / "cylinder.yaml").read_text()
    steps = int(re.search(r"num_timesteps:\s*(\d+)", drv).group(1))
    sgf = (sdir / "cylinder-sgf.inp").read_text()
    dt = float(re.search(r"^time\.fixed_dt\s*=\s*(\S+)", sgf, re.M).group(1))
    return steps, dt * steps, dt


def write_case(case, args, dt, nsteps, nl, out_every, spinup=None, write_restart=0):
    """One run directory. spinup: None for a run from t = 0, else a dict with
    the directory to restart from, its total step count and end time.
    out_every: absolute step of the SGF plot / UGF output (and its multiples).
    write_restart: absolute step at which to write the SGF checkpoint and UGF
    restart files (0: none)."""
    case.mkdir(parents=True, exist_ok=True)
    restart = spinup is not None
    # Nalu counts output and restart steps from t = 0, incflo from the
    # step it restarted at
    s0 = spinup["steps"] if restart else 0

    # --- SGF ---
    sgf = (HERE / "cylinder-sgf.inp").read_text()
    sgf = sub(sgf, r"^time\.fixed_dt\s*=.*$", f"time.fixed_dt = {dt!r}", "sgf")
    # incflo counts plot steps from the restart step: an output step past the
    # restart is reached after out_every - s0 steps; a periodic interval no
    # longer than the restart step (spinup --plot-every) is kept as it is
    plot = out_every - s0 if out_every > s0 else out_every
    sgf = sub(sgf, r"^time\.plot_interval\s*=.*$", f"time.plot_interval = {plot}", "sgf")
    sgf = sub(
        sgf, r"^time\.checkpoint_interval\s*=.*$",
        f"time.checkpoint_interval = {write_restart - s0 if write_restart else -1}", "sgf")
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
    if args.sgf_project_increment:
        sgf += "incflo.project_velocity_increment = 1\n"
    if args.extrap_vel in ("both", "sgf"):
        sgf += "incflo.overset_extrapolate_fringe_velocity = 1\n"
    elif args.extrap_vel == "sgf2":
        sgf += "incflo.overset_extrapolate_fringe_velocity = 2\n"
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
            f"      restart_frequency: {write_restart or 100000000}\n"
            f"      restart_time: {spinup['time']!r}\n\n")
    else:
        ugf = sub(ugf, r"^(\s*mesh:).*$", rf"\1 {MESH}", "ugf")
        ugf = sub(ugf, r"velocity: \[1\.0,0\.0,0\.0\]", "velocity: [1.0,0.1,0.0]", "ugf")
        restart_block = (
            "    restart:\n"
            "      restart_data_base_name: rst/cylinder.rst\n"
            f"      restart_frequency: {write_restart or 100000000}\n\n")
    ugf = sub(ugf, r"^(    output:\n)", restart_block + r"\1", "ugf")
    if args.motion != "none":
        # Prescribed motion of the near-body block, starting at the run's
        # first time (Nalu measures the motion from start_time, default 0)
        t0 = spinup["time"] if restart else 0.0
        motion = {
            "rot": ("      - type: rotation\n"
                    f"        start_time: {t0!r}\n"
                    "        omega: 0.1\n"
                    "        axis: [0.0, 0.0, 1.0]\n"
                    "        centroid: [0.0, 0.0, 0.0]\n"),
            "osc": ("      - type: oscillation\n"
                    f"        start_time: {t0!r}\n"
                    "        period: 5.0\n"
                    "        amplitude: 0.25\n"
                    "        direction: [0.0, 1.0, 0.0]\n"),
        }[args.motion]
        ugf = sub(ugf, r"^(    initial_conditions:\n)",
                  "    mesh_motion:\n    - name: mover\n      mesh_parts: [block_2]\n"
                  "      motion:\n" + motion + "\n" + r"\1", "ugf")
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
    if args.log_div:
        opts += ["log_fringe_divergence: true"]
    if args.log_flux:
        opts += ["log_fringe_flux: true"]
    if args.extrap_vel in ("both", "ugf"):
        opts += ["ugf_extrapolate_fringe_velocity: true"]
    if args.relax == "fixed":
        opts += ["exchange_relaxation: fixed",
                 f"exchange_relaxation_omega_pressure: {args.omega_p:g}",
                 f"exchange_relaxation_omega_velocity: {args.omega_u:g}"]
    drv = sub(drv, r"^(\s*)additional_picard_iterations:.*$",
              "\n".join(r"\1" + o for o in opts), "driver")
    (case / "cylinder.yaml").write_text(drv)


def spinup(args):
    """A spin-up from t = 0, or (--from) a continuation of one at its own dt,
    e.g. with many passes so that the state the sweeps restart from is a
    converged coupled state."""
    out = pathlib.Path(args.out).resolve()
    case = out / args.name
    sp, prev, t0 = None, 0, 0.0
    if args.restart_from:
        sdir = pathlib.Path(args.restart_from).resolve()
        prev, t0, dt0 = read_info(sdir)
        if abs(dt0 - args.dt) > 1e-12 and not args.change_dt:
            sys.exit(f"continuation must keep the spin-up dt {dt0} (or --change-dt)")
        if args.dt < 0.1 * dt0:
            sys.exit(f"dt {args.dt} < 0.1 x spin-up dt {dt0}: SGF would switch "
                     "to its small-dt projection on the first step")
        sp = {"dir": sdir, "steps": prev, "time": t0}
    total = prev + args.steps
    t_end = t0 + args.dt * args.steps
    write_case(case, args, args.dt, args.steps, args.nonlin[0],
               out_every=args.plot_every or total, spinup=sp, write_restart=total)
    (case / "spinup.info").write_text(f"{total} {t_end!r} {args.dt!r}\n")
    print(case, f"dt={args.dt!r} steps={args.steps} total={total} t_end={t_end!r}")


def sweep(args):
    out = pathlib.Path(args.out).resolve()
    if args.spinups:
        if len(args.spinups) != args.levels:
            sys.exit("--spinups needs one directory per level")
        sdirs = [pathlib.Path(d).resolve() for d in args.spinups]
    elif args.spinup:
        sdirs = [pathlib.Path(args.spinup).resolve()] * args.levels
    else:
        sys.exit("give --spinup or --spinups")
    for nl in args.nonlin:
        for k in range(args.levels):
            dt = args.dt0 / 2**k
            sdir = sdirs[k]
            s_steps, s_time, s_dt = read_info(sdir)
            sp = {"dir": sdir, "steps": s_steps, "time": s_time}
            if args.spinups and abs(s_dt - dt) > 1e-12:
                sys.exit(f"{sdir} ran at dt {s_dt}, level {k} needs {dt}")
            if args.steps:
                n = args.steps
            else:
                n = round(args.window / dt)
                if abs(n * dt - args.window) > 1e-9:
                    sys.exit(f"window {args.window} is not a multiple of dt {dt}")
            if dt < 0.1 * s_dt:
                sys.exit(f"dt {dt} < 0.1 x spin-up dt {s_dt}: SGF would switch "
                         "to its small-dt projection on the first step")
            case = out / f"nl{nl}{tag_of(args)}{f'_s{n}' if args.steps else ''}" / f"dt{k}"
            # Output only at the window end: the first multiple of the
            # interval after the restart step
            write_case(case, args, dt, n, nl, out_every=s_steps + n, spinup=sp)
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
        s.add_argument("--relax", choices=["none", "fixed"], default="none")
        s.add_argument("--omega-p", type=float, default=0.25)
        s.add_argument("--omega-u", type=float, default=1.0)
        s.add_argument("--log-exchange", action="store_true")
        s.add_argument("--sgf-project-increment", action="store_true",
                       help="SGF incflo.project_velocity_increment = 1: project U* - U^n + dt Gp")
        s.add_argument("--log-div", action="store_true",
                       help="log the velocity divergence next to the fringe on every exchange")
        s.add_argument("--extrap-vel", nargs="?", const="both", default="none",
                   choices=["none", "both", "ugf", "sgf", "sgf2"],
                       help="first pass: fringe velocity 2 u^n - u^{n-1} in both solvers "
                            "(sgf2: SGF only, from the last pass of the previous two steps)")
        s.add_argument("--motion", choices=["none", "rot", "osc"], default="none",
                       help="prescribed motion of the near-body block: rotation "
                            "(omega 0.1) or y-oscillation (amplitude 0.25, period 5)")
        s.add_argument("--log-flux", action="store_true",
                       help="log the net mass flux through SGF's fringe surface")
        s.add_argument("--ugf-tol", type=float, default=1e-8,
                       help="UGF linear solver tolerance (test input: 1e-5)")
    s = sp.choices["spinup"]
    s.add_argument("--name", default="spinup", help="run directory name under --out")
    s.add_argument("--from", dest="restart_from",
                   help="continue this spin-up (same dt) instead of starting at t = 0")
    s.add_argument("--change-dt", action="store_true",
                   help="with --from: continue at a different dt (sweeps restarted "
                        "from it then keep their dt)")
    s.add_argument("--dt", type=float, default=0.04)
    s.add_argument("--steps", type=int, default=4096)
    s.add_argument("--plot-every", type=int, default=0,
                   help="SGF plot / UGF output interval (default: last step only)")
    s = sp.choices["sweep"]
    s.add_argument("--spinup", help="spin-up run directory (all levels)")
    s.add_argument("--spinups", nargs="+",
                   help="one spin-up per level, each run at that level's dt, so that "
                        "no restart changes dt")
    s.add_argument("--window", type=float, default=5.12)
    s.add_argument("--steps", type=int, default=0,
                   help="run this many steps at every dt instead of a fixed window "
                        "(series name gets _s<steps>)")
    s.add_argument("--dt0", type=float, default=0.04)
    s.add_argument("--levels", type=int, default=4)
    args = p.parse_args()
    {"spinup": spinup, "sweep": sweep}[args.cmd](args)


if __name__ == "__main__":
    main()
