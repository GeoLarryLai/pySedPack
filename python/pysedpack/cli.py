"""Command-line interface for pySedPack.

Usage::

    pysedpack info
    pysedpack run --n-grains 2000 --json
    pysedpack benchmark --suite finney
    pysedpack thin-section --input pack.sedpack --output section.png
    pysedpack export-vtp --input pack.sedpack --output pack.vtp
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from typing import Any, Callable

LICENSE = "AGPL-3.0-or-later"
ADDONS = ("pyvista", "porespy", "openpnm", "matplotlib")
METRICS = ("porosity", "igv", "coordination_number", "permeability")


class CLIError(Exception):
    """Expected, user-facing error."""


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _import_pkg():
    try:
        return importlib.import_module("pysedpack")
    except ImportError as exc:  # pragma: no cover
        raise CLIError(f"cannot import pysedpack: {exc}") from exc


def _jsonable(obj: Any) -> Any:
    """Best-effort conversion to something json.dumps accepts."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "tolist"):  # numpy scalars / arrays
        try:
            return _jsonable(obj.tolist())
        except Exception:
            pass
    return str(obj)


def _emit_json(data: Any) -> None:
    print(json.dumps(_jsonable(data), indent=2, sort_keys=True))


def _get_metric(result: Any, name: str) -> Any:
    """Read a metric from a dict or an object (attribute or zero-arg method)."""
    if isinstance(result, dict):
        return result.get(name)
    value = getattr(result, name, None)
    if callable(value):
        try:
            value = value()
        except Exception:
            value = None
    return value


def _first_attr(obj: Any, names: tuple[str, ...]) -> Callable[..., Any] | None:
    for name in names:
        fn = getattr(obj, name, None)
        if callable(fn):
            return fn
    return None


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _check_file(path: str, label: str) -> None:
    import os

    if not os.path.isfile(path):
        raise CLIError(f"{label} file not found: {path}")


def _load_snapshot(path: str) -> tuple[Any, Any]:
    """Return (reader, latest frame) from a .sedpack snapshot."""
    _check_file(path, "input")
    try:
        from .snapshot import SedpackReader
    except ImportError as exc:
        raise CLIError(f"snapshot reader unavailable: {exc}") from exc
    try:
        reader = SedpackReader(path)
        n_frames = reader.num_frames() if callable(reader.num_frames) else reader.num_frames
        if n_frames < 1:
            raise CLIError(f"snapshot '{path}' contains no frames")
        frame = reader.read_frame(-1)
    except CLIError:
        raise
    except Exception as exc:
        raise CLIError(f"failed to load snapshot '{path}': {exc}") from exc
    return reader, frame


def _frame_arrays_m(reader: Any, frame: Any) -> tuple[Any, Any, Any]:
    import numpy as np

    l0 = float(reader.header.units.l0_m) if hasattr(reader.header, "units") else float(reader.header.l0_m)
    pos_m = np.asarray(frame.pos_f32, dtype=np.float64).reshape(-1, 3) * l0
    radii_m = np.asarray(reader.header.radii, dtype=np.float64) * l0
    mat_ids = getattr(reader.header, "mat_ids", None)
    return pos_m, radii_m, mat_ids


def _import_viz():
    try:
        return importlib.import_module("pysedpack.viz")
    except ImportError as exc:
        raise CLIError(
            f"visualisation needs optional dependencies "
            f"(matplotlib, pyvista): {exc}"
        ) from exc


# --------------------------------------------------------------------------
# info
# --------------------------------------------------------------------------
def _gpu_info(pkg: Any) -> Any:
    fn = getattr(pkg, "gpu_info", None)
    if not callable(fn):
        try:
            core = importlib.import_module("pysedpack._core")
            fn = getattr(core, "gpu_info", None)
        except ImportError:
            fn = None
    if not callable(fn):
        return None
    try:
        return fn()
    except Exception as exc:
        return {"error": str(exc)}


def cmd_info(args: argparse.Namespace) -> int:
    pkg = _import_pkg()
    try:
        importlib.import_module("pysedpack._core")
        core_ok = True
    except ImportError:
        core_ok = False

    addons: dict[str, str | None] = {}
    for name in ADDONS:
        try:
            mod = importlib.import_module(name)
            addons[name] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            addons[name] = None

    info = {
        "version": getattr(pkg, "__version__", "unknown"),
        "rust_core": core_ok,
        "gpu": _gpu_info(pkg),
        "addons": addons,
        "license": LICENSE,
    }
    if args.json:
        _emit_json(info)
        return 0

    print(f"pySedPack     : {info['version']}")
    print(f"Rust core     : {'available' if core_ok else 'NOT available'}")
    gpu = info["gpu"]
    print(f"GPU adapter   : {_fmt(gpu) if gpu else 'none detected'}")
    print("Add-ons:")
    for name, ver in addons.items():
        print(f"  {name:<11}: {ver if ver else 'not installed'}")
    print(f"License       : {LICENSE}")
    return 0


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
def cmd_run(args: argparse.Namespace) -> int:
    pkg = _import_pkg()
    from pysedpack import CompactionSchedule, Container, DepositConfig, GrainSpec, Simulation

    shape_map = {
        "sphere": "sphere",
        "clump": "angular",
        "polyhedron": "polyhedron",
    }
    mode_map = {
        "rigid": "none",
        "plastic": "contact",
        "bonded": "bonded",
    }
    grain_shape = shape_map.get(args.shape, "sphere")
    ductile_mode = mode_map.get(args.ductile_mode, "none")

    grains = []
    df = float(args.ductile_fraction)
    if df <= 0.0:
        grains.append(GrainSpec(name="quartz", fraction=1.0, d50_um=args.d50_um, shape=grain_shape))
    elif df >= 1.0:
        grains.append(
            GrainSpec(
                name="ductile",
                fraction=1.0,
                d50_um=args.d50_um,
                shape=grain_shape,
                youngs_gpa=10.0,
                ductile_mode=ductile_mode if ductile_mode != "none" else "bonded",
                yield_mpa=15.0,
            )
        )
    else:
        grains.append(GrainSpec(name="quartz", fraction=1.0 - df, d50_um=args.d50_um, shape=grain_shape))
        grains.append(
            GrainSpec(
                name="ductile",
                fraction=df,
                d50_um=args.d50_um,
                shape="sphere" if grain_shape == "polyhedron" else grain_shape,
                youngs_gpa=10.0,
                ductile_mode=ductile_mode if ductile_mode != "none" else "bonded",
                yield_mpa=15.0,
            )
        )

    container = Container.box(
        width_mm=args.width_mm,
        depth_mm=args.width_mm,
        height_mm=args.height_mm,
        lateral="fixed",
    )
    compact = (
        CompactionSchedule(target_stress_mpa=args.stress_mpa)
        if args.stress_mpa and args.stress_mpa > 0.0
        else None
    )
    sim = Simulation(
        grains=grains,
        container=container,
        n_grains=args.n_grains,
        seed=int(args.seed) if args.seed is not None else 42,
        backend=args.backend,
    )
    run = sim.run(
        deposit=DepositConfig(),
        compact=compact,
        n_steps=args.n_steps,
        snapshot_path=args.output_snapshot,
    )
    summary = {
        "n_grains": args.n_grains,
        "backend": run.active_backend,
        "porosity": run.summary.porosity,
        "igv": run.metrics.get("igv", run.summary.porosity) if isinstance(run.metrics, dict) else run.summary.porosity,
        "coordination_number": run.metrics.get("coordination_number", 0.0) if isinstance(run.metrics, dict) else 0.0,
        "bond_stats": list(run.bond_stats),
        "n_polyhedra": run.n_polyhedra,
    }
    if args.json:
        _emit_json(summary)
    else:
        print(f"pySedPack run complete (backend={summary['backend']})")
        print(f"  porosity            : {summary['porosity']:.4f}")
        print(f"  IGV                 : {summary['igv']:.4f}")
        print(f"  coordination_number : {summary['coordination_number']:.2f}")
    return 0

# --------------------------------------------------------------------------
# benchmark
# --------------------------------------------------------------------------
SUITES = ("finney", "ferguson", "dpmp", "poroperm")


def cmd_benchmark(args: argparse.Namespace) -> int:
    _import_pkg()
    try:
        bench = importlib.import_module("pysedpack.benchmarks")
    except ImportError as exc:
        raise CLIError(f"benchmarks module unavailable: {exc}") from exc

    names = SUITES if args.suite == "all" else (args.suite,)
    results: dict[str, Any] = {}
    failed = False
    for name in names:
        fn = getattr(bench, "run_suite", None)
        try:
            if callable(fn):
                results[name] = fn(name)
            else:
                specific = getattr(bench, f"run_{name}", None)
                if not callable(specific):
                    raise CLIError(f"no benchmark runner for suite '{name}'")
                results[name] = specific()
        except Exception as exc:
            failed = True
            results[name] = {"error": str(exc)}

    if args.json:
        _emit_json(results)
    else:
        for name, res in results.items():
            print(f"[{name}]")
            if isinstance(res, dict):
                for k, v in res.items():
                    print(f"  {k}: {_fmt(v)}")
            else:
                print(f"  {_fmt(res)}")
    return 1 if failed else 0


# --------------------------------------------------------------------------
# thin-section / export-vtp
# --------------------------------------------------------------------------
def cmd_thin_section(args: argparse.Namespace) -> int:
    reader, frame = _load_snapshot(args.input)
    _import_viz()
    from .viz import plot_virtual_thin_section

    pos_m, radii_m, mat_ids = _frame_arrays_m(reader, frame)
    axis = {"x": "x", "y": "y", "z": "z"}.get(str(args.axis).lower(), "y")
    kwargs: dict[str, Any] = {"slice_axis": axis}
    if args.pos_mm is not None:
        kwargs["slice_pos_m"] = float(args.pos_mm) * 1e-3
    try:
        import matplotlib
        matplotlib.use("Agg")
        fig, _ax, _phi = plot_virtual_thin_section(pos_m, radii_m, mat_ids, **kwargs)
        fig.savefig(args.output, dpi=args.dpi)
    except Exception as exc:
        raise CLIError(f"thin-section rendering failed: {exc}") from exc
    print(f"wrote {args.output}")
    return 0


def cmd_export_vtp(args: argparse.Namespace) -> int:
    reader, _frame = _load_snapshot(args.input)
    try:
        reader.to_vtp(args.output, -1)
    except Exception as exc:
        raise CLIError(f"VTP export failed: {exc}") from exc
    print(f"wrote {args.output}")
    return 0


# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pysedpack",
        description="pySedPack: sediment packing, compaction and "
        "virtual thin-section toolkit.",
        epilog=f"License: {LICENSE}",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p = sub.add_parser("info", help="show version, core, GPU, add-ons, license")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("run", help="run a quick settling/compaction simulation")
    p.add_argument("--n-grains", type=int, default=1000, help="number of grains (default: 1000)")
    p.add_argument("--d50-um", type=float, default=200.0, help="median grain diameter in um (default: 200)")
    p.add_argument("--width-mm", type=float, default=2.0, help="box width in mm (default: 2)")
    p.add_argument("--height-mm", type=float, default=4.0, help="box height in mm (default: 4)")
    p.add_argument("--stress-mpa", type=float, default=0.0, help="vertical effective stress in MPa; 0 = settling only")
    p.add_argument("--ductile-fraction", type=float, default=0.0, help="ductile grain fraction, 0..1 (default: 0)")
    p.add_argument("--ductile-mode", choices=("rigid", "plastic", "bonded"), default="rigid", help="ductile grain behaviour (default: rigid)")
    p.add_argument("--shape", choices=("sphere", "clump", "polyhedron"), default="sphere", help="grain shape (default: sphere)")
    p.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="auto", help="compute backend (default: auto)")
    p.add_argument("--n-steps", type=int, default=20000, help="settling steps (default: 20000)")
    p.add_argument("--seed", type=int, default=None, help="random seed for reproducibility")
    p.add_argument("--output-snapshot", metavar="PATH", default=None, help="write final state to a .sedpack file")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("benchmark", help="run built-in validation benchmarks")
    p.add_argument("--suite", choices=("all",) + SUITES, default="all", help="benchmark suite (default: all)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("thin-section", help="render a virtual blue-epoxy thin section PNG")
    p.add_argument("--input", required=True, help="input .sedpack snapshot")
    p.add_argument("--output", required=True, help="output PNG path")
    p.add_argument("--axis", choices=("x", "y", "z"), default="z", help="slice normal axis (default: z)")
    p.add_argument("--pos-mm", type=float, default=None, help="slice position in mm (default: mid-plane)")
    p.add_argument("--dpi", type=int, default=300, help="output resolution (default: 300)")
    p.set_defaults(func=cmd_thin_section)

    p = sub.add_parser("export-vtp", help="export a snapshot as VTK PolyData (.vtp)")
    p.add_argument("--input", required=True, help="input .sedpack snapshot")
    p.add_argument("--output", required=True, help="output .vtp path")
    p.set_defaults(func=cmd_export_vtp)

    return parser


def _validate(args: argparse.Namespace) -> None:
    if args.command == "run":
        if args.n_grains <= 0:
            raise CLIError("--n-grains must be positive")
        for flag in ("d50_um", "width_mm", "height_mm"):
            if getattr(args, flag) <= 0:
                raise CLIError(f"--{flag.replace('_', '-')} must be positive")
        if args.stress_mpa < 0:
            raise CLIError("--stress-mpa must be >= 0")
        if not 0.0 <= args.ductile_fraction <= 1.0:
            raise CLIError("--ductile-fraction must be between 0 and 1")
    elif args.command == "thin-section" and args.dpi <= 0:
        raise CLIError("--dpi must be positive")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # argparse exits on --help / bad usage
        code = exc.code
        return code if isinstance(code, int) else (0 if code is None else 2)

    if not getattr(args, "func", None):
        parser.print_help(sys.stderr)
        return 2

    try:
        _validate(args)
        return int(args.func(args))
    except CLIError as exc:
        print(f"pysedpack: error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("pysedpack: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # last-resort guard
        print(f"pysedpack: unexpected error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
