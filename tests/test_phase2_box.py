"""Phase 2 box verification tests: GPU wiring, Tier-B bonds, sphero-polyhedra, CLI, notebooks, benchmarks, README."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

import pysedpack
from pysedpack import (
    CompactionSchedule,
    Container,
    DepositConfig,
    FluidSpec,
    GrainSpec,
    Simulation,
    _core,
    gpu_info,
    make_ductile_lithic_clump,
    run_benchmark_suite,
    run_dpmp_benchmark,
)
from pysedpack.cli import main as cli_main

ROOT = Path(__file__).resolve().parents[1]


def test_wgsl_naga_validates_all_8_kernels():
    _core.validate_wgsl_with_naga()


def test_gpu_python_wiring_auto_fallback_and_explicit_gpu_error():
    eng_auto = _core.Engine(
        l0_m=1e-3, rho0_kg_m3=2650.0, e0_pa=1e7,
        width=5.0, depth=5.0, height=5.0,
        backend="auto",
    )
    eng_auto.add_material(1.0, 0.25, 0.3, 0.05, 0.5, 1.0)
    eng_auto.add_sphere((2.5, 2.5, 2.0), (0.0, 0.0, 0.0), 0.5, 0, True)
    eng_auto.step_n(10, 0.002)
    assert eng_auto.active_backend() in ("cpu", "gpu")

    info = gpu_info()
    if info is None:
        eng_gpu = _core.Engine(
            l0_m=1e-3, rho0_kg_m3=2650.0, e0_pa=1e7,
            width=5.0, depth=5.0, height=5.0,
            backend="gpu",
        )
        eng_gpu.add_material(1.0, 0.25, 0.3, 0.05, 0.5, 1.0)
        eng_gpu.add_sphere((2.5, 2.5, 2.0), (0.0, 0.0, 0.0), 0.5, 0, True)
        with pytest.raises(RuntimeError, match="GPU"):
            eng_gpu.step_n(5, 0.002)


def test_tier_b_bonded_ductile_cluster_engine_and_simulation():
    # Direct Engine API test
    eng = _core.Engine(
        l0_m=1e-3, rho0_kg_m3=2650.0, e0_pa=1e7,
        width=10.0, depth=10.0, height=10.0,
        backend="cpu",
    )
    eng.add_material(1.0, 0.25, 0.3, 0.05, 0.5, 1.0)
    s0 = eng.add_sphere((4.0, 5.0, 3.0), (0.0, 0.0, 0.0), 0.5, 0, True)
    s1 = eng.add_sphere((5.0, 5.0, 3.0), (0.0, 0.0, -2.0), 0.5, 0, True)
    s2 = eng.add_sphere((6.0, 5.0, 3.0), (0.0, 0.0, 0.0), 0.5, 0, True)
    n_added = eng.add_bonded_cluster(
        [s0, s1, s2],
        cluster_id=1,
        normal_stiffness=50.0,
        shear_stiffness=25.0,
        radius_multiplier=0.8,
        tensile_strength=100.0,
        shear_strength=100.0,
        yield_moment_stress=1.0,
        damping_ratio=0.1,
        breakable=False,
        max_dist_factor=1.2,
    )
    assert n_added == 2
    eng.step_n(50, 0.002)
    total, intact, yielded, broken = eng.bond_stats()
    assert total == 2 and intact == 2 and broken == 0

    # High-level Simulation API with ductile_mode="bonded"
    tpl = make_ductile_lithic_clump(250e-6, n_subspheres=5, seed=7)
    assert tpl.local_offsets_m.shape == (5, 3)

    sim = Simulation(
        grains=[
            GrainSpec.sphere(name="quartz", fraction=0.7, d50_um=250.0),
            GrainSpec(
                name="soft_lithic",
                fraction=0.3,
                d50_um=250.0,
                shape="sphere",
                youngs_gpa=10.0,
                ductile_mode="bonded",
                yield_mpa=15.0,
            ),
        ],
        container=Container.box(width_mm=2.5, depth_mm=2.5, height_mm=4.0, lateral="fixed"),
        n_grains=12,
        seed=42,
        backend="auto",
    )
    run = sim.run(deposit=DepositConfig(), n_steps=100)
    assert run.bond_stats[0] > 0
    assert np.isfinite(run.summary.porosity)


def test_cpu_sphero_polyhedra_engine_and_simulation():
    eng = _core.Engine(
        l0_m=1e-3, rho0_kg_m3=2650.0, e0_pa=1e7,
        width=8.0, depth=8.0, height=8.0,
        gravity=(0.0, 0.0, -9.81e-3),
        backend="auto",
    )
    eng.add_material(10.0, 0.25, 0.4, 0.05, 0.4, 1.0)
    eng.add_polyhedron_cuboid((0.4, 0.4, 0.4), 0.08, (2.0, 2.0, 2.0), 0)
    eng.add_polyhedron_octahedron(0.45, 0.08, (4.0, 2.0, 2.5), 0)
    eng.add_polyhedron_clast(0.5, 0.10, 12, 99, (6.0, 2.0, 2.0), 0)
    assert eng.n_polyhedra() == 3
    assert eng.active_backend() == "cpu"  # gracefully routes polyhedra to CPU
    eng.step_n(120, 0.005)
    pos = np.asarray(eng.polyhedra_positions())
    assert pos.shape == (3, 3)
    assert np.all(np.isfinite(pos))
    assert np.all(pos[:, 2] > 0.0)

    # High-level Simulation API with shape="polyhedron" (no NotImplementedError!)
    sim = Simulation(
        grains=[
            GrainSpec(
                name="angular_quartz",
                fraction=1.0,
                d50_um=300.0,
                shape="polyhedron",
                n_faces=12,
                rounding_ratio=0.10,
            )
        ],
        container=Container.box(width_mm=2.5, depth_mm=2.5, height_mm=4.0, lateral="fixed"),
        n_grains=8,
        seed=11,
        backend="auto",
    )
    run = sim.run(deposit=DepositConfig(), n_steps=80)
    assert run.n_polyhedra == 8
    assert np.isfinite(run.summary.porosity)


def test_benchmarks_and_dpmp():
    dpmp = run_dpmp_benchmark()
    assert dpmp["passed"] is True
    suite = run_benchmark_suite("all")
    assert all(v["passed"] for v in suite.values())


def test_cli_subcommands(capsys):
    rc_info = cli_main(["info"])
    assert rc_info == 0
    out_info = capsys.readouterr().out
    assert "pysedpack" in out_info.lower() or "0.1.0" in out_info

    rc_bench = cli_main(["benchmark", "--suite", "all", "--json"])
    assert rc_bench == 0
    bench_json = json.loads(capsys.readouterr().out)
    assert isinstance(bench_json, dict)

    rc_run = cli_main(["run", "--n-grains", "8", "--width-mm", "2.5", "--height-mm", "4.0", "--json"])
    assert rc_run == 0
    run_out = capsys.readouterr().out
    assert "porosity" in run_out


def test_notebooks_valid_json_and_python_syntax():
    nb_dir = ROOT / "notebooks"
    expected = [
        "01_settling_and_packing.ipynb",
        "02_compaction_and_ductile_deformation.ipynb",
        "03_thin_section_and_poroperm.ipynb",
    ]
    for name in expected:
        p = nb_dir / name
        assert p.exists(), f"missing notebook {name}"
        nb = json.loads(p.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 4
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 2
        for cell in code_cells:
            src = "".join(cell["source"])
            # Filter out IPython magics if any before ast.parse
            cleaned = "\n".join(line for line in src.splitlines() if not (line.lstrip().startswith("!") or line.lstrip().startswith("%%") or line.lstrip().startswith("%matplotlib")))
            ast.parse(cleaned)


def test_readme_rules_and_verified_references():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "AGPL-3.0-or-later" in readme
    assert "pip install pysedpack[" not in readme
    assert "Discrete Element Method (DEM)" in readme
    assert "Intergranular Volume (IGV)" in readme
    assert "https://doi.org/10.1016/j.ijrmms.2004.09.011" in readme  # Potyondy & Cundall 2004
    assert "https://doi.org/10.1306/051204740933" in readme  # Ferguson & Church 2004
    assert "https://doi.org/10.1109/56.2083" in readme  # Gilbert, Johnson & Keerthi 1988
    assert "https://archives.datapages.com/data/gcags/data/020/020001/0303.htm" in readme  # Berg 1970
