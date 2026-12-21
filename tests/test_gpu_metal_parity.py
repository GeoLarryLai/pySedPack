"""Hardware GPU (Apple Silicon Metal / Vulkan / DX12) parity test — auto-skipped when no GPU adapter is present."""

from __future__ import annotations

import numpy as np
import pytest

import pysedpack as sp
from pysedpack import _core

_ADAPTER = _core.probe_gpu_adapter()
_HAS_HW_GPU = _ADAPTER is not None and bool(_ADAPTER[3])


@pytest.mark.skipif(not _HAS_HW_GPU, reason="No hardware GPU adapter available on this host")
def test_gpu_metal_parity_smoke():
    """Verify hardware GPU adapter selection and parity against Rayon CPU f32."""
    assert _core.should_use_gpu("auto", 2500, False, False) is True
    sim_cpu = sp.Simulation(
        grains=[sp.GrainSpec.sphere(d50_um=250.0)],
        container=sp.Container.box(width_mm=2.5, depth_mm=2.5, height_mm=3.5),
        n_grains=32,
        backend="cpu",
        precision="f32",
        seed=42,
    )
    sim_gpu = sp.Simulation(
        grains=[sp.GrainSpec.sphere(d50_um=250.0)],
        container=sp.Container.box(width_mm=2.5, depth_mm=2.5, height_mm=3.5),
        n_grains=32,
        backend="gpu",
        precision="f32",
        seed=42,
    )
    r_cpu = sim_cpu.run(n_steps=200)
    r_gpu = sim_gpu.run(n_steps=200)
    assert np.allclose(r_cpu.positions_m, r_gpu.positions_m, atol=1e-5)
