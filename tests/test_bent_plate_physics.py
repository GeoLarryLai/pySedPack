"""Targeted physics & geometry regression tests for 3x5 bent plates, periodic_x, and post-flow rest."""
from __future__ import annotations

import math
import numpy as np
import pytest

from pysedpack.app.state import AppState
from pysedpack.deformation import (
    BentPlateSpec,
    build_bend_plate_skeleton,
    reconstruct_bent_plate_mesh,
)
from pysedpack.timeline import run_timeline


def test_bent_plate_3x5_volume_and_periodic_x_unwrapping():
    """3x5 bonded plate matches 100% solid volume and unwraps X-only without stretching across periodic_x."""
    d_um = 240.0
    l0_m = 240e-6
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    centers_dim, sub_r_dim, info = build_bend_plate_skeleton(d_um, 5.5, q, (0.0, 0.5, 0.5), l0_m)
    assert len(centers_dim) == 15

    # Exact union volume check
    r_sub = info["sub_radius_m"]
    gamma = 1.75
    c_union = 15.0 * (4.0 / 3.0) * math.pi - 22.0 * (math.pi / 12.0) * (4.0 + gamma) * ((2.0 - gamma) ** 2)
    v_union = c_union * (r_sub ** 3)
    assert v_union == pytest.approx(info["solid_vol_m3"], rel=1e-6)

    # Wrap nodes across x=0 / x=W (W = 2.0 mm) to simulate periodic_x boundary crossing
    w_m = 2.0e-3
    d_m = 2.0e-3
    nodes_m = np.asarray(centers_dim, dtype=np.float64) * l0_m
    nodes_m[:, 0] = nodes_m[:, 0] % w_m
    spec = BentPlateSpec(
        grain_idx=0,
        sphere_ids=list(range(15)),
        mat_id=1,
        eq_radius_m=info["eq_radius_m"],
        length_m=info["length_m"],
        width_m=info["width_m"],
        thickness_m=info["thickness_m"],
        prev_binormal=info["init_binormal"].copy(),
        sub_radius_m=info["sub_radius_m"],
        solid_vol_m3=info["solid_vol_m3"],
    )
    verts_m, ang = reconstruct_bent_plate_mesh(nodes_m, spec, w_m=w_m, d_m=d_m, periodic="periodic_x")
    span_x = float(np.ptp(verts_m[:, 0]))
    assert span_x < 1.25 * info["length_m"], f"Bent plate stretched across periodic_x: span_x={span_x*1e3:.3f}mm"
    assert ang < 2.0
    assert float(np.min(verts_m[:, 2])) >= 0.0


def test_bent_plate_compaction_stability_and_post_flow_rest_decay(tmp_path):
    """Mica Flowing (periodic_x) settles without folding, stops horizontal drift in Rest 1,
    and compacts cleanly to ~60 MPa with realistic porosity > 0 and no floor penetration."""
    st = AppState(workdir=tmp_path)
    st.load_preset("mica_flowing")
    st.config["setup"]["n_grains"] = 48
    st.config["setup"]["width_mm"] = 1.6
    st.config["setup"]["depth_mm"] = 1.6
    st.config["setup"]["height_mm"] = 3.8
    st.config["setup"]["backend"] = "cpu"
    st.config["timeline"]["compaction"]["target_stress_mpa"] = 60.0
    st.config["timeline"]["target_frames"] = 22
    sim, tl = st.build_simulation()
    run = run_timeline(sim, tl)

    rest1_fr = None
    pre_comp_fr = None
    for i, fr in enumerate(run.frames):
        if fr["stage"] == "vibration" and rest1_fr is None and i > 0:
            rest1_fr = run.frames[i - 1]
        if fr["stage"] == "compaction" and pre_comp_fr is None and i > 0:
            pre_comp_fr = run.frames[i - 1]
    final_fr = run.frames[-1]

    # 1. Post-flow Rest 1 horizontal drift decayed to near zero
    assert rest1_fr is not None
    v_rest1 = np.asarray(rest1_fr["velocities_m_s"]) * 1e3
    assert float(np.mean(np.abs(v_rest1[:, 0]))) < 5.0, "Post-flow horizontal drift did not decay in Rest 1"

    # 2. Plates stayed mostly flat before compaction (no softened settling collapse)
    assert pre_comp_fr is not None
    bp_pre = pre_comp_fr["bent_plates"]
    assert float(np.mean(bp_pre["bend_angles_deg"])) < 15.0

    # 3. Compaction reached high stress with clear shortening, realistic porosity > 0, no floor penetration or ribbon stretch
    assert final_fr["stress_mpa"] >= 45.0
    assert final_fr["bed_height_mm"] < 0.85 * pre_comp_fr["bed_height_mm"]
    assert 0.05 < final_fr["porosity"] < 0.42
    bp_end = final_fr["bent_plates"]
    assert float(np.min(bp_end["vertices_m"][:, :, 2]) * 1e3) >= -0.02
    max_dx_mm = float(np.max(np.ptp(bp_end["vertices_m"][:, :, 0] * 1e3, axis=1)))
    assert max_dx_mm < 0.85, f"Periodic_x ribbon stretch detected: max_dx={max_dx_mm:.3f} mm"
