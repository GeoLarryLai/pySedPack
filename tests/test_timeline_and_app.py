"""Tests for multi-track timeline runner, deposition modes, and FastAPI browser app."""

from __future__ import annotations

import struct

import numpy as np
import pytest
from fastapi.testclient import TestClient

import pysedpack as sp
from pysedpack.app import create_app
from pysedpack.timeline import (
    CompactionTrack,
    FlowTrack,
    SettlingTrack,
    TimelineCancelled,
    TimelineConfig,
    VibrationTrack,
    build_segments,
    run_timeline,
)


def test_deposit_config_modes():
    d = sp.DepositConfig(distribution_mode="fining_upward", release_mode="continuous", release_rate_per_s=500.0)
    assert d.distribution_mode == "fining_upward"
    assert d.release_mode == "continuous"
    with pytest.raises(ValueError):
        sp.DepositConfig(distribution_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sp.DepositConfig(release_mode="invalid")  # type: ignore[arg-type]


def test_timeline_segments_and_validation():
    tl = TimelineConfig(
        settling=SettlingTrack(t_start=0.0, t_end=0.10),
        flow=FlowTrack(enabled=True, t_start=0.0, t_end=0.08, velocity_m_s=0.2),
        vibration=VibrationTrack(enabled=True, t_start=0.10, t_end=0.14),
        compaction=CompactionTrack(enabled=True, t_start=0.14, t_end=0.22, target_stress_mpa=20.0),
    )
    segs = build_segments(tl)
    assert len(segs) == 4
    assert segs[0].settling and segs[0].flow
    assert segs[1].settling and not segs[1].flow
    assert segs[2].vibration
    assert segs[3].compaction

    bad = TimelineConfig(
        settling=SettlingTrack(t_start=0.0, t_end=0.15, release_mode="continuous"),
        compaction=CompactionTrack(enabled=True, t_start=0.10, t_end=0.25),
    )
    with pytest.raises(ValueError, match="Continuous release"):
        bad.validate()


def test_run_timeline_batch_and_continuous(tmp_path):
    grains = [
        sp.GrainSpec.sphere(name="quartz", fraction=0.7, d50_um=300.0, sorting_phi=0.3),
        sp.GrainSpec.sphere(name="fine", fraction=0.3, d50_um=180.0, sorting_phi=0.2),
    ]
    box = sp.Container.box(width_mm=2.5, depth_mm=2.5, height_mm=4.5, lateral="fixed")
    sim = sp.Simulation(grains=grains, container=box, fluid=sp.FluidSpec.water(), n_grains=40, backend="cpu", seed=7)

    # Batch + fining upward + vibration + compaction
    tl_batch = TimelineConfig(
        settling=SettlingTrack(t_start=0.0, t_end=0.06, distribution_mode="fining_upward", release_mode="batch"),
        flow=FlowTrack(enabled=True, t_start=0.0, t_end=0.05, flow="uniform", velocity_m_s=0.1),
        vibration=VibrationTrack(enabled=True, t_start=0.06, t_end=0.09, amplitude_g=1.5, frequency_hz=50.0),
        compaction=CompactionTrack(enabled=True, t_start=0.09, t_end=0.15, target_stress_mpa=10.0, ramp_steps=10),
        target_frames=16,
        max_steps_per_stage=200,
    )
    stages_seen: list[tuple[int, int]] = []
    run = run_timeline(
        sim,
        tl_batch,
        snapshot_path=tmp_path / "batch.sedpack",
        progress_cb=lambda sk, sK, n, N, msg: stages_seen.append((sk, sK)),
    )
    assert len(run.frames) >= 12
    assert (tmp_path / "batch.sedpack").is_file()
    assert len(stages_seen) > 0
    assert run.compaction_history

    # Continuous release + layered
    tl_cont = TimelineConfig(
        settling=SettlingTrack(t_start=0.0, t_end=0.08, distribution_mode="layered", release_mode="continuous", release_rate_per_s=600.0),
        compaction=CompactionTrack(enabled=False),
        target_frames=14,
        max_steps_per_stage=200,
    )
    run_c = run_timeline(sim, tl_cont)
    assert len(run_c.frames) >= 10
    # Early frame has fewer particles than final frame
    assert run_c.frames[0]["positions_m"].shape[0] <= run_c.frames[-1]["positions_m"].shape[0]


def test_run_timeline_cancel():
    sim = sp.Simulation(
        grains=[sp.GrainSpec.sphere(d50_um=250.0)],
        container=sp.Container.box(width_mm=2.5, depth_mm=2.5, height_mm=4.5),
        n_grains=25,
        backend="cpu",
        seed=1,
    )
    tl = TimelineConfig(
        settling=SettlingTrack(t_start=0.0, t_end=0.08),
        compaction=CompactionTrack(enabled=False),
        target_frames=10,
        max_steps_per_stage=200,
    )
    calls = 0

    def _cancel() -> bool:
        nonlocal calls
        calls += 1
        return calls >= 2

    with pytest.raises(TimelineCancelled):
        run_timeline(sim, tl, cancel_check=_cancel)


def test_fastapi_app_end_to_end(tmp_path):
    app = create_app(workdir=tmp_path)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/logo.png").status_code == 200

    st = client.get("/api/state").json()
    assert st["config"]["preset_id"] == "mature_quartz"
    assert len(st["presets"]) == 3

    # Switch preset & undo/redo/reset
    st2 = client.post("/api/preset/mica_flowing").json()
    assert st2["config"]["preset_id"] == "mica_flowing"
    assert len(st2["undo"]) == 1

    u = client.post("/api/undo").json()
    assert u["state"]["config"]["preset_id"] == "mature_quartz"
    r = client.post("/api/redo").json()
    assert r["state"]["config"]["preset_id"] == "mica_flowing"

    # Configure fast small run for test speed
    cfg = r["state"]["config"]
    cfg["setup"]["n_grains"] = 36
    cfg["setup"]["backend"] = "cpu"
    cfg["timeline"]["target_frames"] = 14
    cfg["timeline"]["max_steps_per_stage"] = 180
    cfg["timeline"]["compaction"]["ramp_steps"] = 10
    client.post("/api/config", json={**cfg, "_undo_label": "Test fast run"})

    # Run synchronously via job endpoint
    job_res = client.post("/api/run", json={"sync": True}).json()
    job = job_res["job"]
    assert job["state"] == "done"
    assert job["stage_k"] == job["stage_K"]

    # Check binary frames + metadata
    meta = client.get("/api/frames/meta").json()
    assert meta["n_frames"] >= 10
    assert meta["n_particles"] > 0

    bin_res = client.get("/api/frames.bin")
    assert bin_res.status_code == 200
    raw = bin_res.content
    magic, ver, n_p, n_f, stride = struct.unpack_from("<4sIIII", raw, 0)
    assert magic == b"SEDP"
    assert ver == 2
    assert n_p == meta["n_particles"]
    assert n_f == meta["n_frames"]
    assert stride == 9
    assert meta["poly_meshes"] is not None
    n_bent = (meta.get("deform") or {}).get("bent", {}).get("n_plates", 0)
    assert len(meta["poly_meshes"]["meshes"]) + n_bent == 36
    pad = (4 - ((n_p * 2) % 4)) % 4
    expected_len = 20 + n_p * 4 + n_p * 2 + pad + n_f * n_p * stride * 4
    assert len(raw) == expected_len

    # Check poroperm & exports
    pp = client.post("/api/poroperm", json={"use_pnm": False}).json()
    assert 0.0 < pp["porosity"] < 1.0
    assert client.post("/api/export/csv").status_code == 200
    assert client.post("/api/export/vtp").status_code == 200
    assert client.post("/api/export/sedpack").status_code == 200

    # Cancel endpoint on finished job returns cleanly
    assert client.post(f"/api/jobs/{job['id']}/cancel").status_code == 200


def test_tab3_track_toggle_and_drag_persistence(tmp_path):
    """Toggling a track ON and immediately dragging/resizing its clip persists to /api/state and /api/run."""
    app = create_app(workdir=tmp_path)
    client = TestClient(app)

    st0 = client.get("/api/state").json()
    assert st0["config"]["timeline"]["flow"]["enabled"] is False

    # Step 1: toggle Flow track ON
    cfg1 = st0["config"]
    cfg1["timeline"]["flow"]["enabled"] = True
    st1 = client.post("/api/config", json={**cfg1, "_undo_label": "Toggle Fluid Flow"}).json()
    assert st1["config"]["timeline"]["flow"]["enabled"] is True

    # Step 2: immediately drag/resize Flow clip window
    cfg2 = st1["config"]
    cfg2["timeline"]["flow"]["t_start"] = 0.02
    cfg2["timeline"]["flow"]["t_end"] = 0.11
    cfg2["setup"]["n_grains"] = 24
    cfg2["setup"]["backend"] = "cpu"
    cfg2["timeline"]["target_frames"] = 12
    cfg2["timeline"]["max_steps_per_stage"] = 120
    cfg2["timeline"]["compaction"]["ramp_steps"] = 8
    st2 = client.post("/api/config", json={**cfg2, "_undo_label": "Edit flow timing"}).json()
    assert st2["config"]["timeline"]["flow"]["enabled"] is True
    assert st2["config"]["timeline"]["flow"]["t_start"] == pytest.approx(0.02)
    assert st2["config"]["timeline"]["flow"]["t_end"] == pytest.approx(0.11)

    # Confirm GET /api/state reflects persisted values
    st_check = client.get("/api/state").json()
    assert st_check["config"]["timeline"]["flow"]["enabled"] is True
    assert st_check["config"]["timeline"]["flow"]["t_start"] == pytest.approx(0.02)
    assert st_check["config"]["timeline"]["flow"]["t_end"] == pytest.approx(0.11)

    # Run simulation and verify flow track is active in recorded metadata
    job_res = client.post("/api/run", json={"sync": True}).json()
    assert job_res["job"]["state"] == "done"
    meta = client.get("/api/frames/meta").json()
    assert meta["timeline"]["flow"]["enabled"] is True
    assert meta["timeline"]["flow"]["t_start"] == pytest.approx(0.02)
    assert meta["timeline"]["flow"]["t_end"] == pytest.approx(0.11)

    # Undo restores prior timing, Redo restores dragged timing
    u = client.post("/api/undo").json()
    assert u["state"]["config"]["timeline"]["flow"]["t_start"] != pytest.approx(0.02)
    r = client.post("/api/redo").json()
    assert r["state"]["config"]["timeline"]["flow"]["t_start"] == pytest.approx(0.02)


def test_presets_defaults_and_real_physics_continuous_settling(tmp_path):
    """All 3 presets default to random + continuous + irregular polyhedra (~320 grains),
    and run_timeline advances honest physics time with 100% continuous entry and real bed settling."""
    from pysedpack.app.presets import get_preset, PRESETS
    from pysedpack.app.state import AppState

    for pid in ("mature_quartz", "mica_still", "mica_flowing"):
        p = get_preset(pid)
        assert p["setup"]["n_grains"] >= 300
        assert p["timeline"]["settling"]["enabled"] is True
        assert p["timeline"]["settling"]["distribution_mode"] == "random"
        assert p["timeline"]["settling"]["release_mode"] == "continuous"
        assert all(g["shape"] == "polyhedron" for g in p["grains"])
        assert all(g.get("habit") for g in p["grains"])

    # Run Mica Flowing with 60 irregular quartz + platy mica grains for full real settling physics
    st = AppState(workdir=tmp_path)
    st.load_preset("mica_flowing")
    st.config["setup"]["n_grains"] = 60
    st.config["setup"]["backend"] = "cpu"
    st.config["timeline"]["target_frames"] = 20
    st.config["timeline"]["compaction"]["ramp_steps"] = 20

    sim, tl = st.build_simulation()
    run = run_timeline(sim, tl)
    assert len(run.frames) >= 16

    # 1. Honest physics clock: timeline_t_s == time_s on every frame, and real settling >= 0.18 s
    for fr in run.frames:
        assert fr["timeline_t_s"] == pytest.approx(fr["time_s"], abs=1e-9)
    settling_frames = [fr for fr in run.frames if fr["stage"] == "settling"]
    assert settling_frames, "Expected settling frames"
    assert settling_frames[-1]["time_s"] >= 0.18, f"Expected real settling >= 0.18 s, got {settling_frames[-1]['time_s']}"

    # 2. 100% continuous grain entry & real settling onto lower bed BEFORE vibration/compaction
    fr0 = settling_frames[0]
    n_bent_0 = len(fr0["bent_plates"]["mat_ids"]) if fr0.get("bent_plates") else 0
    n_poly_0 = len(fr0["polyhedra"]["centers_m"]) if fr0.get("polyhedra") else 0
    n_grains_0 = (n_bent_0 + n_poly_0) if (n_bent_0 or n_poly_0) else fr0["positions_m"].shape[0]
    assert n_grains_0 < 60
    end_settle_pos = settling_frames[-1]["positions_m"]
    n_poly_end = len((settling_frames[-1].get("polyhedra") or {}).get("centers_m", []))
    n_bent_end = len((settling_frames[-1].get("bent_plates") or {}).get("mat_ids", []))
    assert n_poly_end + n_bent_end == 60
    h_m = run.container.height_mm * 1e-3
    median_z_settled = float(np.median(end_settle_pos[:, 2]))
    assert median_z_settled < 0.35 * h_m, f"Grains did not settle into lower bed: median_z={median_z_settled*1e3:.2f} mm"

    # 3. Irregular polyhedra shapes + habits flow through state.py -> frames_meta
    st.store_run(run)
    assert st.frames_meta is not None
    pm = st.frames_meta["poly_meshes"]
    n_bent_m = (st.frames_meta.get("deform") or {}).get("bent", {}).get("n_plates", 0)
    assert pm is not None and len(pm["meshes"]) + n_bent_m == 60
    habits = {m["h"] for m in pm["meshes"]}
    assert "subangular" in habits and ("platy" in habits or n_bent_m > 0)

    # 4. Bed-only porosity (no 0.95 empty-box mismatch) & smooth compaction stress
    final_phi = run.frames[-1]["porosity"]
    assert np.isfinite(final_phi) and 0.10 < final_phi < 0.75
    comp_stresses = [fr["stress_mpa"] for fr in run.frames if fr["stage"] == "compaction"]
    if len(comp_stresses) >= 3:
        assert all(s >= 0.0 for s in comp_stresses)


def test_video_export_validation_and_360p_combined_and_separate_zip(tmp_path):
    """Validate VideoExportOptions and verify real 360p combined MP4 + separate-parts ZIP via ffprobe."""
    import json
    import shutil
    import subprocess
    import zipfile
    from pysedpack.app.video_export import VideoExportOptions

    # Validation checks
    opts_default = VideoExportOptions.from_dict({})
    assert opts_default.resolution == "720p"
    assert opts_default.dimensions() == (1280, 720)
    assert opts_default.fps == 15

    with pytest.raises(ValueError, match="Unsupported resolution"):
        VideoExportOptions.from_dict({"resolution": "4k"})
    with pytest.raises(ValueError, match="Select at least one part"):
        VideoExportOptions.from_dict({"output_mode": "separate", "parts": []})

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not installed")

    app = create_app(workdir=tmp_path)
    client = TestClient(app)

    # Fast small simulation
    cfg = client.get("/api/state").json()["config"]
    cfg["setup"]["n_grains"] = 30
    cfg["setup"]["backend"] = "cpu"
    cfg["timeline"]["flow"]["enabled"] = True
    cfg["timeline"]["target_frames"] = 10
    cfg["timeline"]["max_steps_per_stage"] = 120
    cfg["timeline"]["compaction"]["ramp_steps"] = 8
    client.post("/api/config", json={**cfg, "_undo_label": "Export test setup"})
    run_res = client.post("/api/run", json={"sync": True}).json()
    assert run_res["job"]["state"] == "done"

    def _ffprobe_stream(path):
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,width,height,nb_frames",
                "-of", "json", str(path),
            ],
            text=True,
        )
        return json.loads(out)["streams"][0]

    # 1. Combined 360p MP4 (Equal 1:1:1 pacing, Dark theme, Grain Size coloring)
    exp1 = client.post(
        "/api/export-video",
        json={
            "sync": True,
            "resolution": "360p",
            "fps": 15,
            "pacing": "equal",
            "output_mode": "combined",
            "layout": "3d_2d_plots",
            "camera_preset": "iso",
            "turntable_deg": 45,
            "theme": "dark",
            "color_by": "grain_size",
            "show_flow_arrows": True,
            "max_frames": 8,
        },
    ).json()
    job1 = exp1["job"]
    assert job1["state"] == "done", job1.get("error")
    dl1 = client.get(f"/api/export-video/{job1['id']}/download")
    assert dl1.status_code == 200
    mp4_path = tmp_path / "combined_360p.mp4"
    mp4_path.write_bytes(dl1.content)
    s1 = _ffprobe_stream(mp4_path)
    assert s1["codec_name"] == "h264"
    assert int(s1["width"]) == 640
    assert int(s1["height"]) == 360
    assert int(s1["nb_frames"]) >= 4

    # 2. Separate MP4s ZIP (3D + 2D at 360p)
    exp2 = client.post(
        "/api/export-video",
        json={
            "sync": True,
            "resolution": "360p",
            "fps": 15,
            "pacing": "realtime",
            "output_mode": "separate",
            "parts": ["3d", "2d"],
            "camera_preset": "front",
            "theme": "light",
            "color_by": "elevation",
            "max_frames": 6,
        },
    ).json()
    job2 = exp2["job"]
    assert job2["state"] == "done", job2.get("error")
    dl2 = client.get(f"/api/export-video/{job2['id']}/download")
    assert dl2.status_code == 200
    zip_path = tmp_path / "separate_360p.zip"

def test_five_metric_timeline_csv_and_concept_b_plots(tmp_path):
    """Verify all 5 metric families (porosity, permeability_md, bed_h, shaking a, triaxial stress)
    flow through run_timeline -> frames_meta -> CSV export -> Concept B 5-subplot renderer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pysedpack.app.video_export import _draw_stacked_plots, _theme_tokens

    app = create_app(workdir=tmp_path)
    client = TestClient(app)

    cfg = client.get("/api/state").json()["config"]
    cfg["setup"]["n_grains"] = 30
    cfg["setup"]["backend"] = "cpu"
    cfg["timeline"]["target_frames"] = 12
    cfg["timeline"]["max_steps_per_stage"] = 120
    cfg["timeline"]["compaction"]["ramp_steps"] = 8
    client.post("/api/config", json={**cfg, "_undo_label": "5-metric test"})
    run_res = client.post("/api/run", json={"sync": True}).json()
    assert run_res["job"]["state"] == "done"

    meta = client.get("/api/frames/meta").json()
    frames_meta = meta["frames"]
    assert len(frames_meta) >= 5
    for key in ("porosity", "permeability_md", "bed_height_mm", "accel_x_g", "accel_z_g", "stress_x_mpa", "stress_y_mpa", "stress_z_mpa"):
        assert key in frames_meta[-1], f"Missing {key} in frames_meta"

    csv_resp = client.post("/api/export/csv")
    assert csv_resp.status_code == 200
    header = csv_resp.text.splitlines()[0].split(",")
    for col in ("permeability_md", "accel_x_g", "accel_z_g", "stress_x_mpa", "stress_y_mpa", "stress_z_mpa"):
        assert col in header, f"Missing {col} in CSV header"

    # Verify _draw_stacked_plots produces 5 unmerged subplots with log-scale permeability on axis 1
    fig = plt.figure(figsize=(8, 10), dpi=100)
    try:
        gs = fig.add_gridspec(1, 1)
        axes = _draw_stacked_plots(
            fig,
            gs[0, 0],
            frames_meta,
            len(frames_meta) - 1,
            tokens=_theme_tokens("light"),
            timeline_cfg=cfg["timeline"],
            compact=True,
        )
        assert len(axes) == 5
        assert axes[1].get_yscale() == "log"
    finally:
        plt.close(fig)


def test_pack_binary_frames_continuous_release_polyhedra_alignment():
    """Early continuous-release frames with fewer spheres+polyhedra than final N must
    still pack polyhedra into [poly_start : poly_start + n_pg_fi] without being
    masked by bent-plate sphere IDs."""
    import struct
    from types import SimpleNamespace
    from pysedpack.app.state import AppState
    from pysedpack.specs import Container

    # Final frame: 6 bent-plate spheres (0..5) + 3 quartz polyhedra (6..8) -> N=9, poly_start=6
    verts_unit = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64
    ) * 1e-4

    def _make_pg(n_pg):
        centers = np.array([[0.001 * (j + 1), 0.001, 0.002 + 0.0005 * j] for j in range(n_pg)], dtype=np.float64)
        verts = np.vstack([verts_unit + centers[j] for j in range(n_pg)])
        offs = np.arange(0, 4 * (n_pg + 1), 4, dtype=np.int64)
        return {
            "centers_m": centers,
            "vertices_m": verts,
            "offsets": offs,
            "mat_ids": np.zeros(n_pg, dtype=np.int32),
            "habits": ["subangular"] * n_pg,
            "rounding_m": np.zeros(n_pg, dtype=np.float64),
            "quats": np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64), (n_pg, 1)),
        }

    # Frame 0: 2 spheres + 1 polyhedron (k=3); Frame 1: 6 spheres + 3 polyhedra (k=9)
    pg0 = _make_pg(1)
    pg1 = _make_pg(3)
    f0 = {
        "step": 0,
        "time_s": 0.01,
        "stage": "settling",
        "positions_m": np.vstack([np.zeros((2, 3)), pg0["centers_m"]]),
        "velocities_m_s": np.zeros((3, 3)),
        "radii_m": np.full(3, 1e-4),
        "mat_ids": np.array([1, 1, 0], dtype=np.uint16),
        "active": np.ones(3, dtype=np.uint8),
        "quats": np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0.5, 0.5, 0.5, 0.5]], dtype=np.float32),
        "polyhedra": pg0,
        "bent_plates": {"sphere_ids": [0, 1], "mat_ids": [1], "vertices_m": np.zeros((1, 36, 3))},
    }
    f1 = {
        "step": 10,
        "time_s": 0.10,
        "stage": "settling",
        "positions_m": np.vstack([np.zeros((6, 3)), pg1["centers_m"]]),
        "velocities_m_s": np.zeros((9, 3)),
        "radii_m": np.full(9, 1e-4),
        "mat_ids": np.array([1, 1, 1, 1, 1, 1, 0, 0, 0], dtype=np.uint16),
        "active": np.ones(9, dtype=np.uint8),
        "quats": np.tile(np.array([[1, 0, 0, 0]], dtype=np.float32), (9, 1)),
        "polyhedra": pg1,
        "bent_plates": {"sphere_ids": [0, 1, 2, 3, 4, 5], "mat_ids": [1, 1, 1], "vertices_m": np.zeros((3, 36, 3))},
    }

    fake_run = SimpleNamespace(
        frames=[f0, f1],
        polyhedra=pg1,
        container=Container(shape="box", width_mm=3.0, depth_mm=3.0, height_mm=5.0, lateral="fixed", mode="3d"),
        grain_names=("quartz", "mica"),
        deformation_metrics={},
    )
    st = AppState()
    st.load_preset("mica_flowing")
    st._pack_binary_frames(fake_run)

    assert st.frames_meta is not None and st.frames_bin is not None
    assert st.frames_meta["poly_meshes"]["poly_start"] == 6
    magic, ver, n_part, n_fr, stride = struct.unpack_from("<4sIIII", st.frames_bin, 0)
    assert (magic, ver, n_part, n_fr, stride) == (b"SEDP", 2, 9, 2, 9)
    mat_pad = (4 - ((2 * n_part) % 4)) % 4
    off = 20 + 4 * n_part + 2 * n_part + mat_pad
    payload = np.frombuffer(st.frames_bin, dtype="<f4", offset=off).reshape(n_fr, n_part, stride)

    # Frame 0: bent spheres 0..5 inactive; polyhedron 0 at slot 6 ACTIVE with exact pos & quat; slots 7..8 inactive
    assert np.all(payload[0, :6, 4] == 0.0)
    assert payload[0, 6, 4] == 1.0
    assert np.allclose(payload[0, 6, 0:3], pg0["centers_m"][0] * 1e3, atol=1e-5)
    assert np.allclose(payload[0, 6, 5:9], [0.5, 0.5, 0.5, 0.5], atol=1e-5)
    assert np.all(payload[0, 7:9, 4] == 0.0)

    # Frame 1: all 3 polyhedra at slots 6..8 ACTIVE
    assert np.all(payload[1, :6, 4] == 0.0)
    assert np.all(payload[1, 6:9, 4] == 1.0)
