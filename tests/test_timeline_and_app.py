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
    assert ver == 1
    assert n_p == meta["n_particles"]
    assert n_f == meta["n_frames"]
    assert stride == 5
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


def test_mica_flowing_preset_grain_count_and_settling(tmp_path):
    """Mica Flowing spawns ~180-240 quartz+mica grains that settle cleanly toward the bed."""
    from pysedpack.app.presets import get_preset
    from pysedpack.app.state import AppState

    p = get_preset("mica_flowing")
    assert 180 <= p["setup"]["n_grains"] <= 240

    st = AppState(workdir=tmp_path)
    st.load_preset("mica_flowing")
    st.config["setup"]["backend"] = "cpu"
    st.config["timeline"]["target_frames"] = 16
    st.config["timeline"]["compaction"]["ramp_steps"] = 12

    sim, tl = st.build_simulation()
    run = run_timeline(sim, tl)
    assert len(run.frames) >= 12
    final_pos = run.frames[-1]["positions_m"]
    assert final_pos.shape[0] >= 180
    # Grains should settle cleanly toward the lower portion of the container (not stuck near top)
    h_m = run.container.height_mm * 1e-3
    median_z = float(np.median(final_pos[:, 2]))
    assert median_z < 0.55 * h_m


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
    zip_path.write_bytes(dl2.content)
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(zf.namelist())
        assert names == ["pysedpack_2d_360p.mp4", "pysedpack_3d_360p.mp4"]
        for name in names:
            extracted = tmp_path / name
            extracted.write_bytes(zf.read(name))
            si = _ffprobe_stream(extracted)
            assert si["codec_name"] == "h264"
            assert int(si["width"]) == 640
            assert int(si["height"]) == 360
            assert int(si["nb_frames"]) >= 4
