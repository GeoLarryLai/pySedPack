"""Single-file .sedpack project (parameters + frames) and app import of .json / .sedpack."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from pysedpack import Container, FrameSummary, SedpackReader, SedpackWriter, StaticHeader, UnitSystem
from pysedpack.app import create_app
from pysedpack.app.presets import get_preset
from pysedpack.snapshot import embed_app_config

ROOT = Path(__file__).resolve().parents[1]


def _header(n: int = 6, app_config=None) -> StaticHeader:
    return StaticHeader(
        version=1,
        precision="f32",
        units=UnitSystem.from_geology(d50_um=250.0, rho_kg_m3=2650.0, youngs_gpa=70.0),
        n_particles=n,
        radii=[0.5] * n,
        mat_ids=[0] * n,
        container=Container.box().to_dict(),
        app_config=app_config,
    )


def _write(path: Path, header: StaticHeader, k_frames: int = 3) -> list[np.ndarray]:
    rng = np.random.default_rng(3)
    out = []
    with SedpackWriter(path, header) as w:
        for k in range(k_frames):
            pos = rng.uniform(0.5, 4.0, size=(header.n_particles, 3)).astype(np.float32)
            w.append_frame(FrameSummary(step=k * 10, time=0.1 * k, n_active=header.n_particles, kinetic_energy=0.0), pos, np.zeros_like(pos))
            out.append(pos)
    return out


def test_sedpack_app_config_roundtrip_and_legacy_files(tmp_path: Path) -> None:
    cfg = {"preset_id": "mica_flowing", **{k: get_preset("mica_flowing")[k] for k in ("setup", "grains", "fluid", "timeline")}}
    new = tmp_path / "with_cfg.sedpack"
    frames = _write(new, _header(app_config=cfg))
    with SedpackReader(new) as r:
        assert r.header.app_config == cfg
        assert r.num_frames == 3
        np.testing.assert_array_equal(r.read_frame(2).pos_f32, frames[2])

    # Files written without app_config (and older files shipped in the repo) read back with app_config=None
    old = tmp_path / "no_cfg.sedpack"
    _write(old, _header())
    with SedpackReader(old) as r:
        assert r.header.app_config is None
    for legacy in (ROOT / "run.sedpack", ROOT / "nb03_pack.sedpack"):
        if legacy.is_file():
            with SedpackReader(legacy) as r:
                assert r.header.app_config is None
                assert r.num_frames > 0


def test_embed_app_config_preserves_frames(tmp_path: Path) -> None:
    p = tmp_path / "legacy.sedpack"
    frames = _write(p, _header(8), 4)
    cfg = {"preset_id": "mica_still", "note": "x" * 300}
    assert embed_app_config(p, cfg) is True
    assert embed_app_config(p, cfg) is False  # idempotent
    with SedpackReader(p) as r:
        assert not r.recovered_from_crash
        assert r.header.app_config == cfg
        assert r.num_frames == 4
        for i, f in enumerate(frames):
            np.testing.assert_array_equal(r.read_frame(i).pos_f32, f)
    assert embed_app_config(p, {"preset_id": "mature_quartz"}) is True
    with SedpackReader(p) as r:
        assert not r.recovered_from_crash
        assert r.header.app_config == {"preset_id": "mature_quartz"}
        np.testing.assert_array_equal(r.read_frame(3).pos_f32, frames[3])


def _fast_small_run(client: TestClient, preset: str) -> dict:
    st = client.post(f"/api/preset/{preset}").json()
    cfg = st["config"]
    cfg["setup"]["n_grains"] = 36
    cfg["setup"]["backend"] = "cpu"
    cfg["timeline"]["target_frames"] = 14
    cfg["timeline"]["max_steps_per_stage"] = 180
    cfg["timeline"]["compaction"]["ramp_steps"] = 10
    return client.post("/api/config", json={**cfg, "_undo_label": "fast"}).json()


def test_app_run_saves_one_project_file_and_import_restores_params_and_frames(tmp_path: Path) -> None:
    app = create_app(workdir=tmp_path / "a")
    client = TestClient(app)
    before = _fast_small_run(client, "mica_flowing")
    job = client.post("/api/run", json={"sync": True}).json()["job"]
    assert job["state"] == "done"

    saved = client.post("/api/export/sedpack")
    assert saved.status_code == 200
    proj = tmp_path / "project.sedpack"
    proj.write_bytes(saved.content)
    with SedpackReader(proj) as r:
        assert r.header.app_config is not None
        assert r.header.app_config["preset_id"] == "mica_flowing"
        assert r.header.app_config["setup"] == before["config"]["setup"]
        n_frames = r.num_frames
    assert n_frames > 0

    # Fresh app session opens the project: parameters + frames restored together
    client2 = TestClient(create_app(workdir=tmp_path / "b"))
    assert client2.get("/api/state").json()["config"]["preset_id"] == "mature_quartz"
    res = client2.post("/api/import", files={"file": ("project.sedpack", proj.read_bytes(), "application/octet-stream")})
    assert res.status_code == 200
    st = res.json()
    assert st["imported"]["kind"] == "sedpack"
    assert st["imported"]["has_app_config"] is True
    assert st["config"] == before["config"]
    assert st["run"] is not None and st["run"]["n_frames"] == n_frames
    assert client2.get("/api/frames.bin").status_code == 200

    # Lightweight .json parameter setup still works
    params = client2.get("/api/export/config")
    assert params.status_code == 200
    pdata = json.loads(params.content)
    assert pdata["preset_id"] == "mica_flowing"
    client3 = TestClient(create_app(workdir=tmp_path / "c"))
    res = client3.post("/api/import", files={"file": ("setup.json", json.dumps(pdata).encode(), "application/json")})
    assert res.status_code == 200
    st = res.json()
    assert st["imported"]["kind"] == "json"
    assert st["config"] == pdata
    assert st["run"] is None


def test_app_import_legacy_sedpack_without_config(tmp_path: Path) -> None:
    legacy = ROOT / "run.sedpack"
    if not legacy.is_file():
        p = tmp_path / "legacy.sedpack"
        _write(p, _header())
        legacy = p
    client = TestClient(create_app(workdir=tmp_path / "d"))
    client.post("/api/preset/mica_still")
    res = client.post("/api/import", files={"file": (legacy.name, legacy.read_bytes(), "application/octet-stream")})
    assert res.status_code == 200
    st = res.json()
    assert st["imported"]["has_app_config"] is False
    assert st["config"]["preset_id"] == "mica_still"  # untouched when the file carries no parameters
    assert st["run"] is not None and st["run"]["n_frames"] > 0

    # Exporting that older project embeds the current parameters -> still one self-contained file
    out = client.post("/api/export/sedpack")
    assert out.status_code == 200
    p2 = tmp_path / "exported.sedpack"
    p2.write_bytes(out.content)
    with SedpackReader(p2) as r:
        assert r.header.app_config is not None and r.header.app_config["preset_id"] == "mica_still"
        assert r.num_frames == st["run"]["n_frames"]
