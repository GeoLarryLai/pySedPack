"""Tab 5 current-frame publication figure export (PNG 300 DPI / SVG) via Concept B renderer."""

import io

from fastapi.testclient import TestClient

from pysedpack.app import create_app


def _run_small(client):
    cfg = client.get("/api/state").json()["config"]
    cfg["setup"]["n_grains"] = 30
    cfg["setup"]["backend"] = "cpu"
    cfg["timeline"]["target_frames"] = 12
    cfg["timeline"]["max_steps_per_stage"] = 120
    cfg["timeline"]["compaction"]["ramp_steps"] = 8
    client.post("/api/config", json={**cfg, "_undo_label": "figure test"})
    assert client.post("/api/run", json={"sync": True}).json()["job"]["state"] == "done"


def test_figure_export_requires_run(tmp_path):
    client = TestClient(create_app(workdir=tmp_path))
    assert client.get("/api/export/figure").status_code == 404


def test_figure_export_png_svg_and_layouts(tmp_path):
    from PIL import Image

    client = TestClient(create_app(workdir=tmp_path))
    _run_small(client)
    n = client.get("/api/frames/meta").json()["n_frames"]

    r = client.get(f"/api/export/figure?frame_idx={n - 1}&format=png&dpi=300&show_2d=true&show_plots=true&elev=24&azim=-62")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert f'filename="pysedpack_frame_{n:04d}.png"' in r.headers["content-disposition"]
    im = Image.open(io.BytesIO(r.content))
    assert im.size == (5760, 3240)
    assert round(im.info["dpi"][0]) == 300

    s = client.post("/api/export/figure?frame_idx=0&format=svg")
    assert s.status_code == 200
    assert s.headers["content-type"].startswith("image/svg+xml")
    assert b"<svg" in s.content[:500]
    assert 'filename="pysedpack_frame_0001.svg"' in s.headers["content-disposition"]

    for q in ("show_2d=true&show_plots=false", "show_2d=false&show_plots=true", "show_2d=false&show_plots=false"):
        rr = client.get(f"/api/export/figure?frame_idx=3&dpi=60&figure_title=Test&{q}")
        assert rr.status_code == 200 and rr.content[:8] == b"\x89PNG\r\n\x1a\n"

    # frame index beyond the end is clamped
    assert client.get("/api/export/figure?frame_idx=99999&format=svg").status_code == 200
    assert client.get("/api/export/figure?format=pdf").status_code == 400
