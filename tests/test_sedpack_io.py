"""Golden round-trip, checkpoint, crash-recovery rescan, and .npz/.vtp export tests for .sedpack."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from pysedpack import (
    Container,
    FrameSummary,
    SedpackReader,
    SedpackWriter,
    StaticHeader,
    UnitSystem,
)
from pysedpack.snapshot import CHUNK_ALIGN


def _make_header(n: int = 12) -> StaticHeader:
    return StaticHeader(
        version=1,
        precision="f32",
        units=UnitSystem.from_geology(d50_um=250.0, rho_kg_m3=2650.0, youngs_gpa=70.0),
        n_particles=n,
        radii=[0.5] * n,
        mat_ids=[0] * n,
        container=Container.box().to_dict(),
    )


def test_sedpack_roundtrip_alignment_and_exports(tmp_path: Path) -> None:
    path = tmp_path / "golden.sedpack"
    rng = np.random.default_rng(42)
    header = _make_header(16)

    frames_written = []
    with SedpackWriter(path, header) as writer:
        for k in range(5):
            pos = rng.uniform(0.5, 5.0, size=(16, 3)).astype(np.float32)
            vel = rng.normal(0.0, 0.01, size=(16, 3)).astype(np.float32)
            act = np.ones(16, dtype=np.uint8)
            act[k % 16] = 0
            summary = FrameSummary(
                step=k * 100,
                time=k * 0.25,
                n_active=int(act.sum()),
                kinetic_energy=1e-4 * (k + 1),
                mean_stress_zz=0.001 * k,
                porosity=0.40 - 0.01 * k,
                platen_z=6.0 - 0.1 * k,
                max_overlap_ratio=0.002,
            )
            off = writer.append_frame(summary, pos, vel, act)
            assert off % CHUNK_ALIGN == 0
            frames_written.append((summary, pos, vel, act))
            if k == 2:
                writer.append_checkpoint({"step": 200, "time": 0.5, "stiffness_scale": 0.5, "pairs": [[0, 1]]})

    with SedpackReader(path) as reader:
        assert not reader.recovered_from_crash
        assert reader.num_frames == 5
        assert reader.header.n_particles == 16
        assert reader.header.units == header.units

        summaries = reader.read_all_summaries()
        assert [s.step for s in summaries] == [0, 100, 200, 300, 400]

        for idx, (s_exp, pos_exp, vel_exp, act_exp) in enumerate(frames_written):
            assert reader.frame_offset(idx) % CHUNK_ALIGN == 0
            fd = reader.read_frame(idx)
            assert fd.summary == s_exp
            np.testing.assert_array_equal(fd.pos_f32, pos_exp)
            np.testing.assert_array_equal(fd.vel_f32, vel_exp)
            np.testing.assert_array_equal(fd.active, act_exp)

        cp = reader.read_latest_checkpoint()
        assert cp is not None and cp["step"] == 200 and cp["stiffness_scale"] == 0.5

        npz_path = reader.to_npz(tmp_path / "last.npz")
        data = np.load(npz_path)
        assert data["pos_m"].shape == (16, 3)
        np.testing.assert_allclose(data["pos_m"], frames_written[-1][1] * header.units.l0_m, rtol=1e-6)

        vtp_path = reader.to_vtp(tmp_path / "last.vtp")
        root = ET.fromstring(vtp_path.read_text(encoding="utf-8"))
        piece = root.find("./PolyData/Piece")
        assert piece is not None and piece.attrib["NumberOfPoints"] == "16"


def test_sedpack_crash_recovery_rescan(tmp_path: Path) -> None:
    path = tmp_path / "crashed.sedpack"
    header = _make_header(8)
    rng = np.random.default_rng(7)

    writer = SedpackWriter(path, header)
    for k in range(3):
        pos = rng.uniform(0.0, 2.0, size=(8, 3)).astype(np.float32)
        vel = np.zeros((8, 3), dtype=np.float32)
        writer.append_frame(FrameSummary(step=k * 10, time=k * 0.1, n_active=8, kinetic_energy=0.0), pos, vel)
    writer.close_without_footer()

    # Append half-written garbage simulating mid-frame crash
    with open(path, "ab") as fp:
        fp.write(b"\x01\x00\x00\x00\xff\x00\x00\x00CORRUPT_TAIL")

    with SedpackReader(path) as reader:
        assert reader.recovered_from_crash
        assert reader.num_frames == 3
        assert [s.step for s in reader.read_all_summaries()] == [0, 10, 20]
