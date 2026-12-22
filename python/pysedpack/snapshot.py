"""Single-file append-only .sedpack binary streaming snapshot & checkpoint format."""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Optional

import numpy as np

from .specs import FrameSummary
from .units import UnitSystem

FILE_MAGIC = b"SEDPACK\x00"
END_MAGIC = b"SDPKEND\x00"
FORMAT_VERSION = 1
CHUNK_ALIGN = 64

CHUNK_FRAME = 1
CHUNK_CHECKPOINT = 2
CHUNK_FOOTER = 3

_FILE_HDR_STRUCT = struct.Struct("<8sII")
_CHUNK_HDR_STRUCT = struct.Struct("<IQQQI")  # 32 bytes
_TRAILER_STRUCT = struct.Struct("<Q8s")      # 16 bytes
_U32_PAD8_STRUCT = struct.Struct("<II")      # 8 bytes


def _align_up(offset: int, align: int = CHUNK_ALIGN) -> int:
    rem = offset % align
    return offset if rem == 0 else offset + (align - rem)


try:
    from . import _core as _rust_core
except ImportError:
    _rust_core = None  # type: ignore[assignment]


def fnv1a_64(data: bytes | memoryview) -> int:
    """Deterministic 64-bit FNV-1a checksum (uses Rust _core.fnv1a64 when available)."""
    if _rust_core is not None and hasattr(_rust_core, "fnv1a64"):
        return int(_rust_core.fnv1a64(bytes(data) if isinstance(data, memoryview) else data))
    h = 0xCBF29CE484222325
    prime = 0x100000001B3
    mask = 0xFFFFFFFFFFFFFFFF
    for b in memoryview(data):
        h ^= b
        h = (h * prime) & mask
    return h


@dataclass(frozen=True)
class StaticHeader:
    version: int
    precision: str
    units: UnitSystem
    n_particles: int
    radii: list[float]
    mat_ids: list[int]
    container: dict[str, Any]
    # Optional full app parameter set (JSON) so one .sedpack = one self-contained project.
    app_config: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "version": int(self.version),
            "precision": str(self.precision),
            "units": self.units.to_dict(),
            "n_particles": int(self.n_particles),
            "radii": [float(r) for r in self.radii],
            "mat_ids": [int(m) for m in self.mat_ids],
            "container": self.container,
        }
        if self.app_config is not None:
            d["app_config"] = self.app_config
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StaticHeader":
        return cls(
            version=int(d["version"]),
            precision=str(d["precision"]),
            units=UnitSystem.from_dict(d["units"]),
            n_particles=int(d["n_particles"]),
            radii=[float(r) for r in d["radii"]],
            mat_ids=[int(m) for m in d["mat_ids"]],
            container=dict(d.get("container", {})),
            app_config=dict(d["app_config"]) if isinstance(d.get("app_config"), dict) else None,
        )


@dataclass(frozen=True)
class FrameData:
    summary: FrameSummary
    pos_f32: np.ndarray
    vel_f32: np.ndarray
    active: np.ndarray


class SedpackWriter:
    """Stream-appendable .sedpack writer flushing each frame to keep RAM flat."""

    def __init__(self, path: str | os.PathLike[str], header: StaticHeader) -> None:
        self.path = Path(path)
        self.header = header
        self._fp: Optional[BinaryIO] = open(self.path, "wb")
        self._frame_index: list[dict[str, Any]] = []
        self._finished = False
        self._write_static_header()

    def _write_pad(self, target_align: int = CHUNK_ALIGN) -> None:
        assert self._fp is not None
        pos = self._fp.tell()
        pad = _align_up(pos, target_align) - pos
        if pad:
            self._fp.write(b"\x00" * pad)

    def _write_static_header(self) -> None:
        assert self._fp is not None
        hdr_bytes = json.dumps(self.header.to_dict(), separators=(",", ":")).encode("utf-8")
        self._fp.write(_FILE_HDR_STRUCT.pack(FILE_MAGIC, FORMAT_VERSION, len(hdr_bytes)))
        self._fp.write(hdr_bytes)
        self._write_pad(CHUNK_ALIGN)
        self._fp.flush()

    def _write_chunk(self, chunk_type: int, step: int, payload: bytes) -> int:
        assert self._fp is not None
        self._write_pad(CHUNK_ALIGN)
        chunk_offset = self._fp.tell()
        checksum = fnv1a_64(payload)
        self._fp.write(_CHUNK_HDR_STRUCT.pack(chunk_type, len(payload), step, checksum, 0))
        self._fp.write(payload)
        self._write_pad(CHUNK_ALIGN)
        self._fp.flush()
        return chunk_offset

    def append_frame(
        self,
        summary: FrameSummary,
        pos: np.ndarray,
        vel: np.ndarray,
        active: Optional[np.ndarray] = None,
    ) -> int:
        if self._finished or self._fp is None:
            raise RuntimeError("SedpackWriter is already closed")
        n = self.header.n_particles
        pos_f32 = np.ascontiguousarray(pos, dtype="<f4")
        vel_f32 = np.ascontiguousarray(vel, dtype="<f4")
        if pos_f32.shape != (n, 3) or vel_f32.shape != (n, 3):
            raise ValueError(f"Expected pos/vel shape ({n}, 3), got {pos_f32.shape} / {vel_f32.shape}")
        act_u8 = np.ones(n, dtype=np.uint8) if active is None else np.ascontiguousarray(active, dtype=np.uint8)
        if act_u8.shape != (n,):
            raise ValueError(f"Expected active shape ({n},), got {act_u8.shape}")

        summary_bytes = json.dumps(summary.to_dict(), separators=(",", ":"), allow_nan=False).encode("utf-8")
        sum_pad = _align_up(len(summary_bytes), 8) - len(summary_bytes)
        payload = (
            _U32_PAD8_STRUCT.pack(len(summary_bytes), 0)
            + summary_bytes
            + (b"\x00" * sum_pad)
            + pos_f32.tobytes()
            + vel_f32.tobytes()
            + act_u8.tobytes()
        )
        offset = self._write_chunk(CHUNK_FRAME, summary.step, payload)
        self._frame_index.append({"step": int(summary.step), "time": float(summary.time), "offset": offset})
        return offset

    def append_checkpoint(self, checkpoint_state: dict[str, Any]) -> int:
        if self._finished or self._fp is None:
            raise RuntimeError("SedpackWriter is already closed")
        step = int(checkpoint_state.get("step", 0))
        payload = json.dumps(checkpoint_state, separators=(",", ":")).encode("utf-8")
        return self._write_chunk(CHUNK_CHECKPOINT, step, payload)

    def finish(self) -> None:
        if self._finished or self._fp is None:
            return
        footer_payload = json.dumps(self._frame_index, separators=(",", ":")).encode("utf-8")
        footer_offset = self._write_chunk(CHUNK_FOOTER, len(self._frame_index), footer_payload)
        self._fp.write(_TRAILER_STRUCT.pack(footer_offset, END_MAGIC))
        self._fp.flush()
        self._fp.close()
        self._fp = None
        self._finished = True

    def close_without_footer(self) -> None:
        """Close abruptly without footer to simulate a crash."""
        if self._fp is not None:
            self._fp.flush()
            self._fp.close()
            self._fp = None
            self._finished = True

    def __enter__(self) -> "SedpackWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None:
            self.finish()
        else:
            self.close_without_footer()


class SedpackReader:
    """Random-access .sedpack reader with O(1) footer seek and crash-recovery rescan."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self._file_size = self.path.stat().st_size
        self._fp: BinaryIO = open(self.path, "rb")
        try:
            self.header, self._data_start = self._read_static_header()
            self.recovered_from_crash: bool = False
            self._frame_index: list[dict[str, Any]] = []
            self._checkpoint_offsets: list[int] = []
            self._load_index()
        except Exception:
            self._fp.close()
            raise

    def _read_static_header(self) -> tuple[StaticHeader, int]:
        raw = self._fp.read(_FILE_HDR_STRUCT.size)
        if len(raw) < _FILE_HDR_STRUCT.size:
            raise ValueError("Truncated .sedpack file header")
        magic, version, hdr_len = _FILE_HDR_STRUCT.unpack(raw)
        if magic != FILE_MAGIC:
            raise ValueError(f"Invalid .sedpack magic: {magic!r}")
        if version != FORMAT_VERSION:
            raise ValueError(f"Unsupported .sedpack format version: {version}")
        hdr_bytes = self._fp.read(hdr_len)
        if len(hdr_bytes) < hdr_len:
            raise ValueError("Truncated .sedpack static header JSON")
        header = StaticHeader.from_dict(json.loads(hdr_bytes.decode("utf-8")))
        data_start = _align_up(_FILE_HDR_STRUCT.size + hdr_len, CHUNK_ALIGN)
        return header, data_start

    def _read_chunk_at(self, offset: int) -> tuple[int, int, bytes]:
        if offset < self._data_start or offset + _CHUNK_HDR_STRUCT.size > self._file_size:
            raise EOFError("Chunk header out of bounds")
        self._fp.seek(offset)
        raw_hdr = self._fp.read(_CHUNK_HDR_STRUCT.size)
        chunk_type, payload_len, step, checksum, _ = _CHUNK_HDR_STRUCT.unpack(raw_hdr)
        if offset + _CHUNK_HDR_STRUCT.size + payload_len > self._file_size:
            raise EOFError("Truncated chunk payload")
        payload = self._fp.read(payload_len)
        if fnv1a_64(payload) != checksum:
            raise ValueError(f"Checksum mismatch at offset {offset}")
        return chunk_type, step, payload

    def _load_index(self) -> None:
        if self._file_size >= self._data_start + _TRAILER_STRUCT.size:
            self._fp.seek(self._file_size - _TRAILER_STRUCT.size)
            footer_offset, end_magic = _TRAILER_STRUCT.unpack(self._fp.read(_TRAILER_STRUCT.size))
            if end_magic == END_MAGIC:
                try:
                    ctype, _, payload = self._read_chunk_at(footer_offset)
                    if ctype == CHUNK_FOOTER:
                        self._frame_index = json.loads(payload.decode("utf-8"))
                        return
                except (EOFError, ValueError, json.JSONDecodeError):
                    pass
        self.recovered_from_crash = True
        self._rescan_chunks()

    def _rescan_chunks(self) -> None:
        self._frame_index = []
        self._checkpoint_offsets = []
        offset = self._data_start
        while offset + _CHUNK_HDR_STRUCT.size <= self._file_size:
            try:
                ctype, _, payload = self._read_chunk_at(offset)
            except (EOFError, ValueError):
                break
            if ctype == CHUNK_FRAME:
                try:
                    summary = self._parse_frame_summary(payload)
                except (ValueError, KeyError, TypeError, UnicodeDecodeError):
                    break
                self._frame_index.append({"step": int(summary.step), "time": float(summary.time), "offset": offset})
            elif ctype == CHUNK_CHECKPOINT:
                self._checkpoint_offsets.append(offset)
            else:
                break
            offset = _align_up(offset + _CHUNK_HDR_STRUCT.size + len(payload), CHUNK_ALIGN)

    @staticmethod
    def _parse_frame_summary(payload: bytes) -> FrameSummary:
        sum_len, _ = _U32_PAD8_STRUCT.unpack_from(payload, 0)
        return FrameSummary.from_dict(json.loads(payload[8 : 8 + sum_len].decode("utf-8")))

    @property
    def num_frames(self) -> int:
        return len(self._frame_index)

    def frame_offset(self, idx: int) -> int:
        return int(self._frame_index[idx]["offset"])

    def read_frame_summary(self, idx: int) -> FrameSummary:
        offset = int(self._frame_index[idx]["offset"])
        self._fp.seek(offset)
        chunk_type, _, _, _, _ = _CHUNK_HDR_STRUCT.unpack(self._fp.read(_CHUNK_HDR_STRUCT.size))
        if chunk_type != CHUNK_FRAME:
            raise ValueError(f"Expected frame chunk at offset {offset}")
        sum_len, _ = _U32_PAD8_STRUCT.unpack(self._fp.read(_U32_PAD8_STRUCT.size))
        return FrameSummary.from_dict(json.loads(self._fp.read(sum_len).decode("utf-8")))

    def read_all_summaries(self) -> list[FrameSummary]:
        return [self.read_frame_summary(i) for i in range(self.num_frames)]

    def read_frame(self, idx: int) -> FrameData:
        ctype, _, payload = self._read_chunk_at(int(self._frame_index[idx]["offset"]))
        if ctype != CHUNK_FRAME:
            raise ValueError(f"Chunk at index {idx} is not a frame")
        summary = self._parse_frame_summary(payload)
        sum_len, _ = _U32_PAD8_STRUCT.unpack_from(payload, 0)
        cursor = _align_up(8 + sum_len, 8)
        n = self.header.n_particles
        pos_f32 = np.frombuffer(payload, dtype="<f4", count=n * 3, offset=cursor).reshape((n, 3)).copy()
        cursor += n * 12
        vel_f32 = np.frombuffer(payload, dtype="<f4", count=n * 3, offset=cursor).reshape((n, 3)).copy()
        cursor += n * 12
        active = np.frombuffer(payload, dtype=np.uint8, count=n, offset=cursor).copy()
        return FrameData(summary=summary, pos_f32=pos_f32, vel_f32=vel_f32, active=active)

    def read_latest_checkpoint(self) -> Optional[dict[str, Any]]:
        if not self._checkpoint_offsets and not self.recovered_from_crash:
            offset = self._data_start
            while offset + _CHUNK_HDR_STRUCT.size <= self._file_size:
                self._fp.seek(offset)
                raw_hdr = self._fp.read(_CHUNK_HDR_STRUCT.size)
                if len(raw_hdr) < _CHUNK_HDR_STRUCT.size:
                    break
                ctype, plen, _, _, _ = _CHUNK_HDR_STRUCT.unpack(raw_hdr)
                if ctype == CHUNK_CHECKPOINT:
                    self._checkpoint_offsets.append(offset)
                elif ctype == CHUNK_FOOTER:
                    break
                offset = _align_up(offset + _CHUNK_HDR_STRUCT.size + plen, CHUNK_ALIGN)
        if not self._checkpoint_offsets:
            return None
        ctype, _, payload = self._read_chunk_at(self._checkpoint_offsets[-1])
        return json.loads(payload.decode("utf-8")) if ctype == CHUNK_CHECKPOINT else None

    def to_npz(self, out_path: str | os.PathLike[str], frame_idx: int = -1) -> Path:
        frame = self.read_frame(frame_idx)
        u = self.header.units
        out = Path(out_path)
        np.savez_compressed(
            out,
            pos_m=frame.pos_f32.astype(np.float64) * u.l0_m,
            vel_m_s=frame.vel_f32.astype(np.float64) * u.v0_m_s,
            radius_m=np.asarray(self.header.radii, dtype=np.float64) * u.l0_m,
            mat_id=np.asarray(self.header.mat_ids, dtype=np.uint16),
            active=frame.active,
            time_s=np.float64(frame.summary.time * u.t0_s),
            step=np.int64(frame.summary.step),
        )
        return out

    def to_vtp(self, out_path: str | os.PathLike[str], frame_idx: int = -1) -> Path:
        frame = self.read_frame(frame_idx)
        u = self.header.units
        pos_mm = frame.pos_f32.astype(np.float64) * (u.l0_m * 1e3)
        vel_m_s = frame.vel_f32.astype(np.float64) * u.v0_m_s
        rad_mm = np.asarray(self.header.radii, dtype=np.float64) * (u.l0_m * 1e3)
        n = self.header.n_particles
        pts = " ".join(f"{x:.6g} {y:.6g} {z:.6g}" for x, y, z in pos_mm)
        vels = " ".join(f"{vx:.6g} {vy:.6g} {vz:.6g}" for vx, vy, vz in vel_m_s)
        rads = " ".join(f"{r:.6g}" for r in rad_mm)
        mats = " ".join(str(int(m)) for m in self.header.mat_ids)
        acts = " ".join(str(int(a)) for a in frame.active)
        conn = " ".join(str(i) for i in range(n))
        offs = " ".join(str(i + 1) for i in range(n))
        xml = (
            '<?xml version="1.0"?>\n'
            '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">\n'
            '  <PolyData>\n'
            f'    <Piece NumberOfPoints="{n}" NumberOfVerts="{n}" NumberOfLines="0" NumberOfStrips="0" NumberOfPolys="0">\n'
            '      <PointData Scalars="radius_mm" Vectors="velocity_m_s">\n'
            f'        <DataArray type="Float32" Name="radius_mm" format="ascii">{rads}</DataArray>\n'
            f'        <DataArray type="Int32" Name="mat_id" format="ascii">{mats}</DataArray>\n'
            f'        <DataArray type="UInt8" Name="active" format="ascii">{acts}</DataArray>\n'
            f'        <DataArray type="Float32" Name="velocity_m_s" NumberOfComponents="3" format="ascii">{vels}</DataArray>\n'
            '      </PointData>\n'
            '      <Points>\n'
            f'        <DataArray type="Float32" NumberOfComponents="3" format="ascii">{pts}</DataArray>\n'
            '      </Points>\n'
            '      <Verts>\n'
            f'        <DataArray type="Int32" Name="connectivity" format="ascii">{conn}</DataArray>\n'
            f'        <DataArray type="Int32" Name="offsets" format="ascii">{offs}</DataArray>\n'
            '      </Verts>\n'
            '    </Piece>\n'
            '  </PolyData>\n'
            '</VTKFile>\n'
        )
        out = Path(out_path)
        out.write_text(xml, encoding="utf-8")
        return out

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()

    def __enter__(self) -> "SedpackReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def embed_app_config(path: str | os.PathLike[str], app_config: Optional[dict[str, Any]]) -> bool:
    """Rewrite the static header of a .sedpack so it carries ``app_config`` (returns True if changed).

    All chunks are copied verbatim; footer frame offsets are shifted by the change in header size.
    Passing ``None`` leaves the file untouched.
    """
    if app_config is None:
        return False
    p = Path(path)
    data = p.read_bytes()
    magic, version, hdr_len = _FILE_HDR_STRUCT.unpack_from(data, 0)
    if magic != FILE_MAGIC:
        raise ValueError(f"Invalid .sedpack magic: {magic!r}")
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported .sedpack format version: {version}")
    hdr_start = _FILE_HDR_STRUCT.size
    hdr = json.loads(data[hdr_start : hdr_start + hdr_len].decode("utf-8"))
    if hdr.get("app_config") == app_config:
        return False
    hdr["app_config"] = app_config
    new_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    old_start = _align_up(hdr_start + hdr_len, CHUNK_ALIGN)
    new_start = _align_up(hdr_start + len(new_hdr), CHUNK_ALIGN)
    delta = new_start - old_start

    body = data[old_start:]
    has_footer = False
    if len(data) >= old_start + _TRAILER_STRUCT.size:
        footer_offset, end_magic = _TRAILER_STRUCT.unpack_from(data, len(data) - _TRAILER_STRUCT.size)
        has_footer = end_magic == END_MAGIC
    if has_footer and delta:
        rel = int(footer_offset) - old_start
        ctype, plen, step, _ck, _r = _CHUNK_HDR_STRUCT.unpack_from(body, rel)
        if ctype == CHUNK_FOOTER:
            index = json.loads(body[rel + _CHUNK_HDR_STRUCT.size : rel + _CHUNK_HDR_STRUCT.size + plen].decode("utf-8"))
            for item in index:
                item["offset"] = int(item["offset"]) + delta
            payload = json.dumps(index, separators=(",", ":")).encode("utf-8")
            tail_pad_start = _align_up(rel + _CHUNK_HDR_STRUCT.size + plen, CHUNK_ALIGN)
            tail = body[tail_pad_start : len(body) - _TRAILER_STRUCT.size]
            new_chunk = _CHUNK_HDR_STRUCT.pack(ctype, len(payload), step, fnv1a_64(payload), 0) + payload
            new_chunk += b"\x00" * (_align_up(len(new_chunk), CHUNK_ALIGN) - len(new_chunk))
            body = body[:rel] + new_chunk + tail + _TRAILER_STRUCT.pack(int(footer_offset) + delta, END_MAGIC)
        else:
            has_footer = False

    out = bytearray()
    out += _FILE_HDR_STRUCT.pack(FILE_MAGIC, FORMAT_VERSION, len(new_hdr))
    out += new_hdr
    out += b"\x00" * (new_start - len(out))
    out += body
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(bytes(out))
    os.replace(tmp, p)
    return True
