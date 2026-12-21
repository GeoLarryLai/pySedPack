//! Single-file append-only `.sedpack` binary streaming writer/reader.
//!
//! Wire-compatible with the Python `snapshot.py` implementation.

use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Mutex;

use serde::{Deserialize, Deserializer, Serialize};

use crate::state::FrameSummary;
use crate::units::UnitSystem;

pub const MAGIC: &[u8; 8] = b"SEDPACK\0";
pub const END_MAGIC: &[u8; 8] = b"SDPKEND\0";
pub const FORMAT_VERSION: u32 = 1;
pub const CHUNK_FRAME: u32 = 1;
pub const CHUNK_CHECKPOINT: u32 = 2;
pub const CHUNK_FOOTER: u32 = 3;
const CHUNK_HDR_LEN: u64 = 32;
const TRAILER_LEN: u64 = 16;
const FIXED_HDR_LEN: u64 = 16;
/// Chunk header plus the 8-byte frame summary length prefix.
const FRAME_PREFIX_LEN: u64 = CHUNK_HDR_LEN + 8;

const FNV_INIT: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a 64-bit hash.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = FNV_INIT;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[inline]
fn align64(x: u64) -> u64 {
    (x + 63) & !63
}

#[inline]
fn align8(x: usize) -> usize {
    (x + 7) & !7
}

fn bad<S: Into<String>>(msg: S) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn invalid<S: Into<String>>(msg: S) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg.into())
}

/// Deserializes an `f64` where JSON `null` (how serde_json writes NaN/Inf) maps to NaN.
fn de_nan_f64<'de, D>(d: D) -> Result<f64, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<f64>::deserialize(d)?.unwrap_or(f64::NAN))
}

/// Helper DTO: `f64` fields accept `null` (non-finite values) and map it to NaN.
#[derive(Deserialize)]
struct FrameSummaryDto {
    step: u64,
    #[serde(default)]
    time: Option<f64>,
    n_active: serde_json::Value,
    #[serde(default)]
    kinetic_energy: Option<f64>,
    #[serde(default)]
    mean_stress_zz: Option<f64>,
    #[serde(default)]
    porosity: Option<f64>,
    #[serde(default)]
    platen_z: Option<f64>,
    #[serde(default)]
    max_overlap_ratio: Option<f64>,
}

/// Parses a frame summary JSON blob, tolerating `null` for non-finite floats.
fn parse_summary(bytes: &[u8]) -> io::Result<FrameSummary> {
    let d: FrameSummaryDto = serde_json::from_slice(bytes).map_err(|e| bad(e.to_string()))?;
    let nan = |v: Option<f64>| v.unwrap_or(f64::NAN);
    Ok(FrameSummary {
        step: d.step,
        time: nan(d.time),
        n_active: serde_json::from_value(d.n_active).map_err(|e| bad(e.to_string()))?,
        kinetic_energy: nan(d.kinetic_energy),
        mean_stress_zz: nan(d.mean_stress_zz),
        porosity: nan(d.porosity),
        platen_z: nan(d.platen_z),
        max_overlap_ratio: nan(d.max_overlap_ratio),
    })
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct StaticHeader {
    pub version: u32,
    pub precision: String,
    pub units: UnitSystem,
    pub n_particles: u32,
    pub radii: Vec<f64>,
    pub mat_ids: Vec<u16>,
    pub container: serde_json::Value,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
struct IndexEntry {
    step: u64,
    #[serde(deserialize_with = "de_nan_f64")]
    time: f64,
    offset: u64,
}

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------

pub struct SedpackWriter {
    out: BufWriter<File>,
    pos: u64,
    n: usize,
    index: Vec<IndexEntry>,
    last_step: u64,
}

impl SedpackWriter {
    pub fn create<P: AsRef<Path>>(path: P, header: &StaticHeader) -> io::Result<Self> {
        let file = File::create(path)?;
        let mut out = BufWriter::new(file);
        let json = serde_json::to_vec(header).map_err(|e| bad(e.to_string()))?;
        let json_len = u32::try_from(json.len())
            .map_err(|_| invalid("static header exceeds u32::MAX"))?;
        let mut buf = Vec::with_capacity(64 + json.len());
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        buf.extend_from_slice(&json_len.to_le_bytes());
        buf.extend_from_slice(&json);
        let total = align64(buf.len() as u64) as usize;
        buf.resize(total, 0);
        out.write_all(&buf)?;
        out.flush()?;
        Ok(Self {
            out,
            pos: total as u64,
            n: header.n_particles as usize,
            index: Vec::new(),
            last_step: 0,
        })
    }

    /// Writes padding to a 64B boundary, then the chunk header and payload.
    /// Returns the chunk's start offset. Flushes afterwards.
    fn write_chunk(&mut self, chunk_type: u32, step: u64, payload: &[u8]) -> io::Result<u64> {
        let start = align64(self.pos);
        let pad = (start - self.pos) as usize;
        let mut buf = Vec::with_capacity(pad + CHUNK_HDR_LEN as usize + payload.len());
        buf.resize(pad, 0);
        buf.extend_from_slice(&chunk_type.to_le_bytes());
        buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        buf.extend_from_slice(&step.to_le_bytes());
        buf.extend_from_slice(&fnv1a64(payload).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(payload);
        self.out.write_all(&buf)?;
        self.out.flush()?;
        self.pos = start + CHUNK_HDR_LEN + payload.len() as u64;
        Ok(start)
    }

    pub fn append_frame(
        &mut self,
        summary: &FrameSummary,
        pos_f32: &[[f32; 3]],
        vel_f32: &[[f32; 3]],
        active: &[u8],
    ) -> io::Result<()> {
        let n = self.n;
        if pos_f32.len() != n || vel_f32.len() != n || active.len() != n {
            return Err(invalid(format!(
                "frame arrays must have n_particles={} entries (pos={}, vel={}, active={})",
                n,
                pos_f32.len(),
                vel_f32.len(),
                active.len()
            )));
        }
        let json = serde_json::to_vec(summary).map_err(|e| bad(e.to_string()))?;
        let json_padded = align8(json.len());
        let mut payload = Vec::with_capacity(8 + json_padded + n * 25);
        payload.extend_from_slice(&(json.len() as u32).to_le_bytes());
        payload.extend_from_slice(&0u32.to_le_bytes());
        payload.extend_from_slice(&json);
        payload.resize(8 + json_padded, 0);
        for p in pos_f32 {
            for c in p {
                payload.extend_from_slice(&c.to_le_bytes());
            }
        }
        for v in vel_f32 {
            for c in v {
                payload.extend_from_slice(&c.to_le_bytes());
            }
        }
        payload.extend_from_slice(active);

        let offset = self.write_chunk(CHUNK_FRAME, summary.step, &payload)?;
        self.index.push(IndexEntry {
            step: summary.step,
            time: summary.time,
            offset,
        });
        self.last_step = summary.step;
        Ok(())
    }

    pub fn append_checkpoint(&mut self, cp: &serde_json::Value) -> io::Result<()> {
        let payload = serde_json::to_vec(cp).map_err(|e| bad(e.to_string()))?;
        let step = cp
            .get("step")
            .and_then(|s| s.as_u64())
            .unwrap_or(self.last_step);
        self.write_chunk(CHUNK_CHECKPOINT, step, &payload)?;
        Ok(())
    }

    pub fn finish(mut self) -> io::Result<()> {
        let payload = serde_json::to_vec(&self.index).map_err(|e| bad(e.to_string()))?;
        let step = self.last_step;
        let footer_off = self.write_chunk(CHUNK_FOOTER, step, &payload)?;
        let end = align64(self.pos);
        let mut buf = Vec::with_capacity((end - self.pos) as usize + TRAILER_LEN as usize);
        buf.resize((end - self.pos) as usize, 0);
        buf.extend_from_slice(&footer_off.to_le_bytes());
        buf.extend_from_slice(END_MAGIC);
        self.out.write_all(&buf)?;
        self.out.flush()?;
        self.out.get_ref().sync_all().ok();
        self.pos = end + TRAILER_LEN;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

pub struct SedpackReader {
    file: Mutex<File>,
    file_len: u64,
    header: StaticHeader,
    frames: Vec<IndexEntry>,
    /// Checkpoint chunk offsets; only populated when recovered by rescan.
    checkpoints: Vec<u64>,
    recovered: bool,
    data_start: u64,
    /// End of the chunk region (footer offset if footer was used, else EOF).
    scan_end: u64,
}

fn read_exact_at(f: &mut File, file_len: u64, off: u64, len: u64) -> io::Result<Vec<u8>> {
    let end = off
        .checked_add(len)
        .ok_or_else(|| bad("offset overflow"))?;
    if end > file_len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "read past end of file",
        ));
    }
    f.seek(SeekFrom::Start(off))?;
    let mut buf = vec![0u8; len as usize];
    f.read_exact(&mut buf)?;
    Ok(buf)
}

struct ChunkHeader {
    chunk_type: u32,
    payload_len: u64,
    step: u64,
    checksum: u64,
}

fn parse_chunk_header(b: &[u8]) -> ChunkHeader {
    ChunkHeader {
        chunk_type: u32::from_le_bytes(b[0..4].try_into().unwrap()),
        payload_len: u64::from_le_bytes(b[4..12].try_into().unwrap()),
        step: u64::from_le_bytes(b[12..20].try_into().unwrap()),
        checksum: u64::from_le_bytes(b[20..28].try_into().unwrap()),
    }
}

fn read_chunk_header(f: &mut File, file_len: u64, off: u64) -> io::Result<ChunkHeader> {
    let b = read_exact_at(f, file_len, off, CHUNK_HDR_LEN)?;
    Ok(parse_chunk_header(&b))
}

/// Reads and checksum-validates a chunk. Returns (type, step, payload).
fn read_chunk(f: &mut File, file_len: u64, off: u64) -> io::Result<(u32, u64, Vec<u8>)> {
    let h = read_chunk_header(f, file_len, off)?;
    if !(CHUNK_FRAME..=CHUNK_FOOTER).contains(&h.chunk_type) {
        return Err(bad("unknown chunk type"));
    }
    let payload = read_exact_at(f, file_len, off + CHUNK_HDR_LEN, h.payload_len)?;
    if fnv1a64(&payload) != h.checksum {
        return Err(bad("chunk checksum mismatch"));
    }
    Ok((h.chunk_type, h.step, payload))
}

fn parse_frame_payload(
    payload: &[u8],
    n: usize,
) -> io::Result<(FrameSummary, Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u8>)> {
    if payload.len() < 8 {
        return Err(bad("frame payload too short"));
    }
    let sl = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
    if 8 + sl > payload.len() {
        return Err(bad("frame summary length out of range"));
    }
    let summary = parse_summary(&payload[8..8 + sl])?;
    let data_off = 8 + align8(sl);
    if payload.len() != data_off + n * 12 * 2 + n {
        return Err(bad("frame payload size does not match n_particles"));
    }
    let read_vec3 = |base: usize| -> Vec<[f32; 3]> {
        (0..n)
            .map(|i| {
                let o = base + i * 12;
                [
                    f32::from_le_bytes(payload[o..o + 4].try_into().unwrap()),
                    f32::from_le_bytes(payload[o + 4..o + 8].try_into().unwrap()),
                    f32::from_le_bytes(payload[o + 8..o + 12].try_into().unwrap()),
                ]
            })
            .collect()
    };
    let pos = read_vec3(data_off);
    let vel = read_vec3(data_off + n * 12);
    let active = payload[data_off + n * 24..data_off + n * 25].to_vec();
    Ok((summary, pos, vel, active))
}

fn try_footer(
    f: &mut File,
    file_len: u64,
    data_start: u64,
) -> Option<(Vec<IndexEntry>, u64)> {
    if file_len < data_start + CHUNK_HDR_LEN + TRAILER_LEN {
        return None;
    }
    let tr = read_exact_at(f, file_len, file_len - TRAILER_LEN, TRAILER_LEN).ok()?;
    if &tr[8..16] != END_MAGIC {
        return None;
    }
    let off = u64::from_le_bytes(tr[0..8].try_into().unwrap());
    if off < data_start || off % 64 != 0 || off + CHUNK_HDR_LEN + TRAILER_LEN > file_len {
        return None;
    }
    let (t, _step, payload) = read_chunk(f, file_len, off).ok()?;
    if t != CHUNK_FOOTER {
        return None;
    }
    let index: Vec<IndexEntry> = serde_json::from_slice(&payload).ok()?;
    // Sanity: every indexed offset must lie inside the chunk region.
    if index
        .iter()
        .any(|e| e.offset < data_start || e.offset >= off || e.offset % 64 != 0)
    {
        return None;
    }
    Some((index, off))
}

impl SedpackReader {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let file_len = f.metadata()?.len();
        let fixed = read_exact_at(&mut f, file_len, 0, FIXED_HDR_LEN)?;
        if &fixed[0..8] != MAGIC {
            return Err(bad("bad magic: not a .sedpack file"));
        }
        let version = u32::from_le_bytes(fixed[8..12].try_into().unwrap());
        if version != FORMAT_VERSION {
            return Err(bad(format!("unsupported sedpack version {}", version)));
        }
        let hdr_len = u32::from_le_bytes(fixed[12..16].try_into().unwrap()) as u64;
        let json = read_exact_at(&mut f, file_len, FIXED_HDR_LEN, hdr_len)?;
        let header: StaticHeader =
            serde_json::from_slice(&json).map_err(|e| bad(e.to_string()))?;
        let data_start = align64(FIXED_HDR_LEN + hdr_len);

        let (frames, checkpoints, recovered, scan_end) =
            if let Some((index, footer_off)) = try_footer(&mut f, file_len, data_start) {
                (index, Vec::new(), false, footer_off)
            } else {
                let (frames, cps) = Self::rescan(&mut f, file_len, data_start);
                (frames, cps, true, file_len)
            };

        Ok(Self {
            file: Mutex::new(f),
            file_len,
            header,
            frames,
            checkpoints,
            recovered,
            data_start,
            scan_end,
        })
    }

    /// Header-to-EOF chunk walk validating checksums; stops at first bad/truncated chunk.
    fn rescan(f: &mut File, file_len: u64, data_start: u64) -> (Vec<IndexEntry>, Vec<u64>) {
        let mut frames = Vec::new();
        let mut cps = Vec::new();
        let mut pos = data_start;
        while pos + CHUNK_HDR_LEN <= file_len {
            let (t, step, payload) = match read_chunk(f, file_len, pos) {
                Ok(c) => c,
                Err(_) => break,
            };
            match t {
                CHUNK_FRAME => {
                    if payload.len() < 8 {
                        break;
                    }
                    let sl = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
                    if 8 + sl > payload.len() {
                        break;
                    }
                    match parse_summary(&payload[8..8 + sl]) {
                        Ok(s) => frames.push(IndexEntry {
                            step,
                            time: s.time,
                            offset: pos,
                        }),
                        Err(_) => break,
                    }
                }
                CHUNK_CHECKPOINT => cps.push(pos),
                _ => {}
            }
            pos = align64(pos + CHUNK_HDR_LEN + payload.len() as u64);
        }
        (frames, cps)
    }

    pub fn header(&self) -> &StaticHeader {
        &self.header
    }

    pub fn num_frames(&self) -> usize {
        self.frames.len()
    }

    pub fn recovered_from_crash(&self) -> bool {
        self.recovered
    }

    fn entry(&self, idx: usize) -> io::Result<IndexEntry> {
        self.frames.get(idx).copied().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("frame index {} out of range ({})", idx, self.frames.len()),
            )
        })
    }

    fn read_frame_payload(&self, idx: usize) -> io::Result<Vec<u8>> {
        let e = self.entry(idx)?;
        let mut f = self.file.lock().map_err(|_| bad("file lock poisoned"))?;
        let (t, _step, payload) = read_chunk(&mut f, self.file_len, e.offset)?;
        if t != CHUNK_FRAME {
            return Err(bad("indexed chunk is not a frame"));
        }
        Ok(payload)
    }

    /// O(1) summary read: only the chunk header, the summary length prefix and the
    /// summary JSON are read. The particle payload is neither read nor checksummed.
    pub fn read_frame_summary(&self, idx: usize) -> io::Result<FrameSummary> {
        let e = self.entry(idx)?;
        let mut f = self.file.lock().map_err(|_| bad("file lock poisoned"))?;
        let head = read_exact_at(&mut f, self.file_len, e.offset, FRAME_PREFIX_LEN)?;
        let h = parse_chunk_header(&head[..CHUNK_HDR_LEN as usize]);
        if h.chunk_type != CHUNK_FRAME {
            return Err(bad("indexed chunk is not a frame"));
        }
        if h.payload_len < 8 {
            return Err(bad("frame payload too short"));
        }
        let sl = u32::from_le_bytes(head[32..36].try_into().unwrap()) as u64;
        if 8 + sl > h.payload_len {
            return Err(bad("frame summary length out of range"));
        }
        let json = read_exact_at(&mut f, self.file_len, e.offset + FRAME_PREFIX_LEN, sl)?;
        parse_summary(&json)
    }

    pub fn read_frame(
        &self,
        idx: usize,
    ) -> io::Result<(FrameSummary, Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u8>)> {
        let payload = self.read_frame_payload(idx)?;
        parse_frame_payload(&payload, self.header.n_particles as usize)
    }

    pub fn read_latest_checkpoint(&self) -> io::Result<Option<serde_json::Value>> {
        let mut f = self.file.lock().map_err(|_| bad("file lock poisoned"))?;
        let last = if self.recovered {
            self.checkpoints.last().copied()
        } else {
            // Footer index lists frames only: walk chunk headers (no payload reads).
            let mut pos = self.data_start;
            let mut last = None;
            while pos + CHUNK_HDR_LEN <= self.scan_end {
                let h = match read_chunk_header(&mut f, self.file_len, pos) {
                    Ok(h) => h,
                    Err(_) => break,
                };
                if !(CHUNK_FRAME..=CHUNK_FOOTER).contains(&h.chunk_type) {
                    break;
                }
                if h.chunk_type == CHUNK_CHECKPOINT {
                    last = Some(pos);
                }
                pos = align64(pos + CHUNK_HDR_LEN + h.payload_len);
            }
            last
        };
        match last {
            None => Ok(None),
            Some(off) => {
                let (t, _s, payload) = read_chunk(&mut f, self.file_len, off)?;
                if t != CHUNK_CHECKPOINT {
                    return Err(bad("expected checkpoint chunk"));
                }
                let v = serde_json::from_slice(&payload).map_err(|e| bad(e.to_string()))?;
                Ok(Some(v))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    static COUNTER: AtomicU32 = AtomicU32::new(0);

    fn tmp_path(tag: &str) -> std::path::PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        std::env::temp_dir().join(format!("sedpack_{}_{}_{}.sedpack", tag, std::process::id(), n))
    }

    fn header(n: u32) -> StaticHeader {
        StaticHeader {
            version: 1,
            precision: "f32".to_string(),
            units: UnitSystem {
                l0_m: 1e-3,
                rho0_kg_m3: 2650.0,
                e0_pa: 1e7,
                m0_kg: 1e-6,
                t0_s: 1e-3,
                f0_n: 1e-2,
                v0_m_s: 1.0,
                a0_m_s2: 1e3,
            },
            n_particles: n,
            radii: (0..n).map(|i| 0.5 + i as f64 * 0.01).collect(),
            mat_ids: vec![0; n as usize],
            container: serde_json::json!({"type": "box", "width": 10.0}),
        }
    }

    fn summary(step: u64) -> FrameSummary {
        FrameSummary {
            step,
            time: step as f64 * 0.001,
            n_active: 3,
            kinetic_energy: 1.5 + step as f64,
            mean_stress_zz: -2.0,
            porosity: 0.4,
            platen_z: 9.0,
            max_overlap_ratio: 0.01,
        }
    }

    fn arrays(step: u64) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u8>) {
        let s = step as f32;
        (
            vec![[s, s + 1.0, s + 2.0], [0.5, 0.25, -1.0], [3.0, 2.0, 1.0]],
            vec![[0.0, 0.0, -s], [1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]],
            vec![1, 0, 1],
        )
    }

    #[test]
    fn roundtrip_frames() {
        let path = tmp_path("rt");
        let mut w = SedpackWriter::create(&path, &header(3)).unwrap();
        for step in [0u64, 10, 20] {
            let (p, v, a) = arrays(step);
            w.append_frame(&summary(step), &p, &v, &a).unwrap();
        }
        w.finish().unwrap();

        let r = SedpackReader::open(&path).unwrap();
        assert!(!r.recovered_from_crash());
        assert_eq!(r.num_frames(), 3);
        assert_eq!(r.header().n_particles, 3);
        assert_eq!(r.header().radii.len(), 3);
        assert_eq!(r.read_frame_summary(1).unwrap().step, 10);
        let (s, p, v, a) = r.read_frame(2).unwrap();
        let (ep, ev, ea) = arrays(20);
        assert_eq!(s.step, 20);
        assert_eq!(p, ep);
        assert_eq!(v, ev);
        assert_eq!(a, ea);
        assert!(r.read_frame(3).is_err());
        assert!(r.read_latest_checkpoint().unwrap().is_none());
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[0..8], MAGIC);
        assert_eq!(&bytes[bytes.len() - 8..], END_MAGIC);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn checkpoint_roundtrip() {
        let path = tmp_path("cp");
        let mut w = SedpackWriter::create(&path, &header(3)).unwrap();
        let (p, v, a) = arrays(5);
        w.append_frame(&summary(5), &p, &v, &a).unwrap();
        w.append_checkpoint(&serde_json::json!({"step": 5, "tag": "first"}))
            .unwrap();
        w.append_frame(&summary(6), &p, &v, &a).unwrap();
        w.append_checkpoint(&serde_json::json!({"step": 6, "tag": "second"}))
            .unwrap();
        w.finish().unwrap();

        let r = SedpackReader::open(&path).unwrap();
        assert_eq!(r.num_frames(), 2);
        let cp = r.read_latest_checkpoint().unwrap().unwrap();
        assert_eq!(cp["tag"], "second");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn truncated_crash_recovery() {
        let path = tmp_path("crash");
        let mut w = SedpackWriter::create(&path, &header(3)).unwrap();
        for step in [0u64, 1, 2] {
            let (p, v, a) = arrays(step);
            w.append_frame(&summary(step), &p, &v, &a).unwrap();
            if step == 1 {
                w.append_checkpoint(&serde_json::json!({"step": 1})).unwrap();
            }
        }
        drop(w); // no finish(): no footer

        let r = SedpackReader::open(&path).unwrap();
        assert!(r.recovered_from_crash());
        assert_eq!(r.num_frames(), 3);

        // Truncate mid-way through the last frame.
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 10]).unwrap();
        let r = SedpackReader::open(&path).unwrap();
        assert!(r.recovered_from_crash());
        assert_eq!(r.num_frames(), 2);
        assert_eq!(r.read_frame_summary(1).unwrap().step, 1);
        let cp = r.read_latest_checkpoint().unwrap().unwrap();
        assert_eq!(cp["step"], 1);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn nan_summary_roundtrip() {
        let mut bad_summary = summary(7);
        bad_summary.time = f64::NAN;
        bad_summary.kinetic_energy = f64::NAN;
        bad_summary.porosity = f64::INFINITY;
        let (p, v, a) = arrays(7);

        // Clean finish (footer index path).
        let path = tmp_path("nan_footer");
        let mut w = SedpackWriter::create(&path, &header(3)).unwrap();
        w.append_frame(&summary(6), &p, &v, &a).unwrap();
        w.append_frame(&bad_summary, &p, &v, &a).unwrap();
        w.finish().unwrap();

        let r = SedpackReader::open(&path).unwrap();
        assert!(!r.recovered_from_crash());
        assert_eq!(r.num_frames(), 2);
        let s = r.read_frame_summary(1).unwrap();
        assert_eq!(s.step, 7);
        assert!(s.time.is_nan());
        assert!(s.kinetic_energy.is_nan());
        assert!(s.porosity.is_nan());
        assert_eq!(s.mean_stress_zz, -2.0);
        let (s2, p2, _v2, _a2) = r.read_frame(1).unwrap();
        assert!(s2.kinetic_energy.is_nan());
        assert_eq!(p2, p);
        // Finite frame untouched.
        assert_eq!(r.read_frame_summary(0).unwrap().kinetic_energy, 7.5);
        std::fs::remove_file(&path).ok();

        // Crash path (rescan must not stop at the NaN frame).
        let path = tmp_path("nan_crash");
        let mut w = SedpackWriter::create(&path, &header(3)).unwrap();
        w.append_frame(&bad_summary, &p, &v, &a).unwrap();
        w.append_frame(&summary(8), &p, &v, &a).unwrap();
        drop(w);

        let r = SedpackReader::open(&path).unwrap();
        assert!(r.recovered_from_crash());
        assert_eq!(r.num_frames(), 2);
        assert!(r.read_frame_summary(0).unwrap().kinetic_energy.is_nan());
        assert_eq!(r.read_frame_summary(1).unwrap().step, 8);
        std::fs::remove_file(&path).ok();
    }
}
