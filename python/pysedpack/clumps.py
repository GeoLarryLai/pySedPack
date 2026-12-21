"""Multi-sphere rigid clump templates for non-spherical sediment grains."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class ClumpTemplate:
    """Rigid multi-sphere clump template centered at its center of mass.

    Attributes:
        name: Human-readable template identifier.
        shape: Shape family name (``"sphere"``, ``"ellipsoid"``, ``"platy"``, ``"angular"``).
        local_offsets_m: Sub-sphere centers relative to COM, shape ``(K, 3)``, in meters.
        sub_radii_m: Sub-sphere radii, shape ``(K,)``, in meters.
        equiv_diameter_m: Volume-equivalent sphere diameter in meters.
    """

    name: str
    shape: str
    local_offsets_m: np.ndarray
    sub_radii_m: np.ndarray
    equiv_diameter_m: float

    def __post_init__(self) -> None:
        self.local_offsets_m = np.asarray(self.local_offsets_m, dtype=np.float64)
        self.sub_radii_m = np.asarray(self.sub_radii_m, dtype=np.float64)
        self.equiv_diameter_m = float(self.equiv_diameter_m)
        if self.local_offsets_m.ndim != 2 or self.local_offsets_m.shape[1] != 3:
            raise ValueError(
                f"local_offsets_m must have shape (K, 3), got {self.local_offsets_m.shape}"
            )
        if self.sub_radii_m.ndim != 1 or self.sub_radii_m.shape[0] != self.local_offsets_m.shape[0]:
            raise ValueError(
                f"sub_radii_m must have shape ({self.local_offsets_m.shape[0]},), "
                f"got {self.sub_radii_m.shape}"
            )
        if self.equiv_diameter_m <= 0.0:
            raise ValueError("equiv_diameter_m must be positive")
        if np.any(self.sub_radii_m <= 0.0):
            raise ValueError("All sub_radii_m entries must be positive")

    @property
    def n_spheres(self) -> int:
        """Number of constituent sub-spheres."""
        return int(self.sub_radii_m.shape[0])


def _sphere_volume(diameter_m: float) -> float:
    return (math.pi / 6.0) * (diameter_m ** 3)


def _union_volume_and_com(
    offsets: np.ndarray,
    radii: np.ndarray,
    grid_n: int = 48,
) -> tuple[float, np.ndarray]:
    """Deterministically estimate union volume and center of mass of overlapping spheres."""
    k = radii.shape[0]
    if k == 1:
        vol = (4.0 / 3.0) * math.pi * float(radii[0] ** 3)
        return vol, offsets[0].copy()

    lo = np.min(offsets - radii[:, None], axis=0)
    hi = np.max(offsets + radii[:, None], axis=0)
    spans = hi - lo
    if np.any(spans <= 0.0):
        raise ValueError("Degenerate clump bounding box")

    # Allocate grid points proportionally to axis span while keeping total ~grid_n^3
    max_span = float(np.max(spans))
    counts = np.maximum(12, np.round(grid_n * (spans / max_span)).astype(int))
    axes = [
        np.linspace(lo[d] + 0.5 * spans[d] / counts[d], hi[d] - 0.5 * spans[d] / counts[d], counts[d])
        for d in range(3)
    ]
    gx, gy, gz = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    pts = np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=1)

    inside = np.zeros(pts.shape[0], dtype=bool)
    for i in range(k):
        diff = pts - offsets[i]
        dist2 = np.einsum("ij,ij->i", diff, diff)
        inside |= dist2 <= (radii[i] ** 2)

    voxel_vol = float(np.prod(spans / counts))
    n_inside = int(np.count_nonzero(inside))
    if n_inside == 0:
        weights = radii ** 3
        com = np.sum(offsets * weights[:, None], axis=0) / np.sum(weights)
        vol = float(np.sum((4.0 / 3.0) * math.pi * (radii ** 3)))
        return vol, com

    vol = n_inside * voxel_vol
    com = np.mean(pts[inside], axis=0)
    return vol, com


def _center_and_volume_match(
    offsets: np.ndarray,
    radii: np.ndarray,
    equiv_diameter_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift clump to its union COM and uniformly scale to match equiv_diameter_m."""
    vol, com = _union_volume_and_com(offsets, radii)
    target_vol = _sphere_volume(equiv_diameter_m)
    scale = (target_vol / vol) ** (1.0 / 3.0)
    centered_offsets = (offsets - com[None, :]) * scale
    scaled_radii = radii * scale
    return centered_offsets, scaled_radii


def make_sphere_clump(diameter_m: float) -> ClumpTemplate:
    """Create a single-sphere clump template at the origin."""
    if diameter_m <= 0.0:
        raise ValueError("diameter_m must be positive")
    return ClumpTemplate(
        name="sphere",
        shape="sphere",
        local_offsets_m=np.zeros((1, 3), dtype=np.float64),
        sub_radii_m=np.array([0.5 * float(diameter_m)], dtype=np.float64),
        equiv_diameter_m=float(diameter_m),
    )


def make_ellipsoid_clump(
    equiv_diameter_m: float,
    aspect_ratio: float = 2.0,
    n_spheres: int = 3,
) -> ClumpTemplate:
    """Create a prolate ellipsoid clump along the x-axis, volume-matched to equiv_diameter_m."""
    if equiv_diameter_m <= 0.0:
        raise ValueError("equiv_diameter_m must be positive")
    if aspect_ratio < 1.0:
        raise ValueError("aspect_ratio must be >= 1.0")
    if n_spheres < 1:
        raise ValueError("n_spheres must be >= 1")
    if n_spheres == 1 or math.isclose(aspect_ratio, 1.0):
        return make_sphere_clump(equiv_diameter_m)

    # Unit minor semi-axis b = 1, major semi-axis a = aspect_ratio.
    # Place spheres along x in [-(a - b), +(a - b)] with ellipsoidal profile radii.
    b = 1.0
    a = float(aspect_ratio)
    half_span = a - b
    xs = np.linspace(-half_span, half_span, n_spheres, dtype=np.float64)
    offsets = np.zeros((n_spheres, 3), dtype=np.float64)
    offsets[:, 0] = xs

    # Ellipsoid cross-section radius at each center (capped from below for smooth overlap)
    profile = np.sqrt(np.maximum(0.25, 1.0 - (xs / a) ** 2))
    radii = b * profile

    offsets_m, radii_m = _center_and_volume_match(offsets, radii, equiv_diameter_m)
    return ClumpTemplate(
        name=f"ellipsoid_ar{aspect_ratio:.2g}_n{n_spheres}",
        shape="ellipsoid",
        local_offsets_m=offsets_m,
        sub_radii_m=radii_m,
        equiv_diameter_m=float(equiv_diameter_m),
    )


def make_platy_mica_clump(
    equiv_diameter_m: float,
    aspect_ratio: float = 5.0,
    n_spheres: int = 7,
) -> ClumpTemplate:
    """Create a thin hexagonal platy mica raft in the xy-plane, volume-matched."""
    if equiv_diameter_m <= 0.0:
        raise ValueError("equiv_diameter_m must be positive")
    if aspect_ratio < 1.0:
        raise ValueError("aspect_ratio must be >= 1.0")
    if n_spheres < 1:
        raise ValueError("n_spheres must be >= 1")
    if n_spheres == 1:
        return make_sphere_clump(equiv_diameter_m)

    # 1 center sphere + (n_spheres - 1) perimeter spheres (default 1 + 6 hexagonal raft)
    r_sub = 1.0
    # Keep perimeter spheres overlapping the center sphere while honoring aspect_ratio
    ring_radius = min(float(aspect_ratio) - 1.0, 1.75) * r_sub
    ring_radius = max(ring_radius, 0.5 * r_sub)

    n_perim = n_spheres - 1
    angles = np.linspace(0.0, 2.0 * math.pi, n_perim, endpoint=False, dtype=np.float64)
    offsets = np.zeros((n_spheres, 3), dtype=np.float64)
    offsets[1:, 0] = ring_radius * np.cos(angles)
    offsets[1:, 1] = ring_radius * np.sin(angles)
    radii = np.full(n_spheres, r_sub, dtype=np.float64)

    offsets_m, radii_m = _center_and_volume_match(offsets, radii, equiv_diameter_m)
    return ClumpTemplate(
        name=f"platy_ar{aspect_ratio:.2g}_n{n_spheres}",
        shape="platy",
        local_offsets_m=offsets_m,
        sub_radii_m=radii_m,
        equiv_diameter_m=float(equiv_diameter_m),
    )


def make_angular_clast_clump(
    equiv_diameter_m: float,
    n_spheres: int = 4,
    seed: int = 0,
) -> ClumpTemplate:
    """Create a tetrahedral/irregular overlapping angular clast, volume-matched."""
    if equiv_diameter_m <= 0.0:
        raise ValueError("equiv_diameter_m must be positive")
    if n_spheres < 1:
        raise ValueError("n_spheres must be >= 1")
    if n_spheres == 1:
        return make_sphere_clump(equiv_diameter_m)

    rng = np.random.default_rng(seed)

    if n_spheres == 4:
        base_dirs = np.array(
            [
                [1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
            ],
            dtype=np.float64,
        )
        base_dirs /= np.linalg.norm(base_dirs, axis=1, keepdims=True)
    else:
        # Fibonacci sphere directions for general n_spheres
        indices = np.arange(n_spheres, dtype=np.float64) + 0.5
        phi = np.arccos(1.0 - 2.0 * indices / n_spheres)
        theta = math.pi * (1.0 + math.sqrt(5.0)) * indices
        base_dirs = np.stack(
            (np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)),
            axis=1,
        )

    # Add controlled seeded irregularity while maintaining strong overlap
    jitter = rng.normal(loc=0.0, scale=0.12, size=base_dirs.shape)
    dirs = base_dirs + jitter
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs /= np.maximum(norms, 1e-12)

    radial_dist = rng.uniform(0.45, 0.70, size=(n_spheres, 1))
    offsets = dirs * radial_dist
    radii = rng.uniform(0.75, 1.05, size=n_spheres)

    offsets_m, radii_m = _center_and_volume_match(offsets, radii, equiv_diameter_m)
    return ClumpTemplate(
        name=f"angular_n{n_spheres}_s{seed}",
        shape="angular",
        local_offsets_m=offsets_m,
        sub_radii_m=radii_m,
        equiv_diameter_m=float(equiv_diameter_m),
    )


def build_clump_template(
    shape: str,
    equiv_diameter_m: float,
    seed: int = 0,
) -> ClumpTemplate:
    """Dispatch clump template construction by shape name."""
    key = shape.strip().lower()
    if key == "sphere":
        return make_sphere_clump(equiv_diameter_m)
    if key == "ellipsoid":
        return make_ellipsoid_clump(equiv_diameter_m)
    if key == "platy":
        return make_platy_mica_clump(equiv_diameter_m)
    if key == "angular":
        return make_angular_clast_clump(equiv_diameter_m, seed=seed)
    raise ValueError(
        f"Unknown clump shape {shape!r}; expected one of 'sphere', 'ellipsoid', 'platy', 'angular'"
    )


def make_ductile_lithic_clump(
    equiv_diameter_m: float,
    n_subspheres: int = 7,
    seed: int = 0,
) -> ClumpTemplate:
    """Build a soft ductile lithic grain cluster (center + surrounding shell) suitable for Tier-B bonding.

    When placed with `ductile_mode="bonded"`, sub-spheres are linked by parallel bonds with a
    plastic hinge so the lithic grain flattens and extrudes into pore throats under compaction.
    """
    if equiv_diameter_m <= 0.0:
        raise ValueError("equiv_diameter_m must be > 0")
    n = max(4, min(int(n_subspheres), 13))
    r_eq = 0.5 * equiv_diameter_m
    rng = np.random.default_rng(seed)
    # Center sub-sphere + Fibonacci-distributed outer shell at distance ~1.15 * r_sub
    r_sub = r_eq / (n ** (1.0 / 3.0)) * 1.08
    offsets = [[0.0, 0.0, 0.0]]
    n_shell = n - 1
    golden = np.pi * (3.0 - np.sqrt(5.0))
    for k in range(n_shell):
        y = 1.0 - (k + 0.5) * 2.0 / n_shell
        rad = float(np.sqrt(max(1.0 - y * y, 0.0)))
        theta = golden * k + float(rng.uniform(-0.15, 0.15))
        dist = 1.15 * r_sub * float(rng.uniform(0.92, 1.08))
        offsets.append([dist * rad * float(np.cos(theta)), dist * y, dist * rad * float(np.sin(theta))])
    arr = np.asarray(offsets, dtype=np.float64)
    arr -= arr.mean(axis=0, keepdims=True)
    radii = np.full(len(arr), r_sub, dtype=np.float64)
    return ClumpTemplate(
        name="ductile_lithic",
        shape="ductile_lithic",
        local_offsets_m=arr,
        sub_radii_m=radii,
        equiv_diameter_m=equiv_diameter_m,
    )
