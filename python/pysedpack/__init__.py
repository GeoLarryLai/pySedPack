"""pySedPack -- Sediment granular deposition, compaction, and poroperm simulation."""

from .benchmarks import (
    BEARD_WEYL_1973_POROSITY,
    FINNEY_RCP_PACKING_FRACTION,
    FINNEY_RCP_POROSITY,
    FINNEY_RCP_RANGE,
    PAXTON_2002_RIGID_IGV,
    PITTMAN_LARESE_1991_CURVES,
    ferguson_church_settling_velocity_m_s,
    kozeny_carman_m2,
    run_benchmark_suite,
    run_dpmp_benchmark,
    run_ferguson_church_benchmark,
    run_poroperm_benchmark,
)
from .clumps import (
    ClumpTemplate,
    build_clump_template,
    make_angular_clast_clump,
    make_ductile_lithic_clump,
    make_ellipsoid_clump,
    make_platy_mica_clump,
    make_sphere_clump,
)
from .mesh_io import load_grain_mesh_vertices, mesh_principal_extents
from .poroperm import (
    areal_void_fraction_2d,
    berg_permeability_m2,
    estimate_poroperm,
    kozeny_carman_from_sv,
    rumpf_gupte_permeability_m2,
)
from .simulation import Simulation, SimulationRun, gpu_info
from .snapshot import FrameData, SedpackReader, SedpackWriter, StaticHeader
from .specs import (
    CompactionSchedule,
    Container,
    DepositConfig,
    FluidSpec,
    FrameSummary,
    GrainSpec,
    PoropermResult,
    VibrationSpec,
)
from .units import (
    DARCY_TO_M2,
    GRAVITY_STANDARD_M_S2,
    MILLIDARCY_TO_M2,
    UnitSystem,
    auto_softened_modulus,
    ferguson_church_terminal_velocity,
    perm_darcy_to_m2,
    perm_m2_to_darcy,
    perm_m2_to_md,
    perm_md_to_m2,
)
from .viz import (
    export_animation,
    export_vtp,
    plot_polyhedra_3d,
    plot_polyhedra_thin_section,
    plot_compaction_curve,
    plot_pack_2d,
    plot_thin_section,
    plot_virtual_thin_section,
    view_3d_pyvista,
)

ContainerSpec = Container
CompactionSpec = CompactionSchedule

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "UnitSystem",
    "DARCY_TO_M2",
    "MILLIDARCY_TO_M2",
    "GRAVITY_STANDARD_M_S2",
    "auto_softened_modulus",
    "ferguson_church_terminal_velocity",
    "perm_m2_to_md",
    "perm_md_to_m2",
    "perm_m2_to_darcy",
    "perm_darcy_to_m2",
    "GrainSpec",
    "load_grain_mesh_vertices",
    "mesh_principal_extents",
    "FluidSpec",
    "Container",
    "DepositConfig",
    "VibrationSpec",
    "CompactionSchedule",
    "FrameSummary",
    "PoropermResult",
    "ClumpTemplate",
    "make_sphere_clump",
    "make_ellipsoid_clump",
    "make_platy_mica_clump",
    "make_angular_clast_clump",
    "build_clump_template",
    "kozeny_carman_from_sv",
    "berg_permeability_m2",
    "rumpf_gupte_permeability_m2",
    "estimate_poroperm",
    "areal_void_fraction_2d",
    "plot_pack_2d",
    "plot_polyhedra_3d",
    "plot_polyhedra_thin_section",
    "export_animation",
    "plot_virtual_thin_section",
    "plot_compaction_curve",
    "export_vtp",
    "view_3d_pyvista",
    "StaticHeader",
    "FrameData",
    "SedpackWriter",
    "SedpackReader",
    "Simulation",
    "SimulationRun",
    "FINNEY_RCP_POROSITY",
    "FINNEY_RCP_PACKING_FRACTION",
    "FINNEY_RCP_RANGE",
    "BEARD_WEYL_1973_POROSITY",
    "PAXTON_2002_RIGID_IGV",
    "PITTMAN_LARESE_1991_CURVES",
    "kozeny_carman_m2",
]
