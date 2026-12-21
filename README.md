<p align="center"><img src="image/logo.png" alt="pySedPack" width="220"></p>

# pySedPack

**pySedPack** is a Python package (import name `pysedpack`) that simulates how sediment settles and then compacts. It uses the Discrete Element Method (DEM) to model grain-scale deposition, burial and mechanical compaction. From the resulting packings it estimates porosity, Intergranular Volume (IGV) and permeability. A compiled Rust core does the heavy computation. The Python layer is a thin, NumPy-friendly interface.

## Overview and Key Capabilities

- **2D and 3D settling.** Grains fall and pack under gravity in two or three dimensions. Initial packings can be compared against the Random Close Packing (RCP) limit [16].
- **One-way fluid coupling.** The fluid acts on the grains but the grains do not act back on the fluid. Single-grain drag follows the Ferguson–Church universal settling-velocity equation [7]. Hindered settling in concentrated suspensions follows the Di Felice voidage function [8].
- **Multi-Sphere Clumps (MSC).** Non-spherical grains are built from rigidly joined overlapping spheres.
- **Tier-B bonded ductile clusters (toggleable).** Bonded-particle clusters [6] represent ductile grains, for example mica that bends and soft lithic fragments that deform. Their effect on compaction follows the lithic-sand experiments of Pittman and Larese [12].
- **CPU convex sphero-polyhedra (toggleable).** Angular grains are convex polyhedra with about 10% edge rounding. The Central Processing Unit (CPU) resolves their contacts with the Gilbert–Johnson–Keerthi (GJK) distance algorithm [17] and the Expanding Polytope Algorithm (EPA) for penetration depth [18].
- **Contact mechanics.** Normal and tangential contact use Hertz [1] and Mindlin [2] theory inside the DEM framework of Cundall and Strack [3]. Elastic-plastic and adhesive contact behaviour follows Thornton and Ning [5]. The fluid–particle coupling formulation follows Tsuji et al. [4]. Fabric statistics follow Christoffersen et al. [9].
- **Mechanical compaction up to about 50 MPa.** Vertical or oblique platens load the packing. Compaction curves are compared with IGV compaction curves for rigid-grain sandstones [10].
- **Built-in Rust voxelizer with permeability estimates.** Packings are voxelized to a pore-space image. Permeability is then estimated with Kozeny–Carman [13], Berg [14] and Rumpf–Gupte [15] relations. Porosity–permeability dependence on texture is discussed in [11].
- **Virtual blue-epoxy thin sections.** Synthetic thin-section images of the packing, with the pore space shown in blue.
- **Streamable `.sedpack` snapshots** for long runs, and **`.vtp` export** (Visualization Toolkit PolyData, VTP) for 3D viewers.
- **Graphics Processing Unit (GPU) acceleration is on by default** through `wgpu`, with compute kernels written in the WebGPU Shading Language (WGSL). If no suitable GPU is found, a **deterministic Rayon CPU fallback** is used instead.
- **Optional Pore Network Modeling (PNM)** for permeability, through external packages (see Installation).

## Installation

```bash
pip install pysedpack
```

Install from a repository checkout:

```bash
pip install .
```

**Core dependencies:** `numpy>=1.24`, `fastapi>=0.110`, `uvicorn>=0.27`, `python-multipart>=0.0.9`. pySedPack works on Python 3.10–3.14 on Windows, macOS (Intel and Apple Silicon) and Linux (x86_64 and aarch64). Prebuilt wheels are provided for each platform's Application Binary Interface (ABI).

**Optional add-ons**, each installed on its own line:

```bash
pip install matplotlib      # 2D plots, compaction curves, virtual blue-epoxy thin sections
pip install pyvista         # interactive 3D visualization
pip install porespy          # pore-network extraction (Python >=3.11)
pip install openpnm          # pore-network flow modeling (Python >=3.11)
```

## Quickstart (Python)

```python
import pysedpack as sp

# 1. Settling: 3D, one-way fluid coupling (Ferguson-Church drag), multi-sphere clumps
grains = [sp.GrainSpec(name="quartz", d50_um=250.0, sorting_phi=0.5, shape="clump")]
box = sp.Container.box(width_mm=4.0, depth_mm=4.0, height_mm=8.0, lateral="fixed")
sim = sp.Simulation(grains=grains, container=box, fluid=sp.FluidSpec(), n_grains=300, seed=42)
run = sim.run(deposit=sp.DepositConfig(), n_steps=20000)
print("porosity after settling:", run.bulk_porosity)

# 2. Compaction: vertical platen up to 50 MPa effective stress
run = sim.run(
    deposit=sp.DepositConfig(),
    compact=sp.CompactionSchedule(target_stress_mpa=50.0),
    n_steps=20000,
    snapshot_path="run.sedpack",
)
print("final porosity:", run.compaction_history[-1]["porosity"])

# 3. Permeability from the voxelized pore space (Kozeny-Carman, Berg, Rumpf-Gupte)
print(run.poroperm())
```

## Interactive app

```bash
pysedpack-app  # opens the app in your browser
```

The local browser app walks through five steps:

1. **Setup** — choose a preset (Mature Quartz, Mica Still, Mica Flowing) or open a JSON setup / `.sedpack` file, and set container and solver options.
2. **Grains & Fluid** — edit grain populations, grading distribution (random, fining upward, coarsening upward, layered), and ambient fluid flow.
3. **Simulate** — arrange Settling, Fluid Flow, Vibration, and Compaction tracks on an interactive multi-track timeline (supporting batch or continuous release) and run with live stage progress and Cancel.
4. **Thin Section & Poro-Perm** — inspect virtual blue-epoxy thin sections, compaction curves, and permeability estimates (plus optional Pore Network Modeling), and export PNG, CSV, `.vtp`, or `.sedpack`.
5. **Visual** — scrub smoothly forward and backward through simulation time in a 3D WebGL viewer with orbit/zoom/pan, synced 2D cross-section and monitoring curves, and 720p H.264 MP4 export.

## Command-Line Interface (CLI) Quickstart

```bash
pysedpack info                                                  # version, GPU/CPU backend, platform
pysedpack run --n-grains 500 --output-snapshot run.sedpack       # settle (and optionally compact) a pack
pysedpack run --n-grains 500 --stress-mpa 50 --ductile-fraction 0.2 --ductile-mode bonded
pysedpack benchmark                                             # run the physics verification suite
pysedpack thin-section --input run.sedpack --output thin.png     # virtual blue-epoxy thin section
pysedpack export-vtp --input run.sedpack --output run.vtp        # export for 3D viewers
```

## Example Notebooks

- `notebooks/01_settling_and_packing.ipynb`
- `notebooks/02_compaction_and_ductile_deformation.ipynb`
- `notebooks/03_thin_section_and_poroperm.ipynb`

## References

1. Hertz, H. (1882). Ueber die Berührung fester elastischer Körper. *Journal für die reine und angewandte Mathematik*, 92, 156–171. https://doi.org/10.1515/crll.1882.92.156
2. Mindlin, R. D. (1949). Compliance of Elastic Bodies in Contact. *Journal of Applied Mechanics*, 16(3), 259–268. https://doi.org/10.1115/1.4009973
3. Cundall, P. A., & Strack, O. D. L. (1979). A discrete numerical model for granular assemblies. *Géotechnique*, 29(1), 47–65. https://doi.org/10.1680/geot.1979.29.1.47
4. Tsuji, Y., Tanaka, T., & Ishida, T. (1992). Lagrangian numerical simulation of plug flow of cohesionless particles in a horizontal pipe. *Powder Technology*, 71(3), 239–250. https://doi.org/10.1016/0032-5910(92)88030-l
5. Thornton, C., & Ning, Z. (1998). A theoretical model for the stick/bounce behaviour of adhesive, elastic-plastic spheres. *Powder Technology*, 99(2), 154–162. https://doi.org/10.1016/s0032-5910(98)00099-0
6. Potyondy, D. O., & Cundall, P. A. (2004). A bonded-particle model for rock. *International Journal of Rock Mechanics and Mining Sciences*, 41(8), 1329–1364. https://doi.org/10.1016/j.ijrmms.2004.09.011
7. Ferguson, R. I., & Church, M. (2004). A Simple Universal Equation for Grain Settling Velocity. *Journal of Sedimentary Research*, 74(6), 933–937. https://doi.org/10.1306/051204740933
8. Di Felice, R. (1994). The voidage function for fluid-particle interaction systems. *International Journal of Multiphase Flow*, 20(1), 153–159. https://doi.org/10.1016/0301-9322(94)90011-6
9. Christoffersen, J., Mehrabadi, M. M., & Nemat-Nasser, S. (1981). A Micromechanical Description of Granular Material Behavior. *Journal of Applied Mechanics*, 48(2), 339–344. https://doi.org/10.1115/1.3157619
10. Paxton, S. T., Szabo, J. O., Ajdukiewicz, J. M., & Klimentidis, R. E. (2002). Construction of an Intergranular Volume Compaction Curve for Evaluating and Predicting Compaction and Porosity Loss in Rigid-Grain Sandstone Reservoirs. *AAPG Bulletin*, 86(12), 2047–2067. https://doi.org/10.1306/61eeddfa-173e-11d7-8645000102c1865d
11. Beard, D. C., & Weyl, P. K. (1973). Influence of Texture on Porosity and Permeability of Unconsolidated Sand. *AAPG Bulletin*, 57(2), 349–369. https://doi.org/10.1306/819a4272-16c5-11d7-8645000102c1865d
12. Pittman, E. D., & Larese, R. E. (1991). Compaction of Lithic Sands: Experimental Results and Applications. *AAPG Bulletin*, 75(8), 1279–1299. https://doi.org/10.1306/0c9b292f-1710-11d7-8645000102c1865d
13. Carman, P. C. (1937 / reprinted 1997). Fluid flow through granular beds. *Transactions of the Institution of Chemical Engineers*, 15, 150–166 (reprinted in *Chemical Engineering Research and Design*, 75, S32–S48). https://doi.org/10.1016/s0263-8762(97)80003-2
14. Berg, R. R. (1970). Method for Determining Permeability from Reservoir Rock Properties. *Transactions of the Gulf Coast Association of Geological Societies*, 20, 303–317. https://archives.datapages.com/data/gcags/data/020/020001/0303.htm
15. Rumpf, H., & Gupte, A. R. (1971). Einflüsse der Porosität und Korngrößenverteilung im Widerstandsgesetz der Porenströmung. *Chemie Ingenieur Technik*, 43(6), 367–375. https://doi.org/10.1002/cite.330430610
16. Finney, J. L. (1970). Random packings and the structure of simple liquids. I. The geometry of random close packing. *Proceedings of the Royal Society of London. A. Mathematical and Physical Sciences*, 319(1539), 479–493. https://doi.org/10.1098/rspa.1970.0189
17. Gilbert, E. G., Johnson, D. W., & Keerthi, S. S. (1988). A fast procedure for computing the distance between complex objects in three-dimensional space. *IEEE Journal on Robotics and Automation*, 4(2), 193–203. https://doi.org/10.1109/56.2083
18. van den Bergen, G. (2003). Convex Objects. In *Collision Detection in Interactive 3D Environments* (pp. 105–169). Morgan Kaufmann. https://doi.org/10.1016/b978-1-55860-801-6.50006-4

## License

pySedPack is released under the GNU Affero General Public License, version 3 or later (`AGPL-3.0-or-later`).
