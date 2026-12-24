<p align="center"><img src="image/logo.png" alt="pySedPack" width="220"></p>
<p align="center">
<a href="https://zenodo.org/"><img src="https://img.shields.io/badge/DOI-pending-blue" alt="DOI"></a> <a href="https://github.com/GeoLarryLai/pySedPack/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-lightgrey" alt="License"></a>
<br>
<a href="https://pypi.org/project/pysedpack/"><img src="https://img.shields.io/badge/python-3.10%2B-lightgrey" alt="Python versions"></a> <a href="https://pypi.org/project/pysedpack/"><img src="https://img.shields.io/pypi/v/pysedpack?color=orange" alt="PyPI version"></a> <a href="https://pepy.tech/projects/pysedpack"><img src="https://img.shields.io/pepy/dt/pysedpack?label=pypi%20downloads&color=orange" alt="PyPI downloads"></a> <a href="https://anaconda.org/conda-forge/pysedpack"><img src="https://img.shields.io/conda/vn/conda-forge/pysedpack?label=conda-forge&color=green" alt="conda-forge version"></a> <a href="https://anaconda.org/conda-forge/pysedpack"><img src="https://img.shields.io/conda/dn/conda-forge/pysedpack?label=conda%20downloads&color=green" alt="conda downloads"></a>
</p>

# pySedPack

**pySedPack** (`import pysedpack`) is a Rust-based Python package for simulating granular sediment deposition and compaction. It uses the Discrete Element Method (DEM) to settle grains in 2D or 3D, optionally with fluid drag or a flowing current, and then compacts the packing with a platen up to about 50 MPa. From the packing it cuts virtual blue-epoxy thin sections and estimates porosity, Intergranular Volume (IGV) and permeability. A local browser app runs the whole workflow, and a compiled Rust core does the heavy computation.

## Installation

Requires Python 3.10 or newer (tested up to 3.14), on Windows, macOS (Intel and Apple Silicon) and Linux (x86_64 and aarch64).

From [PyPI](https://pypi.org/project/pysedpack/):

```bash
pip install pysedpack
```

From this repo:

```bash
git clone https://github.com/GeoLarryLai/pySedPack.git
cd pySedPack
pip install .
```

Installing from the repo builds the Rust core and needs a Rust toolchain.

Optional add-ons, each installed on its own line:

```bash
pip install matplotlib       # 2D plots, compaction curves, virtual thin sections
pip install pyvista          # interactive 3D visualization
pip install porespy openpnm  # pore-network permeability (Python 3.11 or newer)
```

## Key Features

- **2D and 3D settling.** Grains fall and pack under gravity. Initial packings can be compared with the Random Close Packing (RCP) limit [16].
- **One-way fluid coupling.** The fluid acts on the grains, but the grains do not act back on the fluid. Single-grain drag follows the Ferguson–Church settling-velocity equation [7], and hindered settling follows the Di Felice voidage function [8].
- **Grain shapes.** Non-spherical grains can be built as Multi-Sphere Clumps (MSC). Angular grains can be convex polyhedra with rounded edges, whose contacts are solved with the Gilbert–Johnson–Keerthi (GJK) algorithm [17] and the Expanding Polytope Algorithm (EPA) [18].
- **Ductile grains.** Bonded-particle clusters [6] represent grains that bend or deform, such as mica and soft lithic fragments [12].
- **Contact mechanics.** Normal and tangential contacts use Hertz [1] and Mindlin [2] theory in the DEM framework of Cundall and Strack [3]. Elastic-plastic and adhesive contacts follow Thornton and Ning [5], and fluid–particle coupling follows Tsuji et al. [4].
- **Mechanical compaction to about 50 MPa.** Vertical or oblique platens load the packing. Compaction curves can be compared with IGV curves for rigid-grain sandstones [10]. Fabric statistics follow Christoffersen et al. [9].
- **Virtual thin sections and permeability.** Virtual blue-epoxy thin sections show the packing with the pore space in blue. The packing is voxelized, and permeability is estimated with the Kozeny–Carman [13], Berg [14] and Rumpf–Gupte [15] relations; texture effects on porosity and permeability are discussed in [11]. Optional Pore Network Modeling (PNM) is available through PoreSpy and OpenPNM.
- **Graphics Processing Unit (GPU) acceleration** through `wgpu`, with a deterministic Central Processing Unit (CPU) fallback when no suitable GPU is found.
- **Files.** A whole simulation is saved as one `.sedpack` project file (parameters and results). Packings can also be exported as `.vtp` (Visualization Toolkit PolyData) for 3D viewers.

## The app

```bash
pysedpack-app
```

This opens the app in your web browser (stop it with **Quit**, or Ctrl+C in the terminal). It runs locally, and your files stay on this computer. The left rail shows five steps:

1. **Setup** — start a new simulation, or open a saved `.sedpack` project or `.json` parameter file.
2. **Grains & Fluid** — choose a preset (Mature Quartz, Mica Still, Mica Flowing), then edit the grain populations, grading and fluid flow.
3. **Simulate** — arrange Settling, Fluid Flow, Vibration and Compaction on a multi-track timeline and run, with live progress and Cancel.
4. **Thin Section & Poro-Perm** — inspect virtual blue-epoxy thin sections, compaction curves and permeability estimates, and export PNG, CSV, `.vtp` or `.sedpack`.
5. **Visual** — play or rewind the simulation in 3D, orbit the view, move a slice plane with its synced 2D preview, and export an MP4.

[![Demo: the pySedPack app from setup to 3D playback and export](image/videos/pySedPack_app_demo.webp)](image/videos/pySedPack_app_demo.mp4)

*Click it to [watch the 1080p video](image/videos/pySedPack_app_demo.mp4) (about 51 seconds): setup and presets, grains and fluid, the simulation timeline, thin section and poro-perm, then 3D playback with rewind, orbit, a live slice plane and export.*

## Examples

Each example settles grains, lets them deposit, vibrates the packing and compacts it to 60 MPa. The 3D view, two virtual blue-epoxy slices and the monitoring curves (porosity, permeability, coordination number, stress and strain) are shown together.

**Case 1 · Mature Quartz.** Rigid subrounded quartz grains settling in still water, vibrating, and compacting to 60 MPa (high preserved porosity and permeability).

[![Case 1 · Mature Quartz](image/videos/pySedPack_case1_mature_quartz.webp)](image/videos/pySedPack_case1_mature_quartz.mp4)

*Click it to [watch the 1080p video](image/videos/pySedPack_case1_mature_quartz.mp4) (12 seconds).*

**Case 2 · Mica Still.** 40% subangular quartz and 60% platy mica settling in still water, vibrating, and compacting to 60 MPa (ductile mica bending and flattening sharply reduce porosity and permeability).

[![Case 2 · Mica Still](image/videos/pySedPack_case2_mica_still.webp)](image/videos/pySedPack_case2_mica_still.mp4)

*Click it to [watch the 1080p video](image/videos/pySedPack_case2_mica_still.mp4) (12 seconds).*

**Case 3 · Mica Flowing.** The same 40% quartz + 60% mica mixture settling in a flowing current with periodic horizontal boundaries before vibration and 60 MPa compaction (flow-induced sorting and imbrication/fabric alignment).

[![Case 3 · Mica Flowing](image/videos/pySedPack_case3_mica_flowing.webp)](image/videos/pySedPack_case3_mica_flowing.mp4)

*Click it to [watch the 1080p video](image/videos/pySedPack_case3_mica_flowing.mp4) (12 seconds).*

## Command line

```bash
pysedpack info                                                  # version, GPU/CPU backend, platform
pysedpack run --n-grains 500 --output-snapshot run.sedpack       # settle (and optionally compact) a pack
pysedpack run --n-grains 500 --stress-mpa 50 --ductile-fraction 0.2 --ductile-mode bonded
pysedpack benchmark                                             # run the physics verification suite
pysedpack thin-section --input run.sedpack --output thin.png     # virtual blue-epoxy thin section
pysedpack export-vtp --input run.sedpack --output run.vtp        # export for 3D viewers
```

## Example notebooks

| Notebook | What it shows |
|---|---|
| [`01_settling_and_packing.ipynb`](notebooks/01_settling_and_packing.ipynb) | 2D sandbox deposition and 3D settling through water; bed porosity and coordination number. |
| [`02_compaction_and_ductile_deformation.ipynb`](notebooks/02_compaction_and_ductile_deformation.ipynb) | Compaction to 50 MPa; rigid quartz compared with ductile lithic grains. |
| [`03_thin_section_and_poroperm.ipynb`](notebooks/03_thin_section_and_poroperm.ipynb) | Virtual blue-epoxy thin sections, voxelized pore space, and permeability estimates. |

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

Code: **AGPL-3.0-or-later**. You are free to use, modify, and share it; anyone distributing modified code or running a modified version as a network service must share its source under the same license.
