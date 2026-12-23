# pySedPack

**pySedPack** is a Rust-based Python package for simulating granular sediment deposition and compaction. It uses the Discrete Element Method (DEM) to settle grains in 2D or 3D, optionally with fluid drag or a flowing current, and then compacts the packing with a platen up to about 50 MPa. From the packing it cuts virtual blue-epoxy thin sections and estimates porosity, Intergranular Volume (IGV) and permeability. A local browser app runs the whole workflow, and a compiled Rust core does the heavy computation.

- Grains settle and pack under gravity in 2D or 3D, with optional one-way fluid coupling (drag or a flowing current).
- Grain shapes include spheres, multi-sphere clumps, and angular polyhedra with rounded edges. Ductile grains, such as mica, can bend and deform.
- Mechanical compaction to about 50 MPa, with vertical or oblique platens and compaction curves.
- Virtual blue-epoxy thin sections, plus porosity, IGV and permeability estimates.
- Graphics card acceleration where available, with a repeatable processor fallback when no suitable graphics card is found.
- A local browser app for setup, simulation, thin sections and 3D playback. A whole simulation is saved as one project file.

```bash
pip install pysedpack
```

Requires Python 3.10 or newer (tested up to 3.14), on Windows, macOS (Intel and Apple Silicon) and Linux (x86_64 and aarch64).

Early-stage research software: many parts are experimental and not fully validated. Please use with caution.

Source, examples and documentation: https://github.com/GeoLarryLai/pySedPack

License: AGPL-3.0-or-later.
