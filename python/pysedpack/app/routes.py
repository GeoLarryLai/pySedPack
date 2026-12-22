# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""FastAPI routes for the pySedPack local browser app."""

from __future__ import annotations

import copy
import csv
import shutil
import io
import json
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..snapshot import SedpackReader, embed_app_config
from ..timeline import run_timeline
from .jobs import Job, JobRunner
from .state import AppState, _clean_float
from .video_export import VideoExportOptions, render_figure_frame, render_video_export

STATIC_DIR = Path(__file__).parent / "static"


def _compute_poroperm_dict(state: AppState, *, use_pnm: bool = False) -> dict[str, Any]:
    run = state.run
    if run is None:
        raise ValueError("Run a simulation first")
    if run.container.mode == "2d":
        areal = _clean_float(run.areal_void_fraction_2d())
        return {
            "mode": "2d",
            "porosity": areal,
            "specific_surface_m_inv": None,
            "k_kozeny_carman_md": None,
            "k_berg_md": None,
            "k_rumpf_gupte_md": None,
            "k_pnm_md": None,
            "note": "2D mode reports areal void fraction (permeability requires 3D).",
        }
    g0 = state.config["grains"][0] if state.config.get("grains") else {"d50_um": 250.0, "sorting_phi": 0.0}
    d50_m = float(g0.get("d50_um", 250.0)) * 1e-6
    sorting_phi = float(g0.get("sorting_phi", 0.0))
    pp = run.poroperm(d50_m=d50_m, sorting_phi=sorting_phi, use_pnm=use_pnm)
    pnm_md = None
    if pp.k_pnm_xyz_md is not None:
        pnm_md = [round(_clean_float(v), 3) for v in pp.k_pnm_xyz_md]
    return {
        "mode": "3d",
        "porosity": round(_clean_float(pp.porosity), 4),
        "igv": round(_clean_float(pp.igv), 4),
        "specific_surface_m_inv": round(_clean_float(pp.specific_surface_area_inv_m), 1),
        "k_kozeny_carman_md": round(_clean_float(pp.k_kozeny_carman_md), 3),
        "k_berg_md": round(_clean_float(pp.k_berg_md), 3) if pp.k_berg_md is not None else None,
        "k_rumpf_gupte_md": round(_clean_float(pp.k_rumpf_gupte_md), 3) if pp.k_rumpf_gupte_md is not None else None,
        "k_pnm_md": pnm_md,
    }


def register_routes(app: FastAPI, state: AppState, runner: JobRunner) -> None:
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/logo.png")
    def logo():
        return FileResponse(STATIC_DIR / "logo.png")

    @app.get("/api/state")
    def get_state():
        return state.public_state()

    @app.post("/api/preset/{name}")
    def load_preset(name: str):
        try:
            state.load_preset(name)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return state.public_state()

    @app.post("/api/config")
    def update_config(body: dict[str, Any] = Body(...)):
        label = str(body.pop("_undo_label", "Edit settings"))
        state.apply_config(body, label=label)
        return state.public_state()

    @app.post("/api/undo")
    def undo():
        lbl = state.do_undo()
        if lbl is None:
            raise HTTPException(400, "Nothing to undo")
        return {"undone": lbl, "state": state.public_state()}

    @app.post("/api/redo")
    def redo():
        lbl = state.do_redo()
        if lbl is None:
            raise HTTPException(400, "Nothing to redo")
        return {"redone": lbl, "state": state.public_state()}

    @app.post("/api/reset")
    def reset():
        state.reset_to_preset()
        return state.public_state()

    @app.post("/api/import")
    async def import_file(file: UploadFile = File(...)):
        raw = await file.read()
        fname = (file.filename or "upload").lower()
        if fname.endswith(".json"):
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                raise HTTPException(400, f"Invalid JSON: {exc}") from exc
            state.apply_config(data, label=f"Import {file.filename}")
            if isinstance(data, dict) and isinstance(data.get("preset_id"), str):
                state.preset_id = data["preset_id"]
            state.clear_results()
            state.doc_label = f"Setup: {file.filename}"
            out = state.public_state()
            out["imported"] = {"kind": "json", "name": file.filename}
            return out
        if fname.endswith(".sedpack"):
            dst = state.workdir / Path(file.filename or "upload.sedpack").name
            dst.write_bytes(raw)
            try:
                state.load_sedpack_file(dst)
                state.poroperm_result = _compute_poroperm_dict(state, use_pnm=False)
            except Exception as exc:
                raise HTTPException(400, f"Could not load .sedpack: {exc}") from exc
            out = state.public_state()
            out["imported"] = {
                "kind": "sedpack",
                "name": file.filename,
                "n_frames": int(state.run.frames and len(state.run.frames) or 0) if state.run else 0,
                "has_app_config": bool(state.loaded_app_config),
            }
            return out
        raise HTTPException(400, "Upload a .json setup file or a .sedpack snapshot")

    @app.get("/api/export/config")
    def export_config():
        payload = json.dumps(state.config, indent=2).encode("utf-8")
        return Response(
            content=payload,
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="pysedpack_setup.json"'},
        )

    @app.post("/api/run")
    def start_run(body: dict[str, Any] = Body(default={})):
        sync = bool(body.get("sync", False))

        def _work(job: Job) -> dict[str, Any]:
            sim, tl = state.build_simulation()
            snap_out = state.workdir / "latest_run.sedpack"

            def _cb(sk: int, sK: int, n: int, N: int, msg: str) -> None:
                job.update(sk, sK, n, N, msg)

            run = run_timeline(
                sim,
                tl,
                snapshot_path=snap_out,
                progress_cb=_cb,
                cancel_check=job.is_cancelled,
                app_config=copy.deepcopy(state.config),
            )
            state.store_run(run)
            try:
                state.poroperm_result = _compute_poroperm_dict(state, use_pnm=False)
            except Exception:
                state.poroperm_result = None
            return state.public_state()

        job = runner.start("Simulate", _work, sync=sync)
        return {"job": job.as_dict()}

    @app.get("/api/jobs/{jid}")
    def get_job(jid: str):
        job = runner.get(jid)
        if job is None:
            raise HTTPException(404, f"Unknown job {jid}")
        return job.as_dict()

    @app.post("/api/jobs/{jid}/cancel")
    def cancel_job(jid: str):
        job = runner.cancel(jid)
        if job is None:
            raise HTTPException(404, f"Unknown job {jid}")
        return job.as_dict()

    @app.get("/api/frames/meta")
    def frames_meta():
        if state.frames_meta is None:
            raise HTTPException(404, "No recorded frames yet")
        return state.frames_meta

    @app.get("/api/frames.bin")
    def frames_bin():
        if state.frames_bin is None:
            raise HTTPException(404, "No recorded frames yet")
        return Response(
            content=state.frames_bin,
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/deform.bin")
    def deform_bin():
        if state.deform_bin is None:
            raise HTTPException(404, "No deformation mesh data")
        return Response(
            content=state.deform_bin,
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/poroperm")
    def compute_poroperm(body: dict[str, Any] = Body(default={})):
        use_pnm = bool(body.get("use_pnm", False))
        try:
            res = _compute_poroperm_dict(state, use_pnm=use_pnm)
        except Exception as exc:
            raise HTTPException(400, str(exc)) from exc
        state.poroperm_result = res
        return res

    @app.get("/api/thin-section.png")
    def thin_section_png(
        axis: str = Query("y"),
        pos_frac: float = Query(0.5, ge=0.05, le=0.95),
        thickness_mm: float = Query(0.03, ge=0.0, le=1.0),
    ):
        if state.run is None:
            raise HTTPException(404, "Run a simulation first")
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from ..viz import plot_virtual_thin_section
        except ImportError as exc:
            raise HTTPException(501, "Needs: pip install matplotlib") from exc

        run = state.run
        c = run.container
        extent_mm = {"x": c.width_mm, "y": c.depth_mm, "z": c.height_mm}.get(axis, c.depth_mm)
        pos_m = float(pos_frac) * extent_mm * 1e-3
        fig, _ax, _phi = plot_virtual_thin_section(
            run.positions_m,
            run.radii_m,
            run.mat_ids,
            polyhedra=run.polyhedra,
            bent_plates=run.bent_plates,
            container_mm=(c.width_mm, c.depth_mm, c.height_mm),
            slice_axis=axis,
            slice_pos_m=pos_m,
            grain_names=run.grain_names,
            slice_thickness_m=float(thickness_mm) * 1e-3,
        )
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
        plt.close(fig)
        return Response(content=buf.getvalue(), media_type="image/png")

    @app.get("/api/compaction-curve.png")
    def compaction_curve_png():
        if state.run is None or not state.run.compaction_history:
            raise HTTPException(404, "No compaction history available")
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from ..viz import plot_compaction_curve
        except ImportError as exc:
            raise HTTPException(501, "Needs: pip install matplotlib") from exc

        hist = state.run.compaction_history
        stress = [h["stress_mpa"] for h in hist]
        poro = [h["porosity"] for h in hist]
        fig, _ax = plot_compaction_curve(stress, poro, reference="paxton2002")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
        plt.close(fig)
        return Response(content=buf.getvalue(), media_type="image/png")

    @app.post("/api/export/vtp")
    def export_vtp_route():
        if state.run is None:
            raise HTTPException(404, "Run a simulation first")
        out = state.exports_dir / "pysedpack_pack.vtp"
        state.run.export_vtp(out)
        return FileResponse(out, filename=out.name, media_type="application/xml")

    @app.post("/api/export/sedpack")
    def export_sedpack_route():
        if state.run is None or state.run.snapshot_path is None or not Path(state.run.snapshot_path).is_file():
            raise HTTPException(404, "No .sedpack snapshot available")
        p = Path(state.run.snapshot_path)
        # Guarantee one self-contained project file (parameters + frames), even for older snapshots.
        try:
            with SedpackReader(p) as reader:
                has_cfg = reader.header.app_config is not None
        except Exception:
            has_cfg = True
        if not has_cfg:
            p = state.exports_dir / "pysedpack_run.sedpack"
            shutil.copyfile(Path(state.run.snapshot_path), p)
            embed_app_config(p, copy.deepcopy(state.config))
        return FileResponse(p, filename="pysedpack_run.sedpack", media_type="application/octet-stream")

    @app.post("/api/export/csv")
    def export_csv_route():
        if state.frames_meta is None:
            raise HTTPException(404, "No recorded frames yet")
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow([
            "frame", "step", "timeline_t_s", "time_s", "stage",
            "porosity", "permeability_md", "bed_height_mm",
            "accel_x_g", "accel_z_g",
            "stress_mpa", "stress_x_mpa", "stress_y_mpa", "stress_z_mpa",
            "platen_z_mm",
        ])
        for i, f in enumerate(state.frames_meta["frames"]):
            w.writerow([
                i, f["step"], f["timeline_t_s"], f["time_s"], f["stage"],
                f.get("porosity"), f.get("permeability_md"), f.get("bed_height_mm"),
                f.get("accel_x_g", 0.0), f.get("accel_z_g", 0.0),
                f.get("stress_mpa", 0.0), f.get("stress_x_mpa", 0.0), f.get("stress_y_mpa", 0.0), f.get("stress_z_mpa", f.get("stress_mpa", 0.0)),
                f.get("platen_z_mm"),
            ])
        return Response(
            content=buf.getvalue().encode("utf-8"),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="pysedpack_timeseries.csv"'},
        )

    def _figure_response(
        frame_idx: int,
        fmt: str,
        dpi: int,
        show_2d: bool,
        show_plots: bool,
        elev: float | None,
        azim: float | None,
        figure_title: str | None,
        slice_axis: str,
        slice_frac: float,
        slice_thickness_mm: float,
        theme: str,
    ) -> Response:
        if state.run is None or not getattr(state.run, "frames", None):
            raise HTTPException(404, "Run a simulation first")
        fmt = str(fmt or "png").lower()
        if fmt not in ("png", "svg"):
            raise HTTPException(400, "format must be 'png' or 'svg'")
        dpi = int(max(50, min(600, int(dpi))))
        try:
            data = render_figure_frame(
                state.run,
                frame_idx,
                fmt=fmt,
                dpi=dpi,
                show_2d=bool(show_2d),
                show_plots=bool(show_plots),
                elev=elev,
                azim=azim,
                figure_title=figure_title,
                timeline_cfg=state.config.get("timeline"),
                theme=theme,
                slice_axis=slice_axis,
                slice_frac=slice_frac,
                slice_thickness_mm=slice_thickness_mm,
            )
        except ImportError as exc:
            raise HTTPException(501, "Needs: pip install matplotlib") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        n_frames = len(state.run.frames)
        fi = max(0, min(n_frames - 1, int(frame_idx)))
        media = "image/png" if fmt == "png" else "image/svg+xml"
        return Response(
            content=data,
            media_type=media,
            headers={
                "Content-Disposition": f'attachment; filename="pysedpack_frame_{fi + 1:04d}.{fmt}"',
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/export/figure")
    def export_figure_get(
        frame_idx: int = Query(0, ge=0),
        format: str = Query("png"),
        dpi: int = Query(300),
        show_2d: bool = Query(True),
        show_plots: bool = Query(True),
        elev: float | None = Query(None),
        azim: float | None = Query(None),
        figure_title: str | None = Query(None),
        slice_axis: str = Query("y"),
        slice_frac: float = Query(0.5),
        slice_thickness_mm: float = Query(0.03),
        theme: str = Query("light"),
    ):
        """Current-frame publication figure (Concept B renderer) as PNG (default 300 DPI) or SVG."""
        return _figure_response(
            frame_idx, format, dpi, show_2d, show_plots, elev, azim, figure_title,
            slice_axis, slice_frac, slice_thickness_mm, theme,
        )

    @app.post("/api/export/figure")
    def export_figure_post(
        frame_idx: int = Query(0, ge=0),
        format: str = Query("png"),
        dpi: int = Query(300),
        show_2d: bool = Query(True),
        show_plots: bool = Query(True),
        elev: float | None = Query(None),
        azim: float | None = Query(None),
        figure_title: str | None = Query(None),
        slice_axis: str = Query("y"),
        slice_frac: float = Query(0.5),
        slice_thickness_mm: float = Query(0.03),
        theme: str = Query("light"),
    ):
        """POST alias (the app download helper posts) with the same query parameters."""
        return _figure_response(
            frame_idx, format, dpi, show_2d, show_plots, elev, azim, figure_title,
            slice_axis, slice_frac, slice_thickness_mm, theme,
        )

    def _start_video_export_job(body: dict[str, Any]) -> dict[str, Any]:
        if state.run is None or not state.run.frames:
            raise HTTPException(404, "Run a simulation first")
        sync = bool(body.get("sync", False))
        try:
            opts = VideoExportOptions.from_dict(body)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

        def _work(job: Job) -> dict[str, Any]:
            def _cb(sk: int, sK: int, n: int, N: int, msg: str) -> None:
                job.update(sk, sK, n, N, msg)

            return render_video_export(
                state.run,
                opts,
                state.exports_dir,
                job_id=job.id,
                timeline_cfg=state.config.get("timeline"),
                progress_cb=_cb,
                cancel_check=job.is_cancelled,
            )

        job = runner.start("Export Video", _work, sync=sync)
        return {"job": job.as_dict()}

    @app.post("/api/export-video")
    def export_video_route(body: dict[str, Any] = Body(default={})):
        return _start_video_export_job(body)

    @app.post("/api/export/mp4")
    def export_mp4_route(body: dict[str, Any] = Body(default={})):
        return _start_video_export_job(body)

    @app.post("/api/export-mp4")
    def export_mp4_alias(body: dict[str, Any] = Body(default={})):
        return _start_video_export_job(body)

    @app.get("/api/export-video/{job_id}/download")
    def download_export_video(job_id: str):
        job = runner.get(job_id)
        if job is None:
            raise HTTPException(404, f"Unknown export job {job_id}")
        if job.state != "done" or not isinstance(job.result, dict):
            raise HTTPException(409, f"Export job {job_id} is not ready (state={job.state})")
        out = Path(str(job.result.get("path", "")))
        if not out.is_file():
            raise HTTPException(404, "Exported file not found")
        fname = str(job.result.get("filename", out.name))
        mtype = str(job.result.get("media_type", "application/octet-stream"))
        return FileResponse(out, filename=fname, media_type=mtype)

    @app.post("/api/quit")
    def quit_app():
        srv = getattr(app.state, "server", None)
        if srv is not None:
            srv.should_exit = True
        return JSONResponse({"quitting": True})
