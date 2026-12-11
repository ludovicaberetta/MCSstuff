"""JobLib: helpers for running the analyses from the command line (job_*.py) and saving every result.

The Streamlit interface shows the results on screen; here the same results are written to disk:
  * figures as .png with descriptive names (e.g. vacuum_histograms_surface_-96cm.png);
  * 3D plots as .png (needs the `kaleido` package) and always as interactive .html;
  * tables as .csv, logs as .txt, the parameters actually used as .json;
  * an index `saved_files.csv` of everything that was written.

Used by job_parallel.py, job_simulations.py and job_CT.py. It does not import Streamlit.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import pandas as pd


# ======================================================================================
# Configuration and execution
# ======================================================================================

def slug(text: Any) -> str:
    """Turn any text into a safe file-name fragment (letters, digits, '.', '+', '-', '_').

    Args:
        text: Text to convert, e.g. a surface label such as '-96.0 cm'.

    Returns:
        String such as '-96.0cm' (spaces removed), or 'unnamed' if nothing is left.
    """
    cleaned = re.sub(r"\s+", "", str(text).strip())
    cleaned = re.sub(r"[^\w.+-]+", "_", cleaned).strip("_")
    return cleaned or "unnamed"


def as_path(value: Any) -> Path:
    """Path with '~' expanded (relative paths are relative to the folder where the job is launched).

    Args:
        value: String or Path.

    Returns:
        Path object.
    """
    return Path(str(value)).expanduser()


def load_config(path: Any) -> Dict[str, Any]:
    """Read a JSON input file. Top-level keys starting with '_' (help texts) are ignored.

    Args:
        path: Path of the .json file.

    Returns:
        Dict with the configuration. Exits with a clear message if the file is missing or invalid.
    """
    config_path = as_path(path)
    if not config_path.is_file():
        raise SystemExit(f"Input file not found: {config_path}")
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in {config_path}: {exc}")
    if not isinstance(data, dict):
        raise SystemExit(f"{config_path}: the top level must be a JSON object.")
    return {key: value for key, value in data.items() if not str(key).startswith("_")}


def require_keys(config: Dict[str, Any], keys: Iterable[str]) -> None:
    """Stop with a clear message if some mandatory keys are missing or empty.

    Args:
        config: Configuration dict from `load_config`.
        keys: Names of the mandatory keys.

    Returns:
        None. Exits the program if a key is missing.
    """
    missing = [key for key in keys if config.get(key) in (None, "", [])]
    if missing:
        raise SystemExit("Missing required keys in the input file: " + ", ".join(missing))


def check_files(**files: Any) -> List[str]:
    """Error messages for input files or folders that do not exist.

    Args:
        **files: Name -> path. A name equal to 'folder' or ending in '_folder' is checked as a directory.

    Returns:
        List of error messages (empty if everything exists).
    """
    errors = []
    for name, value in files.items():
        path = as_path(value)
        is_folder = name == "folder" or name.endswith("_folder")
        if (is_folder and not path.is_dir()) or (not is_folder and not path.is_file()):
            errors.append(f"{name}: {'folder' if is_folder else 'file'} not found: {path}")
    return errors


def apply_cut_defaults(params: Dict[str, Any]) -> Dict[str, Any]:
    """Fill the cleaning-cut parameters with the defaults the Streamlit pages use when a value is not given.

    Args:
        params: Parameter dict (modified in place).

    Returns:
        The same dict. `cleaning_cut_mode` defaults to 'ellipse'; ellipse: `ellipse_peak_fraction` = 0.001;
        theta and angle_percentile: percentiles 0 and 99.
    """
    mode = params.setdefault("cleaning_cut_mode", "ellipse")
    if mode == "ellipse":
        params.setdefault("ellipse_peak_fraction", 0.001)
    elif mode == "theta":
        params.setdefault("theta_percentile_min", 0.0)
        params.setdefault("theta_percentile_max", 99.0)
    elif mode == "angle_percentile":
        params.setdefault("angle_percentile_min", 0.0)
        params.setdefault("angle_percentile_max", 99.0)
    return params


def apply_surface_defaults(params: Dict[str, Any], library_module: Any) -> Dict[str, Any]:
    """Check the scoring-surface settings and write the complete values in `params`.

    The number of scoring surfaces is the length of `positions_scoring` (at least 1). There is one contribution per
    surface: the material before surface 1 and the material between consecutive surfaces. After this call
    `contribution_names`, `contribution_sources`, `air_lengths_mm`, `contribution_kinds`, `contribution_centers_cm` and `contribution_lengths_mm` of `params` have one entry per contribution
    (default names 'Material before surface 1', 'Material between surface 1 and 2', ...; default source 'vacuum'), so
    that `parameters_used.json` shows exactly what was used.

    Args:
        params: Parameter dict (modified in place).
        library_module: Module that provides `normalize_surface_setup` (MyLib).

    Returns:
        The setup dict returned by `normalize_surface_setup`. Raises KeyError or ValueError if the settings are invalid.
    """
    setup = library_module.normalize_surface_setup(params)
    params["contribution_names"] = list(setup["names"])
    params["contribution_sources"] = list(setup["sources"])
    params["air_lengths_mm"] = list(setup["air_lengths_mm"])
    params["contribution_kinds"] = list(setup["kinds"])
    params["contribution_centers_cm"] = list(setup["centers_cm"])
    params["contribution_lengths_mm"] = list(setup["lengths_mm"])
    return setup


def check_surface_settings(params: Dict[str, Any], library_module: Any,
                           supported_surfaces: Optional[Iterable[int]] = None) -> List[str]:
    """Check the scoring-surface settings and complete them with the defaults.

    Args:
        params: Parameter dict (completed in place with names, sources and air lengths).
        library_module: Module that provides `normalize_surface_setup` (MyLib).
        supported_surfaces: Optional collection of the numbers of surfaces the analysis can handle (None = any).

    Returns:
        List of error messages (empty if everything is valid).
    """
    try:
        setup = apply_surface_defaults(params, library_module)
    except (KeyError, ValueError) as exc:
        return [f"Scoring surfaces: {exc}"]
    if supported_surfaces is not None and setup["n_surfaces"] not in set(supported_surfaces):
        allowed = ", ".join(str(n) for n in sorted(set(supported_surfaces)))
        return [f"This analysis supports {allowed} scoring surfaces for now, but {setup['n_surfaces']} were given "
                f"in positions_scoring."]
    return []


def surface_setup_table(params: Dict[str, Any], library_module: Any) -> pd.DataFrame:
    """Table of the scoring surfaces and of the contributions between them (what the analysis uses).

    Args:
        params: Parameter dict with `positions_scoring` and the optional contribution settings.
        library_module: Module that provides `normalize_surface_setup` (MyLib).

    Returns:
        DataFrame with one row per contribution: number, name, source run, the surfaces that bound it (position in
        cm; empty for the beam start) and the air length in mm (empty if not given).
    """
    setup = library_module.normalize_surface_setup(params)
    positions = setup["positions_cm"]
    rows = []
    for k in range(setup["n_surfaces"]):
        rows.append({
            "contribution": k + 1,
            "name": setup["names"][k],
            "source_run": setup["sources"][k],
            "from_surface": k if k >= 1 else None,
            "from_position_cm": positions[k - 1] if k >= 1 else None,
            "to_surface": k + 1,
            "to_position_cm": positions[k],
            "air_length_mm": setup["air_lengths_mm"][k],
            "kind": setup["kinds"][k],
            "center_cm": setup["centers_cm"][k],
            "length_mm": setup["lengths_mm"][k],
        })
    return pd.DataFrame(rows)


def save_surface_setup(saver: "ResultSaver", params: Dict[str, Any], library_module: Any) -> None:
    """Save the table of the scoring surfaces and contributions as `scoring_surfaces_and_contributions.csv`.

    Args:
        saver: ResultSaver of the job.
        params: Parameter dict.
        library_module: Module that provides `normalize_surface_setup` (MyLib).

    Returns:
        None.
    """
    saver.table(surface_setup_table(params, library_module), "scoring_surfaces_and_contributions",
                description="Scoring surfaces, contributions between them, their names and source runs")


def table_from_config(value: Any, columns: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Read a table given in the JSON file either as a list of rows or as the path of a .csv file.

    Args:
        value: List of dicts, or path of a .csv file.
        columns: Optional columns to keep, in this order.

    Returns:
        List of records (dicts); missing values become None.
    """
    frame = pd.read_csv(as_path(value)) if isinstance(value, (str, Path)) else pd.DataFrame(value)
    if columns is not None:
        frame = frame.loc[:, [name for name in columns if name in frame.columns]]
    return frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")


class _Tee(io.TextIOBase):
    """Text stream that writes to the terminal and keeps a copy."""

    def __init__(self, original, buffer):
        self._original = original
        self._buffer = buffer

    def write(self, text):
        self._original.write(text)
        self._buffer.write(text)
        return len(text)

    def flush(self):
        self._original.flush()


def run_logged(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """Run a function showing its output on the terminal and keeping a copy for the log files. It never raises.

    Args:
        function: Function to run.
        *args: Positional arguments of the function.
        **kwargs: Keyword arguments of the function.

    Returns:
        Dict with `success`, `result`, `stdout`, `stderr`, `elapsed_seconds` (and `traceback` on failure).
    """
    out_buffer, err_buffer = io.StringIO(), io.StringIO()
    started = time.time()
    try:
        with contextlib.redirect_stdout(_Tee(sys.stdout, out_buffer)), contextlib.redirect_stderr(_Tee(sys.stderr, err_buffer)):
            result = function(*args, **kwargs)
        return {"success": True, "result": result, "stdout": out_buffer.getvalue(),
                "stderr": err_buffer.getvalue(), "elapsed_seconds": time.time() - started}
    except Exception:
        return {"success": False, "result": None, "stdout": out_buffer.getvalue(),
                "stderr": err_buffer.getvalue(), "elapsed_seconds": time.time() - started,
                "traceback": traceback.format_exc()}


# ======================================================================================
# Saving
# ======================================================================================

class ResultSaver:
    """Writes figures, tables, texts and files in one output folder and keeps an index of them."""

    def __init__(self, output_dir: Any):
        """Create the output folder.

        Args:
            output_dir: Folder chosen by the user (created if missing).
        """
        self.root = as_path(output_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.records: List[Dict[str, str]] = []
        self.errors: List[str] = []
        self._written: set = set()

    def _target(self, name: str, extension: str, subdir: Optional[str]) -> Path:
        folder = self.root / subdir if subdir else self.root
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (slug(name) + extension)
        counter = 2
        while path in self._written:
            path = folder / f"{slug(name)}_{counter}{extension}"
            counter += 1
        self._written.add(path)
        return path

    def _record(self, path: Path, kind: str, description: str) -> Path:
        self.records.append({"file": str(path.relative_to(self.root)), "kind": kind, "description": description})
        return path

    def _fail(self, name: str, exc: BaseException) -> None:
        message = f"{name}: {type(exc).__name__}: {exc}"
        self.errors.append(message)
        print("[SAVE WARNING] " + message, file=sys.stderr)

    def figure(self, figure: Any, name: str, subdir: Optional[str] = None, description: str = "") -> Optional[Path]:
        """Save a figure as .png: Matplotlib figure, Plotly figure (png needs kaleido; .html is always saved) or PNG bytes.

        Args:
            figure: Matplotlib Figure, Plotly Figure, or bytes of a PNG image.
            name: Descriptive file name without extension.
            subdir: Optional sub-folder of the output folder.
            description: Text stored in the index.

        Returns:
            Path of the saved file, or None if saving failed (the error is reported, the job goes on).
        """
        try:
            if isinstance(figure, (bytes, bytearray)):
                path = self._target(name, ".png", subdir)
                path.write_bytes(bytes(figure))
                return self._record(path, "png", description or name)
            if hasattr(figure, "savefig"):
                path = self._target(name, ".png", subdir)
                figure.savefig(path, dpi=150, bbox_inches="tight")
                try:
                    import matplotlib.pyplot as plt
                    plt.close(figure)
                except Exception:
                    pass
                return self._record(path, "png", description or name)
            if hasattr(figure, "write_image") and hasattr(figure, "to_html"):
                html_path = self._target(name, ".html", subdir)
                html_path.write_text(figure.to_html(include_plotlyjs=True, full_html=True), encoding="utf-8")
                self._record(html_path, "html", (description or name) + " (interactive)")
                try:
                    png_path = self._target(name, ".png", subdir)
                    figure.write_image(str(png_path), width=1200, height=800)
                    return self._record(png_path, "png", description or name)
                except Exception as exc:
                    self._written.discard(png_path)
                    self._fail(name + " (png of the 3D plot: install 'kaleido'; the .html was saved)", exc)
                    return html_path
            raise TypeError(f"unsupported figure type {type(figure).__name__}")
        except Exception as exc:
            self._fail(name, exc)
            return None

    def table(self, table: Any, name: str, subdir: Optional[str] = None, index: bool = False,
              description: str = "") -> Optional[Path]:
        """Save a table as .csv.

        Args:
            table: DataFrame (or anything a DataFrame can be built from).
            name: Descriptive file name without extension.
            subdir: Optional sub-folder.
            index: Whether to write the index column.
            description: Text stored in the index.

        Returns:
            Path of the saved file, or None if saving failed.
        """
        try:
            frame = table if isinstance(table, pd.DataFrame) else pd.DataFrame(table)
            path = self._target(name, ".csv", subdir)
            frame.to_csv(path, index=index)
            return self._record(path, "csv", description or name)
        except Exception as exc:
            self._fail(name, exc)
            return None

    def text(self, content: str, name: str, subdir: Optional[str] = None, extension: str = ".txt",
             description: str = "") -> Optional[Path]:
        """Save a text file.

        Args:
            content: Text to write.
            name: File name without extension.
            subdir: Optional sub-folder.
            extension: File extension including the dot.
            description: Text stored in the index.

        Returns:
            Path of the saved file, or None if saving failed.
        """
        try:
            path = self._target(name, extension, subdir)
            path.write_text(content, encoding="utf-8")
            return self._record(path, extension.lstrip("."), description or name)
        except Exception as exc:
            self._fail(name, exc)
            return None

    def json(self, data: Any, name: str, subdir: Optional[str] = None, description: str = "") -> Optional[Path]:
        """Save a JSON file (values that are not JSON types are written as text).

        Args:
            data: Object to write.
            name: File name without extension.
            subdir: Optional sub-folder.
            description: Text stored in the index.

        Returns:
            Path of the saved file, or None if saving failed.
        """
        return self.text(json.dumps(data, indent=2, default=str), name, subdir, ".json", description)

    def file(self, content: bytes, filename: str, subdir: Optional[str] = None, description: str = "") -> Optional[Path]:
        """Save raw bytes (for example a ZIP or a CSV built by the library) with the given file name.

        Args:
            content: Bytes to write.
            filename: File name including the extension.
            subdir: Optional sub-folder.
            description: Text stored in the index.

        Returns:
            Path of the saved file, or None if saving failed.
        """
        try:
            stem, dot, extension = filename.rpartition(".")
            path = self._target(stem if dot else filename, ("." + extension) if dot else "", subdir)
            path.write_bytes(content)
            return self._record(path, extension if dot else "file", description or filename)
        except Exception as exc:
            self._fail(filename, exc)
            return None

    def surfaces(self, payload: Dict[str, Any], names: Dict[str, str], subdir: Optional[str] = None) -> None:
        """Save one figure per scoring surface from a payload like the ones shown with a slider in Streamlit.

        Args:
            payload: Dict with `options` (list of (label, index)) and one list of figures/PNG bytes per field.
            names: Maps each payload field to the file-name stem, e.g. {'frames_main': 'vacuum_histograms'}.
            subdir: Optional sub-folder.

        Returns:
            None. File names are '<stem>_surface_<label>.png', e.g. 'vacuum_histograms_surface_-96.0cm.png'.
        """
        labels = [str(label) for label, _ in payload.get("options", [])]
        for field, stem in names.items():
            for index, item in enumerate(payload.get(field) or []):
                label = labels[index] if index < len(labels) else f"item{index + 1}"
                self.figure(item, f"{stem}_surface_{slug(label)}", subdir, f"{stem}, surface {label}")

    def finish(self) -> Path:
        """Write the index `saved_files.csv` (and `save_warnings.txt` if something could not be saved).

        Returns:
            Path of the index file.
        """
        index_path = self.root / "saved_files.csv"
        pd.DataFrame(self.records, columns=["file", "kind", "description"]).to_csv(index_path, index=False)
        if self.errors:
            (self.root / "save_warnings.txt").write_text("\n".join(self.errors) + "\n", encoding="utf-8")
        return index_path


def save_run_logs(saver: ResultSaver, run: Dict[str, Any], subdir: Optional[str] = None) -> None:
    """Save the printed text, the error text and the traceback (like the Streamlit 'Prints' and 'Tracebacks' tabs).

    Args:
        saver: Output saver.
        run: Dict returned by `run_logged` (or by the library `run_analysis*`).
        subdir: Optional sub-folder.

    Returns:
        None.
    """
    saver.text(run.get("stdout", "") or "", "prints_stdout", subdir, description="Text printed by the analysis")
    if run.get("stderr"):
        saver.text(run["stderr"], "standard_error", subdir, description="Standard error of the analysis")
    if run.get("traceback"):
        saver.text(run["traceback"], "traceback", subdir, description="Python traceback of the failure")


def finish_job(saver: ResultSaver, run: Dict[str, Any]) -> int:
    """Write the index of the saved files, print a short report and return the exit code of the job.

    Args:
        saver: Output saver.
        run: Dict returned by `run_logged` (`success` and `elapsed_seconds` are used).

    Returns:
        0 if the analysis succeeded, 1 otherwise.
    """
    index_path = saver.finish()
    status = "completed" if run["success"] else "FAILED (check the traceback.txt files)"
    print(f"\nAnalysis {status} in {run['elapsed_seconds']:.1f} s.")
    print(f"{len(saver.records)} files saved in {saver.root}")
    print(f"Index of the saved files: {index_path}")
    if saver.errors:
        print(f"{len(saver.errors)} items could not be saved: see save_warnings.txt")
    return 0 if run["success"] else 1


# ======================================================================================
# Parallel-beam and matched-beam analyses: what Streamlit shows in the Results tab
# ======================================================================================

SCATTERER_TABLE_KEYS = (
    "scatterers_comparison", "direct_methods_comparison", "inverse_methods_comparison",
    "direct_methods_comparison_withair", "inverse_methods_comparison_withair",
    "direct_methods_comparison_withair_total", "inverse_methods_comparison_withair_total",
)


def _save_evolution(saver: ResultSaver, value: Any, prefix: str) -> None:
    stem = f"{prefix}_" if prefix else ""
    if isinstance(value, tuple) and len(value) == 2:
        saver.figure(value[0], stem + "beam_evolution", description="Evolution of the beam along the scoring surfaces")
        saver.figure(value[1], stem + "twiss_evolution", description="Evolution of the Twiss parameters")
    elif isinstance(value, dict):
        for key, name in (("fig_beam_evolution", "beam_evolution"), ("fig_twiss_evolution", "twiss_evolution")):
            if value.get(key) is not None:
                saver.figure(value[key], stem + name, description=name)
    else:
        saver.figure(value, stem + "evolution", description="Evolution plot")


def _save_figure_or_nested(saver: ResultSaver, value: Any, name: str, nested_key: str) -> None:
    saver.figure(value.get(nested_key) if isinstance(value, dict) else value, name)


def save_results_parallel(result: Dict[str, Any], saver: ResultSaver, library_module: Any = None) -> None:
    """Save everything the parallel-beam Streamlit page shows in its Results and Export tabs.

    Args:
        result: Dict returned by `run_whole`.
        saver: Output saver.
        library_module: Library module; if it has `build_scatterers_csv_export` it is used for the scatterers table.

    Returns:
        None. Figures are .png (3D plots also .html), tables are .csv (in the `tables` sub-folder).
    """
    for label in ("vacuum", "air"):
        payload = result.get(f"surface_slider_{label}_hist")
        if payload is not None:
            saver.surfaces(payload, {"frames_main": f"{label}_histograms", "frames_var": f"{label}_histogram_variations"})
        payload = result.get(f"surface_slider_{label}_distr")
        if payload is not None:
            saver.surfaces(payload, {"frames_main": f"{label}_phase_space_distributions"})
        payload = result.get(f"phase_space_3d_{label}")
        if payload is not None:
            saver.surfaces(payload, {"figures_xxp": f"{label}_3d_phase_space_x_xprime",
                                     "figures_yyp": f"{label}_3d_phase_space_y_yprime"})
        if result.get(f"evolution_plot_{label}") is not None:
            _save_evolution(saver, result[f"evolution_plot_{label}"], label)
        payload = result.get(f"plots_evolution_twiss_fit_{label}")
        if payload is not None:
            saver.surfaces(payload, {"frames": f"{label}_twiss_evolution_fit_vs_analytical"})
        if result.get(f"plots_comparison_twiss_parameters_{label}") is not None:
            saver.figure(result[f"plots_comparison_twiss_parameters_{label}"], f"{label}_twiss_parameters_comparison")
        payload = result.get(f"ellipse_comparison_{label}")
        if payload is not None:
            saver.surfaces(payload, {"frames": f"{label}_ellipse_comparison_statistics_fit_theory"})

    comparison = result.get("plot_comparisons")
    if isinstance(comparison, tuple) and len(comparison) == 2:
        saver.figure(comparison[0], "vacuum_vs_air_comparison_statistics")
        saver.figure(comparison[1], "vacuum_vs_air_comparison_twiss")
    elif isinstance(comparison, dict):
        for key, name in (("comparison statistics", "vacuum_vs_air_comparison_statistics"),
                          ("comparison twiss", "vacuum_vs_air_comparison_twiss")):
            if comparison.get(key) is not None:
                saver.figure(comparison[key], name)
    elif comparison is not None:
        saver.figure(comparison, "vacuum_vs_air_comparison")

    for key, name in (("plot_checks_stats", "air_scattering_checks"), ("plot_comparison_percentile", "percentile_comparison"),
                      ("plot_comparisons_of_dataframes", "methods_comparison")):
        if result.get(key) is not None:
            _save_figure_or_nested(saver, result[key], name, "plot_checks" if key == "plot_checks_stats" else key)

    for key in SCATTERER_TABLE_KEYS:
        if isinstance(result.get(key), pd.DataFrame):
            saver.table(result[key], key, subdir="tables", description=f"Returned table {key}")

    for key, label in (("spatial_validation_profiles_vacuum", "vacuum"), ("spatial_validation_profiles_air", "air"),
                       ("spatial_validation_profiles_simulation", "simulation")):
        for item in result.get(key) or []:
            saver.figure(item["figure"], f"{label}_spatial_profiles_z_{item['z_cm']:g}cm",
                         description=f"Spatial profiles, {label}, z = {item['z_cm']:g} cm")
    for key, label in (("spatial_validation_vacuum", "vacuum"), ("spatial_validation_air", "air")):
        if result.get(key) is not None:
            saver.figure(result[key], f"spatial_validation_{label}")

    export_table = result.get("export_table_scatterers")
    builder = getattr(library_module, "build_scatterers_csv_export", None)
    if isinstance(export_table, pd.DataFrame):
        try:
            if builder is None:
                raise AttributeError("no csv builder")
            saver.file(builder(export_table), "export_table_scatterers.csv", description="Scatterers table")
        except Exception:
            saver.table(export_table, "export_table_scatterers", description="Scatterers table")
    elif isinstance(export_table, dict):
        for table_name, value in export_table.items():
            if isinstance(value, pd.DataFrame):
                saver.table(value, f"export_table_scatterers_{table_name}", description="Scatterers table")


def save_results_simulations(result: Dict[str, Any], saver: ResultSaver) -> None:
    """Save everything the matched-beam Streamlit page shows in its Results and Export tabs.

    Args:
        result: Dict returned by `run_whole_simulations`.
        saver: Output saver.

    Returns:
        None. Figures are .png (3D plots also .html); every DataFrame of the result is written as .csv with its
        index (in the `tables` sub-folder), like the 'Export' tab.
    """
    for key, names in (("surface_slider_hist", {"frames_main": "histograms", "frames_var": "histogram_variations"}),
                       ("surface_slider_distr", {"frames_main": "phase_space_distributions"}),
                       ("plots_evolution_twiss_fit", {"frames": "twiss_evolution_fit_vs_statistics"}),
                       ("ellipse_comparison", {"frames": "ellipse_comparison_statistics_fit_theory"}),
                       ("phase_space_3d", {"figures_xxp": "3d_phase_space_x_xprime", "figures_yyp": "3d_phase_space_y_yprime"})):
        if result.get(key) is not None:
            saver.surfaces(result[key], names)
    if result.get("evolution_plot") is not None:
        _save_evolution(saver, result["evolution_plot"], "")
    for key, name in (("plots_comparison_twiss_parameters", "twiss_parameters_comparison"),
                      ("inverse_beam_geometry_air", "inverse_reconstruction_of_beam_geometry"),
                      ("inverse_beam_geometry_air_withair", "inverse_reconstruction_of_beam_geometry_with_air")):
        if result.get(key) is not None:
            saver.figure(result[key], name)
    for key, value in result.items():
        if isinstance(value, pd.DataFrame):
            saver.table(value, key, subdir="tables", index=True, description=f"Returned table {key}")


# ======================================================================================
# CT / bar-of-charge analysis
# ======================================================================================

CT_TABLE_KEYS = ("diagnostics", "fit_diagnostics", "intrinsic_bar_diagnostics", "lambda_history", "view_diagnostics",
                 "scattering_sigma_comparison", "scattering_sigma_summary", "sigma_phase_table", "runs")
CT_SIGMA_PHASE_AXES = {"source_phase_deg": "actual_source_phase", "effective_angle_deg": "effective_projection_angle"}


def surface_folder_name(z_mm: float) -> str:
    """Folder name of one scoring surface, e.g. 'surface_z_-960mm'.

    Args:
        z_mm: Position of the surface [mm].

    Returns:
        Folder name.
    """
    return f"surface_z_{z_mm:g}mm"


def save_results_CT_surface(output: Dict[str, Any], saver: ResultSaver, subdir: Optional[str],
                            summary_table: Optional[pd.DataFrame] = None, export_zip: Optional[bytes] = None,
                            library_module: Any = None) -> None:
    """Save what the CT Streamlit page shows for one scoring surface (Results tab) and its ZIP export.

    Args:
        output: Output of one surface from `run_analysis_surfaces` (`success`, `result`, `images`, `surface_3d`, logs).
        saver: Output saver.
        subdir: Sub-folder of this surface.
        summary_table: Summary metrics table (`build_summary_metrics_CT(result)`).
        export_zip: Bytes of `build_CT_export(result)`; saved as the ZIP of the Export tab.
        library_module: Library module providing `ct_plot_sigma_vs_phase` for the extra sigma-vs-phase figures.

    Returns:
        None. The static figures keep the names of the Streamlit downloads (e.g. sinograms_before.png).
    """
    save_run_logs(saver, output, subdir)
    if not output.get("success"):
        return
    result = output["result"]
    for name, image in (output.get("images") or {}).items():
        saver.figure(image, name, subdir, f"Static CT figure {name}")
    if output.get("surface_3d") is not None:
        saver.figure(output["surface_3d"], "CT_density_four_branches", subdir, "Interactive CT: four branches")
    if summary_table is not None:
        saver.table(summary_table, "summary_metrics", subdir, description="Summary metrics per plane and branch")
    for key in CT_TABLE_KEYS:
        if isinstance(result.get(key), pd.DataFrame):
            saver.table(result[key], key, subdir, description=f"Diagnostic table {key}")
    plot_function = getattr(library_module, "ct_plot_sigma_vs_phase", None)
    if plot_function is not None:
        for column, label in CT_SIGMA_PHASE_AXES.items():
            try:
                table, figure = plot_function(result, column)
                saver.figure(figure, f"sigma_vs_phase_{label}", subdir, f"Sigma versus {label}")
                saver.table(table, f"sigma_vs_phase_{label}", subdir, description=f"Sigma versus {label}")
            except Exception as exc:
                saver._fail(f"sigma_vs_phase_{label}", exc)
    if export_zip is not None:
        saver.file(export_zip, "CT_four_branches_results.zip", subdir, "All four branches and diagnostics (ZIP)")