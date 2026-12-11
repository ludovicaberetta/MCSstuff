"""StreamlitLib: Streamlit support code for the three analysis interfaces.

It merges the former `libreriaberetta_streamlit.py`, `libreriaberetta_streamlit_simulations.py` and
`libreriaberetta_streamlit_CT.py`. Names that existed in more than one of them are distinguished by a suffix:
no suffix = parallel-beam analysis (`streamlit_main.py`), `_simulations` = matched-beam analysis
(`streamlit_main_simulations.py`), `_CT` = CT / bar-of-charge analysis (`streamlit_main_CT.py`).

Sections
  0. Scoring surfaces and contributions (shared by the interfaces)
  1. Parallel-beam analysis
  2. Matched-beam analysis (suffix `_simulations`)
  3. CT / bar-of-charge analysis (suffix `_CT`)

The scientific code is in `MyLib.py` (same folder).
"""

from __future__ import annotations

import copy
import io
import json
import math
import re
import time
import traceback
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from . import MyLib


# ================================================================================================
# 0. Scoring surfaces and contributions (shared by the interfaces)
# ================================================================================================

LEGACY_CONTRIBUTION_DEFAULTS: Dict[str, Any] = {
    "contribution_names": ["Vacuum window", "Nozzle", "60 cm of air", "100 cm of air"],
    "contribution_sources": ["vacuum", "vacuum", "air", "air"],
    "air_lengths_mm": [133, 160, 600, 1000],
    # Geometry of the original contributions for the default surfaces (-96, -60, 0, 100 cm): kind, centroid [cm]
    # and length [mm] of the distributed ones.
    "contribution_kinds": ["point", "distributed", "distributed", "distributed"],
    "contribution_centers_cm": [-109.3, -81.55, -30.0, 50.0],
    "contribution_lengths_mm": [None, 220.0, 600.0, 1000.0],
}


def validate_surface_settings(params: Dict[str, Any], supported_surfaces=None) -> list[str]:
    """
    Check the scoring-surface settings: at least one surface, increasing positions, one optional name per contribution (all different), source 'vacuum' or 'air', positive air lengths, valid ripple-filter contribution and, if the geometry is given, kind / centroid / length of every contribution consistent with the surfaces.

    Args:
        params: Parameter dict with `positions_scoring` and the optional `contribution_names`, `contribution_sources`, `air_lengths_mm`, `ripple_filters`, `ripple_filter_contribution`.
        supported_surfaces: Optional collection with the numbers of surfaces the analysis can handle (None = any number).

    Returns:
        List of error messages (empty if the settings are valid).
    """
    try:
        setup = MyLib.normalize_surface_setup(params)
    except (KeyError, ValueError, TypeError) as exc:
        return [f"Scoring surfaces: {exc}"]
    if supported_surfaces is not None and setup["n_surfaces"] not in set(supported_surfaces):
        allowed = ", ".join(str(n) for n in sorted(set(supported_surfaces)))
        return [f"This analysis supports {allowed} scoring surfaces for now, but {setup['n_surfaces']} were given."]
    if setup["geometry_ok"]:
        return MyLib.contribution_geometry_problems(setup)
    return []


def contribution_summary_table(params: Dict[str, Any]) -> pd.DataFrame:
    """
    Table of the contributions as the analysis will use them (names completed with the defaults).

    Args:
        params: Parameter dict with `positions_scoring` and the optional contribution settings.

    Returns:
        DataFrame with one row per contribution: number, name, source run, bounding surfaces [cm], air length [mm], kind, centroid [cm] and length [mm].
    """
    setup = MyLib.normalize_surface_setup(params)
    positions = setup["positions_cm"]
    rows = []
    for k in range(setup["n_surfaces"]):
        rows.append({
            "Contribution": k + 1,
            "Name": setup["names"][k],
            "Measured in the run": setup["sources"][k],
            "From [cm]": positions[k - 1] if k >= 1 else "beam start",
            "To [cm]": positions[k],
            "Air length [mm]": setup["air_lengths_mm"][k],
            "Kind": setup["kinds"][k],
            "Centroid [cm]": setup["centers_cm"][k],
            "Length [mm]": setup["lengths_mm"][k],
        })
    return pd.DataFrame(rows)


def surface_settings_widgets(st, params: Dict[str, Any], key_prefix: str = "surf_", with_sources: bool = True,
                             with_air_lengths: bool = True, with_geometry: bool = True) -> list[str]:
    """
    Draw the inputs of the scoring surfaces and of the contributions between them, and write the values in `params`.

    The user chooses the number of surfaces (at least 1), the position of each and, for each contribution (the material before surface 1 and the material between consecutive surfaces), an optional name (empty = 'Material before surface 1', 'Material between surface 1 and 2', ...), the run in which it is measured ('vacuum' by default or 'air') and, optionally, its air length. With `with_geometry` it also says what kind of scatterer each contribution is (thin = 'point', extended = 'distributed'), where its centroid is [cm] and, if extended, how long it is [mm]. If the ripple filters are used, the user also says in which contribution they are.

    Args:
        st: The `streamlit` module (passed in, so that this file does not import Streamlit).
        params: Parameter dict, modified in place (`positions_scoring`, `contribution_names`, `contribution_sources`, `air_lengths_mm`, `ripple_filter_contribution`).
        key_prefix: Prefix of the widget keys (to have several pages or revisions without clashes). Default: 'surf_'.
        with_sources: Show the choice of the source run of each contribution. Default: True.
        with_air_lengths: Show the optional air length of each contribution. Default: True.
        with_geometry: Show the kind (point / distributed), the centroid and the length of each contribution, needed by the reconstruction and prediction methods. Default: True.

    Returns:
        List of error messages (empty if the settings are valid); the errors are also shown on the page.
    """
    old_positions = list(params.get("positions_scoring") or [0.0])
    old_names = list(params.get("contribution_names") or [])
    old_sources = list(params.get("contribution_sources") or [])
    old_lengths = list(params.get("air_lengths_mm") or [])
    old_kinds = list(params.get("contribution_kinds") or [])
    old_centers = list(params.get("contribution_centers_cm") or [])
    old_extents = list(params.get("contribution_lengths_mm") or [])

    # INPUT: Number of scoring surfaces (at least 1). There is one contribution per surface.
    n = int(st.number_input("Number of scoring surfaces", min_value=1, max_value=50, value=max(1, len(old_positions)),
                            step=1, key=key_prefix + "n_surfaces"))
    positions = []
    for i in range(n):
        default = old_positions[i] if i < len(old_positions) else (positions[-1] + 10.0 if positions else 0.0)
        # INPUT: Position of surface i+1 [cm], in beam order (increasing).
        positions.append(float(st.number_input(f"Surface {i + 1} position [cm]", value=float(default), step=1.0,
                                               format="%.3f", key=f"{key_prefix}position_{i}")))
    params["positions_scoring"] = positions

    names, sources, lengths, length_errors = [], [], [], []
    kinds, centers, extents = [], [], []
    st.markdown("**Contributions** (material crossed between the surfaces)")
    for k in range(n):
        default_name = MyLib.default_contribution_name(k + 1)
        # INPUT: Name of the contribution k+1; empty = default name.
        names.append(st.text_input(f"Name of contribution {k + 1}", value=str(old_names[k]) if k < len(old_names) and old_names[k] else "",
                                   placeholder=default_name, key=f"{key_prefix}name_{k}"))
        if with_sources:
            options = ["vacuum", "air"]
            current = str(old_sources[k]).lower() if k < len(old_sources) and old_sources[k] else "vacuum"
            # INPUT: Run in which this contribution is measured: 'vacuum' (solid components) or 'air' (air layers).
            sources.append(st.selectbox(f"Contribution {k + 1}: measured in the run", options,
                                        index=options.index(current) if current in options else 0,
                                        key=f"{key_prefix}source_{k}"))
        if with_air_lengths:
            current_length = old_lengths[k] if k < len(old_lengths) and old_lengths[k] is not None else ""
            # INPUT: Optional air length of the contribution [mm], only for the checks in mrad/sqrt(mm).
            text = st.text_input(f"Contribution {k + 1}: air length [mm] (optional)", value=str(current_length),
                                 key=f"{key_prefix}air_length_{k}")
            if text.strip():
                try:
                    lengths.append(float(text))
                except ValueError:
                    lengths.append(None)
                    length_errors.append(f"Air length of contribution {k + 1} is not a number.")
            else:
                lengths.append(None)
        if with_geometry:
            kind_options = ["point", "distributed"]
            current_kind = str(old_kinds[k]).lower() if k < len(old_kinds) and old_kinds[k] else "point"
            # INPUT: Kind of scatterer: 'point' (thin, one kick at the centroid) or 'distributed' (extended, spread around the centroid).
            kind = st.selectbox(f"Contribution {k + 1}: kind of scatterer", kind_options,
                                index=kind_options.index(current_kind) if current_kind in kind_options else 0,
                                key=f"{key_prefix}kind_{k}")
            low = positions[k - 1] if k >= 1 else positions[0] - 10.0
            default_center = old_centers[k] if k < len(old_centers) and old_centers[k] is not None else (low + positions[k]) / 2.0
            # INPUT: Position of the centroid of the contribution [cm]: it must lie between the previous surface and this one.
            center = float(st.number_input(f"Contribution {k + 1}: centroid [cm]", value=float(default_center), step=1.0,
                                           format="%.3f", key=f"{key_prefix}center_{k}"))
            extent = None
            if kind == "distributed":
                default_extent = old_extents[k] if k < len(old_extents) and old_extents[k] else 10.0
                # INPUT: Length of the distributed contribution [mm], centred on the centroid.
                extent = float(st.number_input(f"Contribution {k + 1}: length [mm]", min_value=0.001, value=float(default_extent),
                                               step=1.0, format="%.3f", key=f"{key_prefix}extent_{k}"))
            kinds.append(kind)
            centers.append(center)
            extents.append(extent)
    params["contribution_names"] = names
    params["contribution_sources"] = sources if with_sources else ["vacuum"] * n
    params["air_lengths_mm"] = lengths if with_air_lengths else [None] * n
    if with_geometry:
        params["contribution_kinds"] = kinds
        params["contribution_centers_cm"] = centers
        params["contribution_lengths_mm"] = extents
    else:
        for key in ("contribution_kinds", "contribution_centers_cm", "contribution_lengths_mm"):
            params.pop(key, None)

    if params.get("ripple_filters"):
        default_ripple = int(params.get("ripple_filter_contribution") or (2 if n >= 2 else 1))
        # INPUT: Contribution that contains the ripple filters.
        params["ripple_filter_contribution"] = int(st.number_input(
            "Contribution that contains the ripple filters", min_value=1, max_value=n,
            value=min(max(default_ripple, 1), n), step=1, key=key_prefix + "ripple_contribution"))
    else:
        params.pop("ripple_filter_contribution", None)

    errors = length_errors + validate_surface_settings(params)
    for message in errors:
        st.error(message)
    if not errors:
        st.caption("Contributions used: " + "; ".join(
            f"{k + 1}) {name}" for k, name in enumerate(MyLib.normalize_surface_setup(params)["names"])))
    return errors



# ================================================================================================
# 1. Parallel-beam analysis (former libreriaberetta_streamlit.py)
# ================================================================================================


COMMON_DEFAULT_PARAMETERS: Dict[str, Any] = {
    "ripple_filters": False,
    "particle_type": "carbon",
    "column_names": [
        "particle",
        "x - coordinate",
        "y - coordinate",
        "scoring position",
        "cx",
        "cy",
        "cz",
        "total energy",
        "momentum",
    ],
    "cleaning_cut_mode": "ellipse",
    "ellipse_cut": 0.1,
    "theta_percentile_min": 0.0,
    "theta_percentile_max": 99.0,
    "angle_percentile_min": 0.0,
    "angle_percentile_max": 99.0,
    "positions_scoring": [-96.0, -60.0, 0.0, 100.0],
    "contribution_names": list(LEGACY_CONTRIBUTION_DEFAULTS["contribution_names"]),
    "contribution_sources": list(LEGACY_CONTRIBUTION_DEFAULTS["contribution_sources"]),
    "air_lengths_mm": list(LEGACY_CONTRIBUTION_DEFAULTS["air_lengths_mm"]),
    "contribution_kinds": list(LEGACY_CONTRIBUTION_DEFAULTS["contribution_kinds"]),
    "contribution_centers_cm": list(LEGACY_CONTRIBUTION_DEFAULTS["contribution_centers_cm"]),
    "contribution_lengths_mm": list(LEGACY_CONTRIBUTION_DEFAULTS["contribution_lengths_mm"]),
    "tolerance": 0.5,
    "columns": {
        "x - coordinate": "x",
        "y - coordinate": "y",
        "x_prime": "xp",
        "y_prime": "yp",
        "theta": "theta",
        "delta energy": "delta energy",
        "delta_xp": "delta_xp",
        "delta_yp": "delta_yp",
        "delta_energy": "delta_energy",
        "delta_theta": "delta_theta",
    },
    "FWHM_0": 15.0,
    "sigma_0_angle": 0.0,
    "sigma_0_theta": 0.0,
    "z0": -1200,
    "X0": 360.8,
    "j": 0.200,
    "Z_A_water": 0.555,
    "K": 0.307075,
    "I": 78.0 * 1e-6,
    "rest_energy_electron": 0.511,
    "X0_air": 3e5,
    "run_wiener_synthetic_test": True,
    "covariance0_x": 0.0,
    "covariance0_y": 0.0,

}


PROTON_DEFAULT_PARAMETERS: Dict[str, Any] = {
    "particle_type": "proton",
    "rest_energy": 938.272,
    "kinetic_energy": 228.57,
    "z": 1,
}


CARBON_DEFAULT_PARAMETERS: Dict[str, Any] = {
    "particle_type": "carbon ion",
    "rest_energy": 11.1748638 * 1e3,
    "kinetic_energy": 4.78608 * 1e3,
    "z": 6,
}


def get_default_parameters(particle_type: str = "carbon ion") -> Dict[str, Any]:
    """
    Return a fresh deep copy of the default parameters of the parallel-beam analysis (common values updated with the proton or carbon-ion beam values).

    Args:
        particle_type: 'carbon ion' or 'proton' (case-insensitive). Default: 'carbon ion'.

    Returns:
        Dict of parameters. Raises ValueError for an unsupported particle type.
    """
    particle_type = str(particle_type).strip().lower()

    params = copy.deepcopy(COMMON_DEFAULT_PARAMETERS)

    if particle_type == "proton":
        params.update(copy.deepcopy(PROTON_DEFAULT_PARAMETERS))
    elif particle_type == "carbon ion":
        params.update(copy.deepcopy(CARBON_DEFAULT_PARAMETERS))
    else:
        raise ValueError(f"Unsupported particle_type: {particle_type}")

    return params


def validate_inputs(file_vacuum: str, file_air: str, params: Dict[str, Any]) -> list[str]:
    """
    Check the minimum requirements to launch the analysis.

    Args:
        file_vacuum: Path of the vacuum-run file (must not be empty).
        file_air: Path of the air-run file (must not be empty).
        params: Parameter dict; needs a non-empty `positions_scoring` and `tolerance` > 0.

    Returns:
        List of error messages (empty if the inputs are valid).
    """
    errors: list[str] = []
    if not file_vacuum:
        errors.append("The vacuum file path is empty.")
    if not file_air:
        errors.append("The air file path is empty.")
    for label, file in (("vacuum", file_vacuum), ("air", file_air)):
        if file and not Path(str(file).strip().strip('"').strip("'")).expanduser().is_file():
            errors.append(f"The {label} file does not exist: {file}")
    errors += validate_surface_settings(params)
    if params.get("tolerance", 0) <= 0:
        errors.append("tolerance must be > 0.")

    return errors


def format_parameters_for_table(params: Dict[str, Any]) -> pd.DataFrame:
    """
    Convert the parameter dict to a two-column table (parameter, value) for display; the `binning` entry is skipped.

    Args:
        params: Parameter dict.

    Returns:
        DataFrame with columns `parameter` and `value`.
    """
    rows = []
    for key, value in params.items():
        if key == "binning":
            continue
        rows.append({"parameter": key, "value": repr(value)})
    return pd.DataFrame(rows)


def run_analysis(file_vacuum: str, file_air: str, params: Dict[str, Any], library_module: Any, progress_callback = None) -> Dict[str, Any]:
    """
    Run `library_module.run_whole` on the vacuum and air files, capturing stdout/stderr and timing. It never raises: errors are returned in the output dict.

    Args:
        file_vacuum: Path of the vacuum-run file.
        file_air: Path of the air-run file.
        params: Parameter dict.
        library_module: Module providing `run_whole` (normally `MyLib`); its global `constant_parameters` is set to `params` first.
        progress_callback: Accepted for interface compatibility; not used. Default: None.

    Returns:
        Dict with `success`, `result`, `stdout`, `stderr`, `elapsed_seconds` (and `traceback` on failure).
    """
    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    started_at = time.time()

    try:
        with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
            library_module.constant_parameters = params
            result = library_module.run_whole(file_vacuum, file_air, params)
        elapsed = time.time() - started_at
        return {
            "success": True,
            "result": result,
            "stdout": stdout_buffer.getvalue(),
            "stderr": stderr_buffer.getvalue(),
            "elapsed_seconds": elapsed,
        }
    except Exception:
        elapsed = time.time() - started_at
        return {
            "success": False,
            "result": None,
            "stdout": stdout_buffer.getvalue(),
            "stderr": stderr_buffer.getvalue(),
            "elapsed_seconds": elapsed,
            "traceback": traceback.format_exc(),
        }


def build_summary_metrics(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Small summary of the configuration: number of scoring surfaces, tolerance and rest energy.

    Args:
        params: Parameter dict.

    Returns:
        Dict of summary values.
    """
    return {
        "scoring surfaces": len(params.get("positions_scoring", [])),
        "tolerance [cm]": params.get("tolerance"),
        "rest energy [MeV]": params.get("rest_energy"),
    }


def extract_result_objects(result: Any) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a result dict into scalar entries and nested objects (type and 500-character preview).

    Args:
        result: Result returned by `run_whole` (a dict, or any other object).

    Returns:
        (scalar table, nested-objects table) as DataFrames.
    """
    if isinstance(result, dict):
        scalar_rows = []
        nested_rows = []
        for key, value in result.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                scalar_rows.append({"key": key, "value": value})
            else:
                nested_rows.append({"key": key, "type": type(value).__name__, "preview": repr(value)[:500]})
        return pd.DataFrame(scalar_rows), pd.DataFrame(nested_rows)

    return pd.DataFrame([{"value": repr(result)[:2000]}]), pd.DataFrame()


TABLE_KEYS = [
    "scatterers_comparison",
    "direct_methods_comparison",
    "inverse_methods_comparison",
    "direct_methods_comparison_withair",
    "direct_methods_comparison_withair_angle",
    "direct_methods_comparison_withair_total",
    "direct_methods_comparison_withair_angle_total",
    "comparison_convolution",
]


def build_excel_export(result: dict) -> bytes:
    """
    Write the comparison tables listed in `TABLE_KEYS` to an Excel workbook, one sheet per table (names truncated to 31 characters).

    Args:
        result: Result dict of `run_whole`.

    Returns:
        Bytes of the .xlsx file.
    """
    output = io.BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for key in TABLE_KEYS:
            value = result.get(key)
            if isinstance(value, pd.DataFrame):
                sheet_name = key[:31]  # Excel limits sheet names to 31 characters
                value.to_excel(writer, sheet_name=sheet_name)

    output.seek(0)
    return output.getvalue()


# ================================================================================================
# 2. Matched-beam analysis (former libreriaberetta_streamlit_simulations.py)
# ================================================================================================


COMMON_DEFAULT_PARAMETERS_simulations: Dict[str, Any] = {
    "ripple_filters": False,
    "particle_type": "carbon ion",
    "twiss_reference_z_mm": -6000,
    "twiss_alpha_x": 1.20000,
    "twiss_beta_x": 12.200,
    "twiss_emittance_x": 1.4,
    "twiss_alpha_y": 1.20000,
    "twiss_beta_y": 12.200,
    "twiss_emittance_y": 1.4,
    "column_names": [
        "particle", "x - coordinate", "y - coordinate", "scoring position",
        "cx", "cy", "cz", "total energy", "momentum",
    ],
    "positions_scoring": [-96.0, -60.0, 0.0, 100.0],
    "contribution_names": list(LEGACY_CONTRIBUTION_DEFAULTS["contribution_names"]),
    "contribution_sources": list(LEGACY_CONTRIBUTION_DEFAULTS["contribution_sources"]),
    "tolerance": 0.5,
    "columns": {
        "x - coordinate": "x", "y - coordinate": "y",
        "x_prime": "xp", "y_prime": "yp", "theta": "theta",
        "delta energy": "delta energy", "delta_xp": "delta_xp",
        "delta_yp": "delta_yp", "delta_energy": "delta_energy",
        "delta_theta": "delta_theta",
    },
    "FWHM_0_x": 9.725,
    "FWHM_0_y": 9.725,
    "sigma_0_angle": 0.0,
    "sigma_0_theta": 0.0,
    "z0": -1200.0,
    "X0": 360.8,
    "j": 0.200,
    "Z_A_water": 0.555,
    "K": 0.307075,
    "I": 78.0e-6,
    "rest_energy_electron": 0.511,
    "X0_air": 3e5,
    "selected_scatterers": ["vacuum_window", "nozzle", "air"],
}


PROTON_DEFAULT_PARAMETERS_simulations: Dict[str, Any] = {
    "particle_type": "proton", "rest_energy": 938.272, "z": 1,
}


CARBON_DEFAULT_PARAMETERS_simulations: Dict[str, Any] = {
    "particle_type": "carbon ion", "rest_energy": 11.1748638e3, "z": 6,
}


SCATTERER_COLUMNS_simulations = [
    "component", "name", "kind", "z_mm", "z_start_mm", "z_end_mm",
    "sigma_xp", "sigma_yp",
]


ENERGY_LEVEL_OPTIONS = ("minimum", "maximum")


DEFAULT_ENERGY_LEVEL = "maximum"


def get_default_parameters_simulations(
    particle_type: str = "carbon ion",
    energy_level: str = DEFAULT_ENERGY_LEVEL,
    *,
    library_module: Any = None,
) -> Dict[str, Any]:
    """
    Build a fresh matched-beam configuration from the library beam preset for a species and energy level (the level is explicit, never inferred from a file name). The kinetic energy comes from the preset.

    Args:
        particle_type: 'proton' or 'carbon ion'. Default: 'carbon ion'.
        energy_level: 'minimum' or 'maximum' calibrated preset. Default: DEFAULT_ENERGY_LEVEL.
        library_module: Module providing `get_beam_preset` and `default_scatterer_table`; the imported `MyLib` if None. Default: None.

    Returns:
        Dict of parameters including the default scatterer table.
    """
    particle_type = str(particle_type).strip().lower()
    energy_level = str(energy_level).strip().lower()
    if particle_type not in ("proton", "carbon ion"):
        raise ValueError(f"Unsupported particle_type: {particle_type}")
    if energy_level not in ENERGY_LEVEL_OPTIONS:
        raise ValueError("energy_level must be 'minimum' or 'maximum'.")
    if library_module is None:
        from . import MyLib as library_module

    preset = library_module.get_beam_preset(particle_type, energy_level)
    params = copy.deepcopy(COMMON_DEFAULT_PARAMETERS_simulations)
    defaults = (PROTON_DEFAULT_PARAMETERS_simulations if particle_type == "proton"
                else CARBON_DEFAULT_PARAMETERS_simulations)
    params.update(copy.deepcopy(defaults))
    params["particle_type"] = particle_type
    params["energy_level"] = energy_level
    params["kinetic_energy"] = float(preset["kinetic_energy"])
    if "case" in preset:
        params["beam_preset_case"] = preset["case"]

    table = library_module.default_scatterer_table(particle_type, energy_level)
    if not isinstance(table, pd.DataFrame):
        table = pd.DataFrame(table)
    missing = [name for name in SCATTERER_COLUMNS_simulations if name not in table.columns]
    if missing:
        raise ValueError(f"Default scatterer table is missing columns: {missing}")
    params["scatterer_table"] = table.loc[:, SCATTERER_COLUMNS_simulations].to_dict(orient="records")
    return params


def validate_inputs_simulations(file: str, params: Dict[str, Any]) -> list[str]:
    """
    Check the minimum requirements to launch the matched-beam analysis.

    Args:
        file: Path of the simulation file.
        params: Parameter dict.

    Returns:
        List of error messages (empty if valid).
    """
    errors: list[str] = []
    if not str(file).strip():
        errors.append("The file path is empty.")
    errors += validate_surface_settings(params)  # any number N >= 1 of scoring surfaces
    if float(params.get("tolerance", 0.0)) <= 0.0:
        errors.append("tolerance must be > 0.")
    if params.get("particle_type") not in ("carbon ion", "proton"):
        errors.append("particle_type must be 'carbon ion' or 'proton'.")
    if params.get("energy_level") not in ENERGY_LEVEL_OPTIONS:
        errors.append("energy_level must be 'minimum' or 'maximum'.")
    return errors


def run_analysis_simulations(
    file: str,
    params: Dict[str, Any],
    library_module: Any,
    progress_callback=None,
) -> Dict[str, Any]:
    """
    Run `library_module.run_whole_simulations` on one file, capturing stdout/stderr and timing. It never raises.

    Args:
        file: Path of the simulation file.
        params: Parameter dict.
        library_module: Module providing `run_whole_simulations`; its global `constant_parameters` is set to `params` first.
        progress_callback: Accepted for interface compatibility; not used. Default: None.

    Returns:
        Dict with `success`, `result`, `stdout`, `stderr`, `elapsed_seconds` (and `traceback` on failure).
    """
    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    started_at = time.time()
    try:
        with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
            library_module.constant_parameters = params
            result = library_module.run_whole_simulations(file, params)
        return {
            "success": True, "result": result,
            "stdout": stdout_buffer.getvalue(), "stderr": stderr_buffer.getvalue(),
            "elapsed_seconds": time.time() - started_at,
        }
    except Exception:
        return {
            "success": False, "result": None,
            "stdout": stdout_buffer.getvalue(), "stderr": stderr_buffer.getvalue(),
            "elapsed_seconds": time.time() - started_at,
            "traceback": traceback.format_exc(),
        }


# ================================================================================================
# 3. CT / bar-of-charge analysis (former libreriaberetta_streamlit_CT.py)
# ================================================================================================


SCATTERER_COLUMNS_CT = ["component", "name", "kind", "z_mm", "z_start_mm", "z_end_mm", "sigma_xp", "sigma_yp"]


STAGES = (
    ("before", "Measured profiles: no deconvolution"),
    ("after", "Deconvolution with configured scattering"),
    ("fit", "Deconvolution with fitted Gaussian component"),
    ("intrinsic", "Intrinsic fitted bar: two uniforms, no Gaussian"),
)


COMMON_SCALE_STAGES = ("before", "after", "fit")


BRANCH_PREFIX = {"fit": "fit_branch", "intrinsic": "intrinsic_branch"}


BRANCH_NAME = {"fit": "Fitted-Gaussian", "intrinsic": "Intrinsic-bar"}


STATIC_FIGURE_TITLES = {
    "sigma_vs_phase": "Scattering sigma vs initial phase",
    "sinograms_before": "Sinograms - measured profiles",
    "sinograms_after": "Sinograms - configured-scattering deconvolution",
    "sinograms_fit": "Sinograms - fitted-Gaussian deconvolution",
    "sinograms_intrinsic": "Sinograms - intrinsic fitted bar (two uniforms)",
    "reconstructions_before": "CT - measured profiles",
    "reconstructions_after": "CT - configured-scattering deconvolution",
    "reconstructions_fit": "CT - fitted-Gaussian deconvolution",
    "reconstructions_intrinsic": "CT - intrinsic fitted bar (two uniforms)",
}


FIXED_SETTINGS = {
    "ct_quality": "accurate", "ct_cut_scope": "joint", "ct_surface_3d": True,
    "ct_surface_points": 128, "ct_save_figures": False,
    "ct_gaussian_phase_from_x": True,
    "ct_radial_symmetry_x": False, "ct_radial_symmetry_y": False,
}


COMMON_DEFAULT_PARAMETERS_CT = {
    "particle_type": "carbon ion",
    "column_names": ["particle", "x - coordinate", "y - coordinate", "scoring position", "cx", "cy", "cz", "total energy", "momentum"],
    "twiss_reference_z_mm": -6000.,
    "twiss_alpha_x": 1.2, "twiss_beta_x": 12.2, "twiss_emittance_x": 1.4,
    "twiss_alpha_y": 1.2, "twiss_beta_y": 12.2, "twiss_emittance_y": 1.4,
    "ct_z_mm": 0., "ct_tolerance_mm": .01, "ct_position_to_mm": 10.,
    "ct_surface_column": "scoring position", "ct_x_column": "x - coordinate", "ct_y_column": "y - coordinate",
    "ct_weight_column": None, "ct_equality_filters": {}, "ct_chunksize": 200000,
    "ct_max_angular_gap_deg": 15., "ct_offset_x_mm": 0., "ct_offset_y_mm": 0.,
    "ct_transfer_x": None, "ct_transfer_y": None, "ct_ab_x": None, "ct_ab_y": None,
    "ct_radon_filter": "ramp", "ct_output_dir": "CT_results", "scatterer_table": [],
    "ct_source_model_x": "bar", "ct_source_model_y": "gaussian",
    "bar_full_height_x": .2, "bar_full_height_y": .2,
    "ct_cut_mode": "angle_percentile", "angle_percentile_min": 1., "angle_percentile_max": 99.,
    "theta_percentile_min": 0., "theta_percentile_max": 99., "ellipse_peak_fraction": .01,
    "ct_random_seed": 1729, "ct_fit_rectangular": False, "ct_fit_quadrature_order": 24,
    **FIXED_SETTINGS,
}


# Defaults of the histogram (bar-of-charge) analysis launched from the CT tab. They replace the
# defaults of the former external module `libreriaberetta_streamlit_bar` (values copied from the
# matched-beam defaults plus the bar-fit keys: CHECK them against your old module).
HISTOGRAM_DEFAULT_PARAMETERS: Dict[str, Any] = {'ripple_filters': False,
 'particle_type': 'carbon ion',
 'twiss_reference_z_mm': -6000,
 'twiss_alpha_x': 1.2,
 'twiss_beta_x': 12.2,
 'twiss_emittance_x': 1.4,
 'twiss_alpha_y': 1.2,
 'twiss_beta_y': 12.2,
 'twiss_emittance_y': 1.4,
 'column_names': ['particle',
                  'x - coordinate',
                  'y - coordinate',
                  'scoring position',
                  'cx',
                  'cy',
                  'cz',
                  'total energy',
                  'momentum'],
 'positions_scoring': [-96.0, -60.0, 0.0, 100.0],
 'tolerance': 0.5,
 'columns': {'x - coordinate': 'x',
             'y - coordinate': 'y',
             'x_prime': 'xp',
             'y_prime': 'yp',
             'theta': 'theta',
             'delta energy': 'delta energy',
             'delta_xp': 'delta_xp',
             'delta_yp': 'delta_yp',
             'delta_energy': 'delta_energy',
             'delta_theta': 'delta_theta'},
 'FWHM_0_x': 9.725,
 'FWHM_0_y': 9.725,
 'sigma_0_angle': 0.0,
 'sigma_0_theta': 0.0,
 'z0': -1200.0,
 'X0': 360.8,
 'j': 0.2,
 'Z_A_water': 0.555,
 'K': 0.307075,
 'I': 7.8e-05,
 'rest_energy_electron': 0.511,
 'X0_air': 300000.0,
 'bar_fit_rectangular': False,
 'bar_fit_quadrature_order': 24,
 'bar_sigma_quantity': 'total_rms'}


def validate_histogram_inputs(file: str, params: Dict[str, Any]) -> list[str]:
    """Check the minimum requirements to launch the histogram (bar-of-charge) analysis on one file.

    Args:
        file: Path of the simulation file (must not be empty).
        params: Histogram parameter dict; needs a non-empty numeric `positions_scoring` and `tolerance` > 0.

    Returns:
        List of error messages (empty if valid).
    """
    errors: list[str] = []
    if not str(file).strip():
        errors.append("The file path is empty.")
    positions = params.get("positions_scoring", [])
    if not positions:
        errors.append("positions_scoring cannot be empty.")
    elif not all(isinstance(value, (int, float)) for value in positions):
        errors.append("positions_scoring must contain only numeric values.")
    if float(params.get("tolerance", 0.0)) <= 0.0:
        errors.append("tolerance must be > 0.")
    return errors


def run_histogram_analysis(file: str, params: Dict[str, Any], library_module: Any) -> Dict[str, Any]:
    """Run `library_module.run_whole_bar_of_charge` on one file, capturing stdout/stderr and timing. It never raises.

    Args:
        file: Path of the simulation file.
        params: Histogram parameter dict (see `HISTOGRAM_DEFAULT_PARAMETERS`); it is also stored in the
            library global `constant_parameters` before running.
        library_module: Module providing `run_whole_bar_of_charge` (normally `MyLib`).

    Returns:
        Dict with `success`, `result`, `stdout`, `stderr`, `elapsed_seconds` (and `traceback` on failure).
    """
    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    started_at = time.time()
    try:
        with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
            library_module.constant_parameters = params
            result = library_module.run_whole_bar_of_charge(file, params)
        return {
            "success": True, "result": result,
            "stdout": stdout_buffer.getvalue(), "stderr": stderr_buffer.getvalue(),
            "elapsed_seconds": time.time() - started_at,
        }
    except Exception:
        return {
            "success": False, "result": None,
            "stdout": stdout_buffer.getvalue(), "stderr": stderr_buffer.getvalue(),
            "elapsed_seconds": time.time() - started_at,
            "traceback": traceback.format_exc(),
        }


BEAM_ENERGY_DEFAULTS = {
    "proton": {
        "particle_type": "proton",
        "rest_energy": 938.272,
        "kinetic_energy": 228.57,
        "z": 1,
    },


    "carbon ion": {
        "particle_type": "carbon ion",
        "rest_energy": 11.1748638e3,
        "kinetic_energy": 4.78608e3,
        "z": 6,
    },
}


REMOVED_KEYS = (
    "ct_n_bins", "ct_half_width", "ct_wiener_lambda", "ct_scattering", "ct_kernel_mode",
    "ct_sigma_scattering_x_mm", "ct_sigma_scattering_y_mm", "ct_scatterers", "selected_scatterers",
    "ct_angle_percentile_enabled", "ct_angle_percentile_min", "ct_angle_percentile_max",
    "ct_gaussian_population", "ct_source_confirmed",
)


SHARED_KEYS = (
    "particle_type", "rest_energy", "kinetic_energy", "z", "column_names", "twiss_reference_z_mm",
    "twiss_alpha_x", "twiss_beta_x", "twiss_emittance_x", "twiss_alpha_y", "twiss_beta_y", "twiss_emittance_y",
)


CUT_MODES = ("ellipse", "theta", "angle_percentile")


CUT_KEYS = {"ellipse": ("ellipse_peak_fraction",), "theta": ("theta_percentile_min", "theta_percentile_max"),
            "angle_percentile": ("angle_percentile_min", "angle_percentile_max")}


def parse_float(text):
    """
    Parse a number from text, accepting a decimal comma.

    Args:
        text: Text to parse.

    Returns:
        float, or None if the text is not a finite number.
    """
    try:
        value = float(str(text).strip().replace(",", "."))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def ct_positions_cm(ct_parameters):
    """
    Scoring-surface positions of the CT run converted from mm to cm.

    Args:
        ct_parameters: CT parameter dict.

    Returns:
        List of floats [cm].
    """
    surfaces = ct_parameters.get("ct_surfaces_mm") or [ct_parameters.get("ct_z_mm", 0.)]
    return [float(v)/10. for v in surfaces]


def cut_settings(ct_parameters):
    """
    Cleaning-cut settings of the CT, in the format used by the histogram analysis (which always needs a cut).

    Args:
        ct_parameters: CT parameter dict.

    Returns:
        Dict with `cleaning_cut_mode` and its parameters, or None if the CT uses no cut.
    """
    mode = ct_parameters.get("ct_cut_mode")
    if mode not in CUT_MODES:
        return None
    out = {"cleaning_cut_mode": mode}
    for key in CUT_KEYS[mode]:
        out[key] = float(ct_parameters[key])
    return out


def build_histogram_parameters(ct_parameters, settings, bar_defaults=None):
    """
    Build the parameter dict of one histogram (bar-of-charge) analysis from the CT parameters, the per-file settings and the histogram defaults.

    Args:
        ct_parameters: CT parameter dict.
        settings: Per-file settings.
        bar_defaults: Default parameters of the histogram analysis. Default: None.

    Returns:
        Dict of parameters.
    """
    params = copy.deepcopy(bar_defaults if bar_defaults is not None else HISTOGRAM_DEFAULT_PARAMETERS)
    for key in SHARED_KEYS:
        if ct_parameters.get(key) is not None:
            params[key] = copy.deepcopy(ct_parameters[key])
    params["scatterer_table"] = copy.deepcopy(ct_parameters.get("scatterer_table", []))
    params["bar_fit_rectangular"] = bool(ct_parameters.get("ct_fit_rectangular", params.get("bar_fit_rectangular", False)))
    params["bar_fit_quadrature_order"] = int(ct_parameters.get("ct_fit_quadrature_order", params.get("bar_fit_quadrature_order", 24)))
    params["bar_sigma_quantity"] = "total_rms"
    params.update(copy.deepcopy(settings))
    return params


def file_settings(cfg, row):
    """
    Settings of one file: the common ones plus the source phases (x and y) read from the run manifest row.

    Args:
        cfg: Histogram configuration from `render_run_settings`.
        row: Run-manifest row.

    Returns:
        Dict of settings.
    """
    settings = copy.deepcopy(cfg["settings"])
    for plane in ("x", "y"):
        settings[f"bar_phase_{plane}_deg"] = parse_float(row.get(f"phase_{plane}_deg"))
    return settings


def validate_file(path, params):
    """
    Validate one file for the histogram analysis: the file exists, the parameters are valid, at least one scatterer is selected and every selected scatterer is in the table.

    Args:
        path: Path of the file.
        params: Parameter dict.

    Returns:
        List of error messages.
    """
    errors = []
    if not Path(str(path)).expanduser().is_file():
        errors.append(f"File not found: {path}")
    errors.extend(validate_histogram_inputs(str(path), params))
    if not params.get("selected_scatterers"):
        errors.append("Select at least one scatterer component.")
    components = {str(r.get("component")) for r in params.get("scatterer_table", [])}
    missing = set(params.get("selected_scatterers", [])) - components
    if missing:
        errors.append(f"Selected scatterers not in the scatterer table: {sorted(missing)}.")
    return errors


def render_run_settings(st, ct_parameters, folder, runs):
    """
    Streamlit section of the Run tab with the settings of the histogram analysis (enable, files, tolerance, source bar width/height, cut, scatterers).

    Args:
        st: The streamlit module.
        ct_parameters: CT parameter dict.
        folder: Simulation folder.
        runs: Run manifest DataFrame.

    Returns:
        Dict `cfg` with `enabled`, `files`, `settings` and `errors`.
    """
    cfg = dict(enabled=False, files=[], settings={}, errors=[])
    with st.expander("Histogram analysis (bar of charge)", expanded=False):
        cfg["enabled"] = st.checkbox("Run the histogram analysis after the CT", value=False, key="hist_enabled",
            help="Runs the existing bar-of-charge analysis on the selected manifest files, at the same scoring surfaces.")
        if not cfg["enabled"]:
            st.caption("Off: only the CT is run.")
            return cfg
        defaults = HISTOGRAM_DEFAULT_PARAMETERS
        files = [str(v) for v in runs["file"].dropna()] if "file" in runs else []
        if not files:
            cfg["errors"].append("Histograms: load the file manifest first (Files tab).")
            return cfg
        cfg["files"] = st.multiselect("Files to analyse (one bar-of-charge run per file)", files, default=files[:1], key="hist_files")
        if not cfg["files"]:
            cfg["errors"].append("Histograms: select at least one file.")
        positions = ct_positions_cm(ct_parameters)
        st.caption("Scoring surfaces [cm], from the CT sidebar: " + ", ".join(f"{v:g}" for v in positions)
                   + ". Phases are read from the manifest for each file. Particle, energy, Twiss, columns and scatterer table come from the CT settings.")
        c1, c2, c3 = st.columns(3)
        tolerance = c1.number_input("Surface tolerance [cm]", min_value=1e-6, value=float(ct_parameters.get("ct_tolerance_mm", .01))/10.,
                                    format="%.6f", key="hist_tolerance")
        z0 = c2.number_input("z0 [mm]", value=float(defaults["z0"]), key="hist_z0")
        ripple = c3.checkbox("Use ripple filters", value=bool(defaults["ripple_filters"]), key="hist_ripple")
        c1, c2, c3, c4 = st.columns(4)
        fwhm_x = c1.number_input("FWHM0 x [mm]", value=float(defaults["FWHM_0_x"]), key="hist_fwhm_x")
        fwhm_y = c2.number_input("FWHM0 y [mm]", value=float(defaults["FWHM_0_y"]), key="hist_fwhm_y")
        s_angle = c3.number_input("sigma0 angle [mrad]", value=float(defaults["sigma_0_angle"]), key="hist_sigma_angle")
        s_theta = c4.number_input("sigma0 theta [mrad]", value=float(defaults["sigma_0_theta"]), key="hist_sigma_theta")
        st.caption("Normalized bar at the reference plane: full width/height BEFORE rotation, as sampled by the Fortran source. "
                   "Height is taken from the CT settings; width is not known to the CT and must be entered.")
        bar_values = {}
        for plane in ("x", "y"):
            a, b = st.columns(2)
            bar_values[f"bar_full_width_{plane}"] = parse_float(a.text_input(f"Full width, plane {plane}", key=f"hist_w_{plane}"))
            height = ct_parameters.get(f"bar_full_height_{plane}")
            bar_values[f"bar_full_height_{plane}"] = parse_float(b.text_input(
                f"Full height, plane {plane}", value="" if height is None else f"{float(height):g}", key=f"hist_h_{plane}"))
        cut = cut_settings(ct_parameters)
        if cut is None:
            st.caption("The CT uses no particle cut, but the bar-of-charge analysis needs one.")
            mode = st.selectbox("Cleaning cut mode (histograms only)", CUT_MODES, key="hist_cut_mode")
            cut = {"cleaning_cut_mode": mode}
            if mode == "ellipse":
                cut["ellipse_peak_fraction"] = st.number_input("Ellipse cut fraction", 1e-5, .99999, .001, 1e-4, format="%.5f", key="hist_ellipse")
            elif mode == "theta":
                cut["theta_percentile_min"] = st.number_input("Theta percentile min", 0., 100., 0., .1, key="hist_theta_min")
                cut["theta_percentile_max"] = st.number_input("Theta percentile max", 0., 100., 99., .1, key="hist_theta_max")
            else:
                cut["angle_percentile_min"] = st.number_input("Angle percentile min", 0., 100., 0., .1, key="hist_angle_min")
                cut["angle_percentile_max"] = st.number_input("Angle percentile max", 0., 100., 99., .1, key="hist_angle_max")
        else:
            st.caption("Particle selection: same as the CT sidebar (" + ", ".join(f"{k}={v}" for k, v in cut.items()) + ").")
        components = list(dict.fromkeys(str(r.get("component")) for r in ct_parameters.get("scatterer_table", []) if r.get("component")))
        selected = st.multiselect("Scatterers present in the simulation", components, default=components, key="hist_scatterers")
        cfg["settings"] = dict(positions_scoring=positions, tolerance=float(tolerance), z0=float(z0), FWHM_0_x=float(fwhm_x),
                               FWHM_0_y=float(fwhm_y), sigma_0_angle=float(s_angle), sigma_0_theta=float(s_theta),
                               ripple_filters=bool(ripple), selected_scatterers=list(selected), **cut, **bar_values)
        table = runs.set_index(runs["file"].astype(str)) if "file" in runs else runs
        for name in cfg["files"]:
            row = table.loc[name]
            row = row.iloc[0] if isinstance(row, pd.DataFrame) else row
            params = build_histogram_parameters(ct_parameters, file_settings(cfg, row), defaults)
            path = (Path(folder).expanduser()/name).resolve() if str(folder).strip() else Path(name)
            cfg["errors"].extend(f"Histograms, {name}: {m}" for m in validate_file(path, params))
    return cfg


def run_histogram_batch(folder, runs, ct_parameters, cfg, library_module, progress_callback=None):
    """
    Run one bar-of-charge histogram analysis per selected file, sequentially; a failed file does not stop the others.

    Args:
        folder: Simulation folder.
        runs: Run manifest DataFrame (columns `file`, `phase_x_deg`, `phase_y_deg`).
        ct_parameters: CT parameter dict.
        cfg: Histogram configuration from `render_run_settings`.
        library_module: Library module (normally `MyLib`).
        progress_callback: Optional function called with a progress dict. Default: None.

    Returns:
        Dict with `files` (one item per file with phases, params and output), `success` and `elapsed_seconds`.
    """
    started = time.perf_counter()
    table = runs.set_index(runs["file"].astype(str))
    items = []
    for i, name in enumerate(cfg["files"]):
        row = table.loc[name]
        row = row.iloc[0] if isinstance(row, pd.DataFrame) else row
        params = build_histogram_parameters(ct_parameters, file_settings(cfg, row), HISTOGRAM_DEFAULT_PARAMETERS)
        path = (Path(folder).expanduser()/name).resolve()
        if progress_callback is not None:
            progress_callback(dict(current=i, total=len(cfg["files"]), status=f"Histograms {i+1}/{len(cfg['files'])}: {name}"))
        output = run_histogram_analysis(str(path), params, library_module)
        items.append(dict(file=name, phase_x_deg=params["bar_phase_x_deg"], phase_y_deg=params["bar_phase_y_deg"],
                          params=params, output=output))
    return dict(files=items, success=all(item["output"]["success"] for item in items),
                elapsed_seconds=time.perf_counter()-started)


def get_default_parameters_CT(particle_type="carbon ion"):
    """
    Return the default CT parameters for a species (common defaults plus beam-energy defaults).

    Args:
        particle_type: 'carbon ion' or 'proton'. Default: 'carbon ion'.

    Returns:
        Dict of parameters.
    """
    particle_type = str(
        particle_type
    ).strip().lower()


    # Compatibility with old configurations.
    if particle_type == "carbon":
        particle_type = "carbon ion"


    if particle_type not in BEAM_ENERGY_DEFAULTS:
        raise ValueError(
            f"Unsupported particle_type: {particle_type}"
        )


    parameters = copy.deepcopy(
        COMMON_DEFAULT_PARAMETERS_CT
    )


    parameters.update(
        copy.deepcopy(
            BEAM_ENERGY_DEFAULTS[particle_type]
        )
    )


    return parameters


def normalize_parameters(params):
    """
    Return a normalized copy of the parameters: migrate old keys, drop removed keys, fill missing defaults, impose the fixed settings and validate the particle type.

    Args:
        params: Parameter dict, possibly old or incomplete.

    Returns:
        Dict of parameters.
    """
    p=copy.deepcopy(params)
    for suffix in ("min", "max"):
        old=f"ct_angle_percentile_{suffix}"
        if old in p:p[f"angle_percentile_{suffix}"]=p[old]
    if p.get("ct_angle_percentile_enabled") is False:p["ct_cut_mode"]="none"
    for key in REMOVED_KEYS:p.pop(key,None)
    for key,value in COMMON_DEFAULT_PARAMETERS_CT.items():p.setdefault(key,copy.deepcopy(value))
    p.update(FIXED_SETTINGS)


    particle_type = str(
        p.get(
            "particle_type",
            "carbon ion",
        )
    ).strip().lower()


    if particle_type == "carbon":
        particle_type = "carbon ion"
        


    if particle_type not in BEAM_ENERGY_DEFAULTS:
        raise ValueError(
            f"Unsupported particle_type: {particle_type}"
        )


    p["particle_type"] = particle_type


    for key, value in BEAM_ENERGY_DEFAULTS[
        particle_type
    ].items():
        if p.get(key) is None:
            p[key] = copy.deepcopy(value)
    return p


def empty_scatterer_table():
    """
    Empty scatterer table with the standard columns.

    Args:
        None.

    Returns:
        Empty DataFrame (float for numeric columns, str otherwise).
    """
    numeric={"z_mm","z_start_mm","z_end_mm","sigma_xp","sigma_yp"}
    return pd.DataFrame({key:pd.Series(dtype=float if key in numeric else str) for key in SCATTERER_COLUMNS_CT})


def prepare_scatterer_table(table):
    """
    Convert a table, list of records or None into a DataFrame with the standard scatterer columns.

    Args:
        table: Scatterer table or records.

    Returns:
        DataFrame.
    """
    p=pd.DataFrame(table).copy()
    if p.empty:return empty_scatterer_table()
    p=p.replace(r"^\s*$",np.nan,regex=True).dropna(how="all")
    for key in ("z_mm","z_start_mm","z_end_mm","sigma_xp","sigma_yp"):
        if key in p:p[key]=pd.to_numeric(p[key].astype("string").str.strip().str.replace(",",".",regex=False),errors="coerce")
    return p


def scan_output_files(folder, pattern="**/*fort.22*", phase_pattern=r"phase_(?P<angle>-?\d+(?:\.\d+)?)"):
    """
    Scan a folder for output files and extract the phase from each file name with a regular expression.

    Args:
        folder: Simulation folder.
        pattern: Glob pattern of the files. Default: '**/*fort.22*'.
        phase_pattern: Regex with the named group `angle`. Default: 'phase_(?P<angle>-?//d+(?://.//d+)?)'.

    Returns:
        DataFrame with `file`, `phase_x_deg`, `phase_y_deg` (both filled with the filename phase).
    """
    root=Path(folder).expanduser().resolve()
    if not root.is_dir():raise NotADirectoryError(f"Simulation folder not found: {root}")
    regex=re.compile(phase_pattern,re.IGNORECASE) if phase_pattern else None
    files=sorted(p for p in root.glob(pattern) if p.is_file() and (p.name.endswith(".22") or p.name.endswith(".22.gz")))
    files=[p for p in files if not(p.suffix==".gz" and p.with_suffix("").is_file())]
    rows=[]
    for path in files:
        relative=str(path.relative_to(root));match=regex.search(relative) if regex else None
        phase=float(match.group("angle")) if match else np.nan
        rows.append(dict(file=relative,phase_x_deg=phase,phase_y_deg=phase))
    return pd.DataFrame(rows,columns=["file","phase_x_deg","phase_y_deg"])


def validate_inputs_CT(folder, runs, params, library_module=None):
    """
    Validate the CT inputs: folder, run table, surfaces, source models, cut settings, positive thicknesses, scatterer table and projection-phase assignment.

    Args:
        folder: Simulation folder.
        runs: Run manifest DataFrame (columns `file`, `phase_x_deg`, `phase_y_deg`).
        params: CT parameter dict.
        library_module: Library module; the imported `MyLib` if None. Default: None.

    Returns:
        List of error messages (empty if valid).
    """
    p=normalize_parameters(params);errors=[];root=Path(str(folder)).expanduser()
    if not str(folder).strip() or not root.is_dir():errors.append("Select an existing simulation folder.")
    lib=library_module or MyLib
    required=("run_CT","ct_prepare_projection_phases","ct_geometry","ct_normalize","ct_wiener","ct_inverse_radon",
              "ct_validate_scatterer_table","ct_scatterer_records","ct_scattering_sigma",
              "apply_dataset_cleaning_cut","ellipse_cut")
    if any(p.get(f"ct_source_model_{v}")=="bar" for v in ("x","y")):
        required+=("fit_bar_gaussian_histogram","bar_gaussian_pdf")
    for name in required:
        if not hasattr(lib,name):errors.append(f"Missing scientific-library function: {name}.")
    if hasattr(lib,"ct_validate_scatterer_table"):
        try:lib.ct_validate_scatterer_table(prepare_scatterer_table(p["scatterer_table"]))
        except Exception as exc:errors.append(f"Scatterer table: {exc}")
    columns=p.get("column_names",[])
    if not columns or len(columns)!=len(set(columns)):errors.append("Column names must be unique and in actual file order.")
    for key in ("ct_surface_column","ct_x_column","ct_y_column"):
        if p.get(key) not in columns:errors.append(f"{key} is not present in column_names.")
    if not({"x_prime","y_prime"}.issubset(columns) or {"cx","cy","cz"}.issubset(columns)):
        errors.append("Raw files must contain x_prime/y_prime or cx/cy/cz.")
    if p.get("ct_weight_column") and p["ct_weight_column"] not in columns:errors.append("Unknown weight column.")
    filters=p.get("ct_equality_filters",{})
    if not isinstance(filters,dict) or set(filters)-set(columns):errors.append("Invalid equality filters.")
    positive=["ct_tolerance_mm","ct_position_to_mm","twiss_beta_x","twiss_beta_y","twiss_emittance_x","twiss_emittance_y"]
    for plane in ("x","y"):
        model=p.get(f"ct_source_model_{plane}")
        if model not in ("bar","gaussian"):errors.append(f"Unsupported source model: {plane}.")
        if model=="bar":positive.append(f"bar_full_height_{plane}")
    for key in ("rest_energy", "kinetic_energy"):
        try:
            value = float(p[key])


            if not math.isfinite(value) or value <= 0:
                raise ValueError()


        except (KeyError, TypeError, ValueError):
            errors.append(
                f"{key} must be finite and positive."
            )
    for key in positive+["ct_z_mm","twiss_reference_z_mm","twiss_alpha_x","twiss_alpha_y","ct_offset_x_mm","ct_offset_y_mm"]:
        try:
            value=float(p[key])
            if not math.isfinite(value) or (key in positive and value<=0):raise ValueError()
        except (KeyError,TypeError,ValueError):errors.append(f"Invalid numeric parameter: {key}.")
    for key in ("ct_chunksize","ct_fit_quadrature_order"):
        try:
            v=p[key]
            if isinstance(v,bool) or int(v)!=v or int(v)<=0:raise ValueError()
        except (KeyError,TypeError,ValueError,OverflowError):errors.append(f"{key} must be a positive integer.")
    mode=p.get("ct_cut_mode")
    if mode not in ("none","angle_percentile","theta","ellipse"):errors.append("Unsupported cut mode.")
    stem={"angle_percentile":"angle","theta":"theta"}.get(mode)
    if stem:
        try:
            lo,hi=float(p[f"{stem}_percentile_min"]),float(p[f"{stem}_percentile_max"])
            if not(math.isfinite(lo) and math.isfinite(hi) and 0<=lo<hi<=100):raise ValueError()
        except (KeyError,TypeError,ValueError):errors.append(f"Invalid {stem} percentiles.")
    if mode=="ellipse":
        try:
            if not 0<float(p["ellipse_peak_fraction"])<1:raise ValueError()
        except (KeyError,TypeError,ValueError):errors.append("Invalid ellipse peak fraction.")
    try:
        maximum=float(p["ct_max_angular_gap_deg"])
        if not math.isfinite(maximum) or not 0<maximum<=180:raise ValueError()
    except (KeyError,TypeError,ValueError):errors.append("Maximum angular gap must be in (0,180].");maximum=None
    if not str(p.get("ct_output_dir","")).strip():errors.append("Specify a results folder.")
    if not hasattr(lib,"ct_prepare_projection_phases"):return errors
    try:table=lib.ct_prepare_projection_phases(runs,p)
    except Exception as exc:return errors+[f"Projection phase assignment: {exc}"]
    if table.empty or "file" not in table:return errors+["Load a manifest or scan the simulation folder."]
    if table.file.isna().any() or table.file.astype(str).str.strip().eq("").any():errors.append("Missing file names.")
    paths=[(root/str(value)).resolve() for value in table.file]
    if len(set(paths))!=len(paths):errors.append("Duplicate files in the manifest.")
    if any(not path.is_file() for path in paths):errors.append("One or more manifest files do not exist.")
    for plane in ("x","y"):
        actual=f"phase_{plane}_deg";column=f"phase_{plane}_reconstruction_deg"
        for key in (actual,column):
            if key not in table or not np.isfinite(pd.to_numeric(table[key],errors="coerce").to_numpy(float)).all():
                errors.append(f"Enter all finite source/reconstruction phases for plane {plane}.")
                break
        else:
            if hasattr(lib,"ct_geometry"):
                try:
                    angles=np.unique(np.round([lib.ct_geometry(p,plane,float(v))[1] for v in table[column]],8))
                    if len(angles)<3:errors.append(f"Plane {plane}: fewer than three distinct CT orientations.")
                    elif maximum is not None and np.diff(np.r_[angles,angles[0]+180.]).max()>maximum:
                        errors.append(f"Plane {plane}: insufficient angular coverage.")
                except Exception as exc:errors.append(f"Projection geometry {plane}: {exc}")
    return errors


def _uniform_sum_cdf(x, mu, a, b):
    """
    CDF of mu + U(-a, a) + U(-b, b), with a and b half-widths (b = 0 gives a single uniform).

    Args:
        x: Evaluation points.
        mu: Centre.
        a: First half-width.
        b: Second half-width.

    Returns:
        CDF values.
    """
    mu, a, b = map(float, (mu, a, b))
    if not np.isfinite([mu, a, b]).all() or a < 0 or b < 0 or max(a, b) <= 0:
        raise ValueError("Require finite mu, a,b >= 0 and at least one positive half-width.")
    a, b = sorted((a, b), reverse=True)
    v = np.asarray(x, float) - mu
    if not np.isfinite(v).all():
        raise ValueError("Non-finite coordinates.")
    if b == 0:
        return np.clip((v+a)/(2*a), 0., 1.)
    q = np.abs(v)
    positive = np.ones_like(q)
    plateau = q <= a-b
    ramp = (q > a-b) & (q < a+b)
    positive[plateau] = .5+q[plateau]/(2*a)
    positive[ramp] = 1.-(a+b-q[ramp])**2/(8*a*b)
    return np.where(v < 0, 1.-positive, positive)


def _intrinsic_bin_density(coordinate, dt, mu, a, b):
    """
    Bin-integrated density of the intrinsic bar (two uniforms) on the projection grid, renormalized by the probability covered by the grid.

    Args:
        coordinate: Bin centres.
        dt: Bin width.
        mu: Centre.
        a: First half-width.
        b: Second half-width.

    Returns:
        (density, coverage).
    """
    t = np.asarray(coordinate, float); dt = float(dt)
    if t.ndim != 1 or len(t) < 3 or not np.isfinite(t).all() or not np.isfinite(dt) or dt <= 0 \
            or not np.allclose(np.diff(t), dt, rtol=1e-8, atol=1e-12):
        raise ValueError("Griglia uniforme crescente richiesta.")
    edges = np.r_[t-dt/2, t[-1]+dt/2]
    probabilities = np.diff(_uniform_sum_cdf(edges, mu, a, b))
    if not np.isfinite(probabilities).all() or np.any(probabilities < -1e-12):
        raise ValueError("Probabilita' dei bin non valide.")
    probabilities = np.maximum(probabilities, 0.)
    coverage = float(probabilities.sum())
    if coverage <= 0:
        raise ValueError("Componente intrinseca fuori dalla griglia.")
    return probabilities/(coverage*dt), coverage


def add_intrinsic_bar_branch(result, library_module, *, min_coverage=.995):
    """
    Add the fourth CT branch: tomography of only the U(-a,a)*U(-b,b) component of the already stored fits. No new fit and no deconvolution; if a view is missing, the whole branch is NaN.

    Args:
        result: Result dict.
        library_module: Library providing `ct_inverse_radon`.
        min_coverage: Minimum probability covered by the projection grid. Default: 0.995.

    Returns:
        The same `result`, updated in place.
    """
    params = result.get("parameters", {})
    rows, statuses = [], {}
    for plane in ("x", "y"):
        data = result[plane]
        t = np.asarray(data["coordinate"], float)
        angles = np.asarray(data["angles_deg"], float)
        dt = float(data["dt"])
        if angles.ndim != 1 or len(angles) < 3 or not np.isfinite(angles).all() or np.any(np.diff(angles) <= 0):
            raise ValueError(f"Angoli CT non validi o non ordinati in {plane}.")
        data["sinogram_intrinsic"] = np.full((len(t), len(angles)), np.nan)
        data["image_intrinsic"] = np.full((len(t), len(t)), np.nan)
        data["sigma_intrinsic_mm"] = np.full(len(angles), np.nan)
        data["intrinsic_branch_available"] = False
        data["intrinsic_branch_reason"] = ""
        data["mass_intrinsic"] = None
        data["negative_fraction_intrinsic"] = None
        data["lambda_intrinsic"] = None
        failures, profiles, sigmas = [], [], []
        model = data.get("source_model", params.get(f"ct_source_model_{plane}"))
        fits = pd.DataFrame(data.get("fit_diagnostics", []))
        if model != "bar":
            failures.append("Source is not a bar: the fit does not identify a two-uniform component.")
        elif fits.empty or not {"angle_deg", "status", "mu", "a", "b"}.issubset(fits.columns):
            failures.append("Mancano i parametri mu,a,b dei fit salvati.")
        else:
            if "plane" in fits:
                fits = fits.loc[fits.plane.eq(plane)]
            fit_angles = pd.to_numeric(fits.angle_deg, errors="coerce").to_numpy(float)
            scale = float(data.get("scale_mm", np.nan))
            for angle in angles:
                record = dict(plane=plane, angle_deg=float(angle), status="failed", message="")
                try:
                    hit = fits.loc[np.abs((fit_angles-angle+90.) % 180.-90.) < 1e-6]
                    if len(hit) != 1 or str(hit.iloc[0].status) != "ok":
                        raise ValueError("Richiesto un singolo fit riuscito per questa vista.")
                    fit = hit.iloc[0]
                    if str(fit.get("coordinate_units", "")) != "normalized t":
                        raise ValueError("Parameters not declared in 'normalized t' coordinates.")
                    mu, a, b = map(float, (fit.mu, fit.a, fit.b))
                    density, coverage = _intrinsic_bin_density(t, dt, mu, a, b)
                    a, b = sorted((a, b), reverse=True)
                    condition = float(fit.get("jacobian_condition", np.nan))
                    sigma_norm = np.sqrt((a*a+b*b)/3.)
                    record.update(mu=mu, a=a, b=b, sigma_intrinsic_normalized=sigma_norm,
                                  sigma_intrinsic_mm=sigma_norm*scale,
                                  support_width_normalized=2*(a+b),
                                  plateau_width_normalized=2*(a-b), coverage=coverage,
                                  jacobian_condition=condition,
                                  poorly_conditioned=bool(np.isfinite(condition) and condition > 1e10))
                    if coverage < min_coverage:
                        raise ValueError(f"Supporto intrinseco troncato: massa nella griglia={coverage:.6g}.")
                    profiles.append(density); sigmas.append(sigma_norm*scale)
                    record["status"] = "ok"
                except (ValueError, TypeError, KeyError) as exc:
                    record["message"] = str(exc)
                    failures.append(f"{angle:g} deg: {exc}")
                rows.append(record)
        if not failures:
            try:
                sinogram = np.column_stack(profiles)
                image, _ = library_module.ct_inverse_radon(sinogram, angles, dt, params)
                image = np.asarray(image, float)
                if image.shape != (len(t), len(t)) or not np.isfinite(image).all():
                    raise ValueError("Intrinsic reconstruction is not finite or has incompatible dimensions.")
                data.update(sinogram_intrinsic=sinogram, image_intrinsic=image,
                            sigma_intrinsic_mm=np.asarray(sigmas, float),
                            intrinsic_branch_available=True,
                            mass_intrinsic=float(image.sum()*dt*dt),
                            negative_fraction_intrinsic=float(np.maximum(-image, 0.).sum()/max(np.abs(image).sum(), 1e-300)))
            except (ValueError, TypeError, RuntimeError) as exc:
                failures.append(str(exc))
        if failures:
            data["intrinsic_branch_reason"] = " | ".join(failures)
            result.setdefault("warnings", []).append(f"{plane}: ramo intrinseco non disponibile: {data['intrinsic_branch_reason']}")
        statuses[plane] = {"available": bool(data["intrinsic_branch_available"]),
                           "reason": data["intrinsic_branch_reason"]}
    result["intrinsic_bar_diagnostics"] = pd.DataFrame(rows)
    result["intrinsic_bar_status"] = statuses
    result.setdefault("warnings", []).append(
        "Intrinsic-bar CT: parametric projections from stored per-view fits, not an independent measurement; the views are not forced to be Radon-consistent.")
    out = result.get("output_dir")
    if out:
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        result["intrinsic_bar_diagnostics"].to_csv(out/"intrinsic_bar_diagnostics.csv", index=False)
        (out/"intrinsic_bar_status.json").write_text(json.dumps(statuses, indent=2), encoding="utf-8")
        for plane in ("x", "y"):
            arrays = {k: v for k, v in result[plane].items() if isinstance(v, np.ndarray)}
            np.savez_compressed(out/f"{plane}_reconstruction.npz", **arrays)
    return result


def _branch_reason(data, stage):
    """
    Reason stored for an unavailable fit/intrinsic branch.

    Args:
        data: Per-plane result dict.
        stage: Branch name: 'before', 'after', 'fit' or 'intrinsic'.

    Returns:
        String.
    """
    prefix = BRANCH_PREFIX.get(stage)
    return data.get(f"{prefix}_reason", "") if prefix else ""


def stage_available(data, stage):
    """
    True if the branch `stage` has finite sinogram and image and was not flagged as unavailable.

    Args:
        data: Per-plane result dict.
        stage: Branch name: 'before', 'after', 'fit' or 'intrinsic'.

    Returns:
        bool.
    """
    if stage=="fit" and data.get("fit_branch_available") is False:return False
    if stage=="intrinsic" and data.get("intrinsic_branch_available") is False:return False
    return np.isfinite(np.asarray(data[f"sinogram_{stage}"])).all() and np.isfinite(np.asarray(data[f"image_{stage}"])).all()


def _check_comparison_result(result):
    """
    Check that the result has both planes and all branch arrays; raises ValueError otherwise (the UI never copies arrays between branches).

    Args:
        result: Result dict.

    Returns:
        None.
    """
    for plane in ("x","y"):
        if plane not in result:raise ValueError(f"Missing reconstruction plane: {plane}.")
        d=result[plane]
        required=["coordinate","angles_deg","dt"]+[f"{field}_{stage}" for stage,_ in STAGES for field in ("sinogram","image")]
        missing=[key for key in required if key not in d]
        if missing:raise ValueError(f"Plane {plane}: missing three-branch arrays {missing}. "
            "Update MyLib.run_CT and _tomography to the three-branch version. "
            "The UI will not copy physical-correction arrays into the fitted-Gaussian branch.")
        if d.get("method","tomography")!="tomography":raise ValueError("A Gaussian-moment result is not CT.")
        t=np.asarray(d["coordinate"],float);a=np.asarray(d["angles_deg"],float);step=float(d["dt"])
        if t.ndim!=1 or a.ndim!=1 or len(t)<3 or len(a)<3 or not np.isfinite(t).all() or not np.isfinite(a).all():
            raise ValueError(f"Plane {plane}: invalid coordinates or angles.")
        if step<=0 or not np.isfinite(step) or not np.allclose(np.diff(t),step):raise ValueError("Invalid CT grid step.")
        for stage,_ in STAGES:
            sino=np.asarray(d[f"sinogram_{stage}"]);image=np.asarray(d[f"image_{stage}"])
            if sino.shape!=(len(t),len(a)) or image.shape!=(len(t),len(t)):
                raise ValueError(f"Plane {plane}: incompatible {stage} array dimensions.")
            if stage in ("before","after") and not stage_available(d,stage):raise ValueError("Measured/physical CT contains non-finite values.")
        for branch in ("fit","intrinsic"):
            if not stage_available(d,branch):
                prefix=BRANCH_PREFIX[branch]
                if d.get(f"{prefix}_available") is not False or not d.get(f"{prefix}_reason"):
                    raise ValueError(f"Plane {plane}: unavailable {branch} branch needs an explicit status and reason.")
                for key in (f"sinogram_{branch}",f"image_{branch}"):
                    if not np.isnan(np.asarray(d[key],float)).all():raise ValueError(f"Unavailable {branch} branch must use NaN arrays, not partial or substituted data.")


def _color_limits(arrays, nonnegative=False):
    """
    Common colour limits for several arrays.

    Args:
        arrays: Arrays to compare.
        nonnegative: If True the lower limit is 0. Default: False.

    Returns:
        (low, high).
    """
    finite=[np.asarray(a,float).ravel() for a in arrays]
    finite=[a[np.isfinite(a)] for a in finite];finite=[a for a in finite if a.size]
    if not finite:raise ValueError("No finite comparison values.")
    lo=0. if nonnegative else min(float(a.min()) for a in finite);hi=max(float(a.max()) for a in finite)
    return lo,hi if hi>lo else lo+max(abs(lo)*1e-6,1e-12)


def build_comparison_figures(result):
    """
    Build the paired-plane static figures (x and y), with common per-plane colour limits across the branches.

    Args:
        result: Result dict.

    Returns:
        Dict {figure name: Matplotlib Figure}.
    """
    import matplotlib.pyplot as plt
    _check_comparison_result(result);figures={}
    for field,prefix,cmap,label in (("sinogram","sinograms","magma","Projection density"),("image","reconstructions","magma","Reconstructed density")):
        limits={p:_color_limits([result[p][f"{field}_{k}"] for k in COMMON_SCALE_STAGES if stage_available(result[p],k)],field=="sinogram") for p in ("x","y")}
        for stage,_ in STAGES:
            key=f"{prefix}_{stage}";fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
            figures[key]=fig;fig.suptitle(STATIC_FIGURE_TITLES[key],fontsize=14)
            for ax,p in zip(axes,("x","y")):
                d=result[p];ax.set_title("Horizontal plane" if p=="x" else "Vertical plane")
                if not stage_available(d,stage):
                    ax.set_axis_off();ax.text(.5,.55,f"{BRANCH_NAME.get(stage,stage)} branch unavailable",ha="center",transform=ax.transAxes)
                    import textwrap
                    ax.text(.5,.35,textwrap.fill(_branch_reason(d,stage),64),ha="center",va="center",transform=ax.transAxes,fontsize=9)
                    continue
                if field == "image":
                    # Individual scale of the CT reconstruction.
                    lo, hi = _color_limits(
                        [d[f"image_{stage}"]]
                    )
                elif stage == "intrinsic":
                    lo, hi = _color_limits([d[f"sinogram_{stage}"]], True)
                else:
                    # Sinograms: keep the original common scale.
                    lo, hi = limits[p]
                if field=="sinogram":
                    image=ax.pcolormesh(d["angles_deg"],d["coordinate"],d[f"sinogram_{stage}"],shading="nearest",cmap=cmap,vmin=lo,vmax=hi)
                    ax.set(xlabel="Effective projection angle [deg]",ylabel="Normalized projection coordinate t")
                else:
                    t=np.asarray(d["coordinate"]);dt=float(d["dt"])
                    image=ax.imshow(d[f"image_{stage}"],origin="lower",extent=[t[0]-dt/2,t[-1]+dt/2]*2,cmap=cmap,vmin=lo,vmax=hi)
                    ax.set(xlabel=f"Normalized u_{p}",ylabel=f"Normalized v_{p}")
                fig.colorbar(image,ax=ax,label=label)
    return figures


def build_interactive_comparison(result):
    """
    Build the interactive 3D comparison of the CT surfaces of the four branches.

    Args:
        result: Result dict.

    Returns:
        Plotly Figure.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    _check_comparison_result(result)
    titles=[f"{p.upper()}: {label}" for _,label in STAGES for p in ("x","y")]
    fig=make_subplots(rows=len(STAGES),cols=2,specs=[[{"type":"surface"},{"type":"surface"}] for _ in STAGES],subplot_titles=titles,vertical_spacing=.07)
    for col,p in enumerate(("x","y"),1):
        d=result[p];n=len(d["coordinate"]);idx=np.unique(np.linspace(0,n-1,min(n,128),dtype=int));t=np.asarray(d["coordinate"])[idx]
        for row,(stage,_) in enumerate(STAGES,1):
            number=(row-1)*2+col;scene="scene" if number==1 else f"scene{number}"
            if stage_available(d, stage):
                image = np.asarray(
                    d[f"image_{stage}"],
                    dtype=float,
                )


                lo, hi = _color_limits([image])


                fig.add_trace(
                    go.Surface(
                        x=t,
                        y=t,
                        z=image[np.ix_(idx, idx)],
                        colorscale="Viridis",
                        cmin=lo,
                        cmax=hi,
                        showscale=False,
                    ),
                    row=row,
                    col=col,
                )


                fig.update_layout(
                    **{
                        scene: dict(
                            xaxis_title=f"Normalized u_{p}",
                            yaxis_title=f"Normalized v_{p}",
                            zaxis_title="Density",
                            zaxis=dict(range=[lo, hi]),
                            aspectmode="manual",
                            aspectratio=dict(x=1, y=1, z=.7),
                        )
                    }
                )


            else:
                fig.add_annotation(
                    text=(
                        f"{p.upper()}: {BRANCH_NAME.get(stage,stage)} branch unavailable"
                        "<br>See diagnostics"
                    ),
                    xref="paper",
                    yref="paper",
                    x=.22 if col == 1 else .78,
                    y=1-(row-.5)/len(STAGES),
                    showarrow=False,
                )
    fig.update_layout(height=1900,title="CT density: measured / configured scattering / fitted Gaussian / intrinsic fitted bar")
    return fig


def _add_fit_diagnostics(result):
    """
    Add the fit diagnostics (sigma comparison tables) to the result if missing.

    Args:
        result: Result dict.

    Returns:
        None (updates `result`).
    """
    if not isinstance(result.get("fit_diagnostics"),pd.DataFrame):
        result["fit_diagnostics"]=pd.DataFrame([dict(row,plane=p) for p in ("x","y") for row in result[p].get("fit_diagnostics",[])])


def run_analysis_CT(folder, runs, params, library_module, progress_callback=None):
    """
    Run the CT analysis for one scoring surface (normalize and validate parameters, call `run_CT`, add the intrinsic-bar branch, build static figures and the 3D comparison), capturing stdout/stderr. It never raises.

    Args:
        folder: Simulation folder.
        runs: Run manifest DataFrame (columns `file`, `phase_x_deg`, `phase_y_deg`).
        params: CT parameter dict.
        library_module: Library module providing `run_CT`.
        progress_callback: Optional function called with a progress dict. Default: None.

    Returns:
        Dict with `success`, `result`, `images`, `surface_3d`, `stdout`, `stderr`, `elapsed_seconds` (and `traceback`).
    """
    stdout,stderr=io.StringIO(),io.StringIO();started=time.perf_counter();figures={}
    try:
        p=normalize_parameters(params);errors=validate_inputs_CT(folder,runs,p,library_module)
        if errors:raise ValueError("\n".join(errors))
        p["scatterer_table"]=library_module.ct_scatterer_records(prepare_scatterer_table(p["scatterer_table"]))
        with redirect_stdout(stdout),redirect_stderr(stderr):
            result=library_module.run_CT(folder,runs,p,progress_callback=progress_callback,library_module=library_module)
            result.setdefault("parameters",p)
            add_intrinsic_bar_branch(result,library_module)
            _check_comparison_result(result);_add_fit_diagnostics(result)
            result["parameters"]=p;result["scatterer_table"]=library_module.ct_validate_scatterer_table(p["scatterer_table"])
            warnings=result.setdefault("warnings",[])
            if p["ct_gaussian_phase_from_x"]:
                warnings.append("The existing shared-horizontal Gaussian phase assignment is enabled. Assigned vertical angles are not proof of independent measured vertical rotations.")
            for plane in ("x","y"):
                if not stage_available(result[plane],"fit"):
                    warnings.append(f"{plane}: {result[plane]['fit_branch_reason']}")
                if not stage_available(result[plane],"intrinsic"):
                    warnings.append(f"{plane}: intrinsic branch - {result[plane]['intrinsic_branch_reason']}")
            out=Path(result["output_dir"]);out.mkdir(parents=True,exist_ok=True)
            result["scatterer_table"].to_csv(out/"scatterer_table_used.csv",index=False)
            result["fit_diagnostics"].to_csv(out/"fit_diagnostics.csv",index=False)
            figures=build_comparison_figures(result);images={}
            sigma_phase_table, sigma_phase_figure = library_module.ct_plot_sigma_vs_phase(result)
            result["sigma_phase_table"] = sigma_phase_table
            sigma_phase_table.to_csv(out / "sigma_vs_phase.csv", index=False)
            figures["sigma_vs_phase"] = sigma_phase_figure
            sigma_phase_figure.savefig(out / "sigma_vs_phase.png", dpi=200, bbox_inches="tight")
            sigma_phase_figure.savefig(out / "sigma_vs_phase.pdf", bbox_inches="tight")
            for name,figure in figures.items():
                buffer=io.BytesIO();figure.savefig(buffer,format="png",dpi=140);images[name]=buffer.getvalue()
            surface=build_interactive_comparison(result)
        return dict(success=True,result=result,images=images,surface_3d=surface,stdout=stdout.getvalue(),stderr=stderr.getvalue(),traceback="",elapsed_seconds=time.perf_counter()-started)
    except Exception:
        return dict(success=False,result=None,images={},surface_3d=None,stdout=stdout.getvalue(),stderr=stderr.getvalue(),traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-started)
    finally:
        import matplotlib.pyplot as plt
        for figure in figures.values():plt.close(figure)


def build_summary_metrics_CT(result):
    """
    Summary table per plane and branch: availability, kernel sigmas, lambda, image mass and negative fraction.

    Args:
        result: Result dict.

    Returns:
        DataFrame.
    """
    rows=[]
    for p in ("x","y"):
        d=result[p]
        for stage,label in STAGES:
            available=stage_available(d,stage)
            if stage=="after":sigmas=np.atleast_1d(d.get("sigma_scattering_mm",np.nan)).astype(float)
            elif stage=="fit":sigmas=np.atleast_1d(d.get("sigma_fit_mm",np.nan)).astype(float)
            else:sigmas=np.array([np.nan])  # intrinsic branch: no kernel
            sigmas=sigmas[np.isfinite(sigmas)]
            image=np.asarray(d[f"image_{stage}"])
            mass=float(image.sum()*d["dt"]**2) if available else np.nan
            negative=float(np.maximum(-image,0).sum()/max(np.abs(image).sum(),1e-300)) if available else np.nan
            lam=(d.get("lambda_after",d.get("lambda")) if stage=="after" else d.get("lambda_fit") if stage=="fit" else None)
            rows.append({"Plane":p,"Branch":label,"Available":bool(available),
                "Source model":d.get("source_model",result.get("parameters",{}).get(f"ct_source_model_{p}","")),
                "Grid samples":len(d["coordinate"]),"Grid step":d["dt"],"Views":len(d["angles_deg"]),
                "Lambda":lam,"Kernel sigma min [mm]":float(sigmas.min()) if sigmas.size else np.nan,
                "Kernel sigma max [mm]":float(sigmas.max()) if sigmas.size else np.nan,
                "Mass":mass,"Negative fraction":negative,"Maximum angular gap [deg]":d.get("max_gap_deg"),
                "Intrinsic bar sigma min [mm]":float(np.nanmin(d["sigma_intrinsic_mm"])) if stage=="intrinsic" and available else np.nan,
                "Intrinsic bar sigma max [mm]":float(np.nanmax(d["sigma_intrinsic_mm"])) if stage=="intrinsic" and available else np.nan,
                "Unavailable reason":_branch_reason(d,stage) if not available else ""})
    return pd.DataFrame(rows)


def build_CT_export(result):
    """
    Write all results (arrays, tables, parameters, diagnostics) of one surface to a ZIP.

    Args:
        result: Result dict.

    Returns:
        Bytes of the ZIP.
    """
    _check_comparison_result(result)
    _add_fit_diagnostics(result)


    sigma_keys = (
        "scattering_sigma_comparison",
        "scattering_sigma_summary",
    )
    if not all(isinstance(result.get(key), pd.DataFrame) for key in sigma_keys):
        table, summary, _ = MyLib.build_scattering_sigma_comparison(
            result,
            make_figure=False,
        )
        result["scattering_sigma_comparison"] = table
        result["scattering_sigma_summary"] = summary


    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer,"w",zipfile.ZIP_DEFLATED) as archive:
        for key in (
            "diagnostics",
            "view_diagnostics",
            "lambda_history",
            "fit_diagnostics",
            "runs",
            "scattering_sigma_comparison",
            "scattering_sigma_summary",
            "sigma_phase_table",
            "intrinsic_bar_diagnostics",
        ):
            value = result.get(
                key,
                pd.DataFrame(),
            )


            if not isinstance(value, pd.DataFrame):
                value = pd.DataFrame(value)


            archive.writestr(
                key + ".csv",
                value.to_csv(index=False),
            )
        archive.writestr("summary.csv",build_summary_metrics_CT(result).to_csv(index=False))
        archive.writestr("warnings.txt","\n".join(result.get("warnings",[])))
        archive.writestr("parameters_used.json",json.dumps(result["parameters"],indent=2,default=str))
        archive.writestr("branch_status.json",json.dumps({p:{"fit_branch_available":bool(stage_available(result[p],"fit")),
            "fit_branch_reason":result[p].get("fit_branch_reason",""),
            "intrinsic_branch_available":bool(stage_available(result[p],"intrinsic")),
            "intrinsic_branch_reason":result[p].get("intrinsic_branch_reason","")} for p in ("x","y")},indent=2))
        if "scatterer_table" in result:archive.writestr("scatterer_table_used.csv",result["scatterer_table"].to_csv(index=False))
        for p in ("x","y"):
            arrays={key:value for key,value in result[p].items() if isinstance(value,np.ndarray)}
            data=io.BytesIO();np.savez_compressed(data,**arrays);archive.writestr(p+"_reconstruction.npz",data.getvalue())
    return buffer.getvalue()


def get_default_scatterer_records(
    particle_type,
    energy_level,
):
    """
    Default scatterer table for a species and energy level, validated and returned as records.

    Args:
        particle_type: 'proton' or 'carbon ion'.
        energy_level: 'minimum' or 'maximum'.

    Returns:
        List of dicts.
    """
    table = MyLib.default_scatterer_table(
        particle_type=particle_type,
        energy_level=energy_level,
    )


    validated = (
        MyLib.ct_validate_scatterer_table(
            prepare_scatterer_table(table)
        )
    )


    return MyLib.ct_scatterer_records(
        validated
    )


def run_analysis_surfaces(folder, runs, params, library_module, progress_callback=None):
    """
    Run `run_analysis_CT` once per scoring surface, sequentially (files are reread for each surface; selections are recomputed locally).

    Args:
        folder: Simulation folder.
        runs: Run manifest DataFrame (columns `file`, `phase_x_deg`, `phase_y_deg`).
        params: CT parameter dict with `ct_surfaces_mm`.
        library_module: Library module.
        progress_callback: Optional function called with a progress dict. Default: None.

    Returns:
        Dict with `multi_surface`, `surfaces`, `success`, `elapsed_seconds`.
    """
    started=time.perf_counter()
    requested=params.get("ct_surfaces_mm",[params["ct_z_mm"]])
    surfaces=[float(v) for v in requested]
    if not surfaces or not np.isfinite(surfaces).all() or len(set(surfaces))!=len(surfaces):
        raise ValueError("Specify unique finite scoring surfaces [mm].")
    # A fixed custom transfer would be wrong at different z unless explicitly supplied per plane.
    if len(surfaces)>1 and any(params.get(k) is not None for k in ("ct_transfer_x","ct_transfer_y","ct_ab_x","ct_ab_y")):
        raise ValueError("Multi-surface mode requires default drift geometry. Custom transfer/ct_ab needs one value per surface.")
    base=Path(params["ct_output_dir"]).expanduser().resolve()
    items=[]
    for index,z in enumerate(surfaces):
        p=copy.deepcopy(params);p["ct_z_mm"]=z
        token=format(z,'.12g').replace('-','m').replace('+','p').replace('.','d')
        p["ct_output_dir"]=str(base/f"surface_{index+1:02d}_z_{token}_mm")
        def notify(payload, i=index, zz=z):
            if progress_callback is not None:
                fraction=float(payload.get("current",0))/max(float(payload.get("total",1)),1.)
                progress_callback(dict(current=i+min(max(fraction,0.),1.),total=len(surfaces),
                    status=f"Surface {i+1}/{len(surfaces)}, z={zz:g} mm: "+str(payload.get("status",""))))
        value=run_analysis_CT(folder,runs,p,library_module,notify)
        items.append(dict(z_mm=z,output=value))
    return dict(multi_surface=True,surfaces=items,success=all(v["output"]["success"] for v in items),
                elapsed_seconds=time.perf_counter()-started,output_dir=str(base))


def build_CT_surfaces_export(batch):
    """
    Write the results of all scoring surfaces to one ZIP.

    Args:
        batch: Batch result dict.

    Returns:
        Bytes of the ZIP.
    """
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,"w",zipfile.ZIP_DEFLATED) as archive:
        summary=[]
        for index,item in enumerate(batch["surfaces"]):
            z=item["z_mm"];out=item["output"];prefix=f"surface_{index+1:02d}_z_{z:g}_mm/"
            summary.append(dict(z_mm=z,success=out["success"],elapsed_seconds=out["elapsed_seconds"]))
            archive.writestr(prefix+"stdout.txt",out.get("stdout",""))
            archive.writestr(prefix+"stderr.txt",out.get("stderr",""))
            if not out["success"]:
                archive.writestr(prefix+"traceback.txt",out.get("traceback",""));continue
            content=build_CT_export(out["result"])
            with zipfile.ZipFile(io.BytesIO(content)) as source:
                for name in source.namelist():archive.writestr(prefix+name,source.read(name))
            for name,image in out.get("images",{}).items():archive.writestr(prefix+name+".png",image)
            if out.get("surface_3d") is not None:
                archive.writestr(prefix+"CT_interactive.html",out["surface_3d"].to_html(include_plotlyjs=True,full_html=True))
        archive.writestr("surfaces_status.csv",pd.DataFrame(summary).to_csv(index=False))
    return buffer.getvalue()



