"""libreriaberetta - unified analysis library.

Every analysis function used by the Streamlit front-ends lives here:
  * parallel beam            (streamlit_main.py)             -> run_whole
  * matched beam / simulations (streamlit_main_simulations.py) -> run_whole_simulations
  * CT / bar of charge       (streamlit_main_CT.py)          -> run_CT and the ct_* helpers
  * generic helpers: histogram fits, Wiener deconvolution, Twiss tools, scatterer tables;
  * scoring surfaces and the materials between them: any number N >= 1 of surfaces with N named contributions
    (section 0b: `normalize_surface_setup`, `compute_contribution_stats`).

"""

########################################
# 0. Import of the necessary libraries and constants
########################################
from __future__ import annotations
import importlib
import json
import pandas as pd
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from scipy.stats import norm
from scipy.stats import gaussian_kde
from scipy import stats
from scipy.fft import fft
from scipy.fft import ifft
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from landaupy import langauss
from IPython.display import display
import io
from scipy.optimize import curve_fit
from scipy.optimize import OptimizeWarning
import warnings
from scipy.signal import fftconvolve
from scipy.optimize import least_squares
import plotly.graph_objects as go
from skimage import measure
from scipy.stats import t
import matplotlib.colors as mcolors
from scipy.special import ndtr
import gzip
from pathlib import Path
from numpy.polynomial.legendre import leggauss
from scipy.special import xlogy
import numpy as _ct_np
from scipy.fft import rfft
from scipy.fft import irfft
from scipy.fft import rfftfreq
from scipy.fft import next_fast_len
from skimage.transform import iradon
import copy
import math
import tempfile
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
import logging
from pathlib import Path


constant_parameters = None

SCATTERER_COLUMNS = [
    "component", "name", "kind", "z_mm", "z_start_mm", "z_end_mm", "sigma_xp", "sigma_yp"
]

SCATTERER_COLUMNS = ["component", "name", "kind", "z_mm", "z_start_mm", "z_end_mm", "sigma_xp", "sigma_yp"]

BEAM_PRESETS = {
    "carbon ion": {
        "minimum": {
            "case": "C030", "kinetic_energy": 1382.76,
            "sigma_window": [1.479722, 1.450183986],
            "sigma_nozzle": [2.055327313, 2.00752212],
            "sigma_air_before": [0.01593306, 0.01592528],
            "sigma_air_after": [0.01593306, 0.01592528],
        },
        "maximum": {
            "case": "C270", "kinetic_energy": 4786.08,
            "sigma_window": [0.4678828316730354, 0.4672744701292667],
            "sigma_nozzle": [0.6441817047498712, 0.6419608591267358],
            "sigma_air_before": [0.0159645, 0.01595263],
            "sigma_air_after": [0.0159645, 0.01595263],
        },
    },
    "proton": {
        "minimum": {
            "case": "P030", "kinetic_energy": 62.73,
            "sigma_window": [4.812050064, 4.812131544],
            "sigma_nozzle": [6.940387595, 6.952489547],
            "sigma_air_before": [0.17369062, 0.17377154],
            "sigma_air_after": [0.17369062, 0.17377154],
        },
        "maximum": {
            "case": "P320", "kinetic_energy": 228.57,
            "sigma_window": [1.354664158, 1.355692539],
            "sigma_nozzle": [1.914622214, 1.912862087],
            "sigma_air_before": [0.04632665, 0.04624164],
            "sigma_air_after": [0.04632665, 0.04624164],
        },
    },
}

LOG = logging.getLogger("scatterers_only")
BASE_LIBRARY_MODULE = "analysis_library"
TABLE_COLUMNS = [
    "Scatterers",
    "Contribution in x' [mrad]",
    "Contribution in y' [mrad]",
    "Contribution in theta [mrad]",
    "Contribution in energy (Landau - MPV) [MeV]",
    "Contribution in energy (Bethe--Bloch - mean value) [MeV]",
    "Equivalent x (MCS) in x' [mm]",
    "Equivalent x (MCS) in y' [mm]",
    "Equivalent x (MCS) in theta [mm]",
    "Equivalent x (Landau) in energy [mm]",
    "Equivalent x (Bethe) in energy [mm]",
]

########################################
# 0b. Scoring surfaces and contributions (generalized)
########################################
# A configuration has N >= 1 scoring surfaces (positions in cm, strictly increasing, in beam order) and N
# *contributions*: contribution k (1-based) is the material crossed by the beam between surface k-1 and
# surface k (contribution 1: between the beam start and surface 1). Every contribution has
#   * a name (default: "Material before surface 1", "Material between surface 1 and 2", ...),
#   * a source run, "vacuum" (default) or "air": the run from which its scattering is measured
#     (solid components such as a window or a nozzle: "vacuum"; air-only layers: "air"),
#   * an optional air length [mm], used only for the check in mrad/sqrt(mm) of the air contributions.

VALID_SOURCES = ("vacuum", "air")

# Air lengths [mm] and names of the original four-surface configuration (window, nozzle, 60 cm and 100 cm of air).
LEGACY_AIR_LENGTHS_MM = {
    (0, 0): 133, (1, 1): 160, (0, 1): 293, (2, 2): 600, (1, 2): 760,
    (0, 2): 893, (3, 3): 1000, (2, 3): 1600, (1, 3): 1760, (0, 3): 1893,
}
LEGACY_CONTRIBUTION_NAMES = ["Vacuum window", "Nozzle", "60 cm of air", "100 cm of air"]
LEGACY_CONTRIBUTION_SOURCES = ["vacuum", "vacuum", "air", "air"]
LEGACY_AIR_LENGTHS_BY_CONTRIBUTION_MM = [133, 160, 600, 1000]


def default_contribution_name(k):
    """
    Default name of contribution `k` (1-based): 'Material before surface 1' for k=1, otherwise 'Material between surface {k-1} and {k}'.

    Args:
        k: Contribution index, starting from 1.

    Returns:
        String. Raises ValueError if k < 1.
    """
    if k < 1:
        raise ValueError("The contribution index starts from 1.")
    if k == 1:
        return "Material before surface 1"
    return f"Material between surface {k - 1} and {k}"


def _is_missing(value):
    """
    True for None, NaN and empty or blank strings.

    Args:
        value: Any value.

    Returns:
        Boolean.
    """
    return value is None or (isinstance(value, float) and math.isnan(value)) or (isinstance(value, str) and not value.strip())


def _pad_to_length(values, n, what):
    """
    List of exactly `n` entries: the given values completed with None.

    Args:
        values: Sequence or None.
        n: Number of entries.
        what: Name used in the error message.

    Returns:
        List. Raises ValueError if there are more than `n` values.
    """
    if values is None:
        return [None] * n
    values = list(values)
    if len(values) > n:
        raise ValueError(f"{what}: {len(values)} values given for {n} contributions.")
    return values + [None] * (n - len(values))


def ripple_contribution_from_flag(ripple_filters):
    """
    Convert the ripple-filter setting to the 1-based index of the contribution that contains the filters.

    Args:
        ripple_filters: False/None for no ripple filters; True for the second contribution (the original configuration); an integer k >= 1 for contribution k.

    Returns:
        Integer index (1-based) or None.
    """
    if ripple_filters is None:
        return None
    if isinstance(ripple_filters, (bool, np.bool_)):
        return 2 if bool(ripple_filters) else None
    value = int(ripple_filters)
    return value if value >= 1 else None


def normalize_surface_setup(parameters):
    """
    Read and validate the surface/contribution settings of a parameter dict.

    Args:
        parameters: Dict with `positions_scoring` (N >= 1 positions [cm], strictly increasing, required) and the optional keys `contribution_names` (missing or empty entries get the default name), `contribution_sources` ('vacuum' or 'air'; missing entries are 'vacuum'), `air_lengths_mm` (air length [mm] of each contribution, None if unknown), `contribution_kinds` ('point' for a thin scatterer or 'distributed' for an extended one, one per contribution), `contribution_centers_cm` (position of the centroid of each contribution [cm]), `contribution_lengths_mm` (extent [mm] of the distributed contributions, centred on the centroid), `ripple_filters` (True if the ripple filters are in the beam line) and `ripple_filter_contribution` (1-based index of the contribution that contains them; default 2 if there are at least two contributions, otherwise 1).

    Returns:
        Dict with n_surfaces, positions_cm, names, sources, air_lengths_mm, kinds ('point' / 'distributed' / None), centers_cm, lengths_mm, geometry_ok (True if every contribution has kind, centre and, if distributed, length), ripple_filters, ripple_contribution (1-based or None) and surface_labels. Raises KeyError/ValueError for invalid input.
    """
    if "positions_scoring" not in parameters:
        raise KeyError("Missing 'positions_scoring'.")
    positions = np.asarray(list(parameters["positions_scoring"]), dtype=float)
    if positions.ndim != 1 or positions.size < 1:
        raise ValueError("At least one scoring surface is required.")
    if not np.isfinite(positions).all():
        raise ValueError("The scoring-surface positions must be finite numbers.")
    if positions.size > 1 and not (np.diff(positions) > 0).all():
        raise ValueError("The scoring surfaces must be distinct and in strictly increasing order along the beam.")
    n = int(positions.size)

    raw_names = _pad_to_length(parameters.get("contribution_names"), n, "contribution_names")
    names = [default_contribution_name(k + 1) if _is_missing(raw) else str(raw).strip()
             for k, raw in enumerate(raw_names)]
    if len(set(names)) != len(names):
        raise ValueError("The contribution names must be all different.")

    sources = []
    for raw in _pad_to_length(parameters.get("contribution_sources"), n, "contribution_sources"):
        value = "vacuum" if _is_missing(raw) else str(raw).strip().lower()
        if value not in VALID_SOURCES:
            raise ValueError(f"Unknown contribution source {raw!r}: use 'vacuum' or 'air'.")
        sources.append(value)

    lengths = []
    for raw in _pad_to_length(parameters.get("air_lengths_mm"), n, "air_lengths_mm"):
        if _is_missing(raw):
            lengths.append(None)
            continue
        value = float(raw)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("The air lengths must be positive finite numbers.")
        lengths.append(value)

    kinds = []
    for raw in _pad_to_length(parameters.get("contribution_kinds"), n, "contribution_kinds"):
        if _is_missing(raw):
            kinds.append(None)
            continue
        value = str(raw).strip().lower()
        if value not in VALID_KINDS:
            raise ValueError(f"Unknown contribution kind {raw!r}: use 'point' or 'distributed'.")
        kinds.append(value)

    centers = []
    for raw in _pad_to_length(parameters.get("contribution_centers_cm"), n, "contribution_centers_cm"):
        if _is_missing(raw):
            centers.append(None)
            continue
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("The centres of the contributions must be finite numbers.")
        centers.append(value)

    extents = []
    for raw in _pad_to_length(parameters.get("contribution_lengths_mm"), n, "contribution_lengths_mm"):
        if _is_missing(raw):
            extents.append(None)
            continue
        value = float(raw)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("The lengths of the distributed contributions must be positive finite numbers.")
        extents.append(value)

    geometry_ok = all(
        kinds[k] is not None and centers[k] is not None and (kinds[k] == "point" or extents[k] is not None)
        for k in range(n)
    )

    ripple = bool(parameters.get("ripple_filters", False))
    ripple_contribution = None
    if ripple:
        ripple_contribution = parameters.get("ripple_filter_contribution")
        ripple_contribution = (2 if n >= 2 else 1) if _is_missing(ripple_contribution) else int(ripple_contribution)
        if not 1 <= ripple_contribution <= n:
            raise ValueError(f"ripple_filter_contribution must be between 1 and {n}.")

    return {
        "n_surfaces": n,
        "positions_cm": positions.tolist(),
        "names": names,
        "sources": sources,
        "air_lengths_mm": lengths,
        "kinds": kinds,
        "centers_cm": centers,
        "lengths_mm": extents,
        "geometry_ok": geometry_ok,
        "ripple_filters": ripple,
        "ripple_contribution": ripple_contribution,
        "surface_labels": [f"Surface {k + 1} ({positions[k]:g} cm)" for k in range(n)],
    }


VALID_KINDS = ("point", "distributed")

# Geometry of the original four contributions (window, nozzle, 60 cm and 100 cm of air) for the default surfaces
# -96, -60, 0 and 100 cm: kind, centroid [cm] and extent [mm] (empty for a point).
LEGACY_CONTRIBUTION_KINDS = ["point", "distributed", "distributed", "distributed"]
LEGACY_CONTRIBUTION_CENTERS_CM = [-109.3, -81.55, -30.0, 50.0]
LEGACY_CONTRIBUTION_LENGTHS_MM = [None, 220.0, 600.0, 1000.0]


def contribution_geometry_problems(setup, tolerance_cm=1e-6):
    """
    Check that the geometry of every contribution is complete and consistent with the scoring surfaces: contribution k (the material between surface k-1 and surface k) must lie between those two surfaces (contribution 1: before surface 1).

    Args:
        setup: Dict from `normalize_surface_setup`.
        tolerance_cm: Tolerance [cm] on the limits. Default: 1e-6.

    Returns:
        List of messages (empty if the geometry is complete and consistent).
    """
    problems = []
    positions = setup["positions_cm"]
    for k in range(setup["n_surfaces"]):
        kind, center, extent = setup["kinds"][k], setup["centers_cm"][k], setup["lengths_mm"][k]
        label = f"Contribution {k + 1} ({setup['names'][k]})"
        if kind is None or center is None:
            problems.append(f"{label}: kind and centroid are required.")
            continue
        if kind == "distributed" and extent is None:
            problems.append(f"{label}: a distributed contribution needs its length [mm].")
            continue
        half_cm = 0.0 if kind == "point" else extent / 20.0
        low = positions[k - 1] if k >= 1 else -math.inf
        high = positions[k]
        if center - half_cm < low - tolerance_cm or center + half_cm > high + tolerance_cm:
            lower = f"surface {k} ({low:g} cm)" if k >= 1 else "the beam start"
            problems.append(f"{label}: it must lie between {lower} and surface {k + 1} ({high:g} cm); "
                            f"it goes from {center - half_cm:g} to {center + half_cm:g} cm.")
    return problems


def build_contribution_model(setup, contribution_stats, plane, sources):
    """
    Thin scatterers and distributed segments of the contributions measured in the given runs, from their geometry and from the angular sigma measured in the data.

    Args:
        setup: Dict from `normalize_surface_setup` (with complete geometry).
        contribution_stats: Output of `compute_contribution_stats`.
        plane: 'xp' or 'yp'.
        sources: Sources to include, a subset of ('vacuum', 'air').

    Returns:
        (z_kicks [mm], sigma_kicks [mrad], segments [(z_start, z_end, sigma per sqrt(mm))] or None, indices of the contributions used).
    """
    kicks, segments, used = [], [], []
    for k in range(setup["n_surfaces"]):
        if setup["sources"][k] not in sources:
            continue
        sigma = float(contribution_stats[plane]["contributions"][k]["angle_variation_std"])
        center_mm = 10.0 * setup["centers_cm"][k]
        if setup["kinds"][k] == "point":
            kicks.append((center_mm, sigma))
        else:
            half = 0.5 * float(setup["lengths_mm"][k])
            segments.append(build_distributed_segment_from_total_sigma(center_mm - half, center_mm + half, sigma))
        used.append(k)
    kicks.sort()
    z_kicks = np.array([item[0] for item in kicks], dtype=float)
    sigma_kicks = np.array([item[1] for item in kicks], dtype=float)
    return z_kicks, sigma_kicks, (segments or None), used


def run_analysis_general(results_masked_vacuum, results_masked_air, setup, contribution_stats, xbin, z0,
                         sigma_0_angle, sigma_0_space, sigma_0_theta, covariance0_x, covariance0_y,
                         profile_pdf_store_vacuum=None, profile_pdf_store_air=None):
    """
    Direct and inverse methods (sum of squares, convolution, state space, difference of squares, deconvolution, inverse state space) of the vacuum-versus-air analysis for any number of scoring surfaces. The model is built from the contributions: each one is a thin scatterer ('point') or an extended one ('distributed') placed at its centroid, with the angular sigma measured in the data. The vacuum run is modelled with the contributions measured in the vacuum run, the air run with all of them.

    Args:
        results_masked_vacuum: Per-surface results of the vacuum run (sigma_xp, sigma_yp, sigma_x, sigma_y, sigma_theta).
        results_masked_air: The same for the air run.
        setup: Dict from `normalize_surface_setup` (with complete and consistent geometry).
        contribution_stats: Output of `compute_contribution_stats`.
        xbin: Uniform spatial grid [mm].
        z0: Position [mm] of the source plane.
        sigma_0_angle: Initial angular sigma [mrad].
        sigma_0_space: Initial spatial sigma [mm].
        sigma_0_theta: Initial theta sigma [mrad].
        covariance0_x: Initial position-angle covariance in x [mm*mrad].
        covariance0_y: Initial position-angle covariance in y [mm*mrad].
        profile_pdf_store_vacuum: Optional dict filled with the deconvolved profiles of the vacuum run. Default: None.
        profile_pdf_store_air: Optional dict filled with the deconvolved profiles of the air run. Default: None.

    Returns:
        Dict with the tables `scatterers_comparison`, `direct_methods_comparison`, `inverse_methods_comparison` (vacuum), `direct_methods_comparison_withair`, `direct_methods_comparison_withair_angle`, `inverse_methods_comparison_withair` (air), `sigma_scatter_attr_withair` and the measured sigmas (`sigma_meas_<xp|yp|x|y|theta>_<vacuum|air>`, source first).
    """
    if covariance0_x is None or covariance0_y is None:
        raise ValueError("The initial covariances covariance0_x and covariance0_y are required.")
    positions_mm = 10.0 * np.asarray(setup["positions_cm"], dtype=float)
    covariance0 = {"xp": float(covariance0_x), "yp": float(covariance0_y)}

    def prepend(results):
        values = {key: np.asarray([r[key] for r in results], dtype=float)
                  for key in ("sigma_xp", "sigma_yp", "sigma_x", "sigma_y", "sigma_theta")}
        sources = {"sigma_xp": sigma_0_angle, "sigma_yp": sigma_0_angle, "sigma_x": sigma_0_space,
                   "sigma_y": sigma_0_space, "sigma_theta": sigma_0_theta}
        return {key: np.insert(values[key], 0, sources[key]) for key in values}

    measured = {"vacuum": prepend(results_masked_vacuum), "air": prepend(results_masked_air)}
    included = {"vacuum": ("vacuum",), "air": ("vacuum", "air")}
    stores = {"vacuum": profile_pdf_store_vacuum, "air": profile_pdf_store_air}
    methods, kicks_used = {}, {}
    for run in ("vacuum", "air"):
        methods[run] = {}
        for plane in ("xp", "yp"):
            z_kicks, sigma_kicks, segments, _ = build_contribution_model(setup, contribution_stats, plane, included[run])
            kicks_used[(run, plane)] = sigma_kicks
            methods[run][plane] = run_air_methods(
                z_kicks=z_kicks, sigma_kicks_angle=sigma_kicks, air_segments=segments,
                sigma_0_space=sigma_0_space, sigma_0_angle=sigma_0_angle,
                sigma_meas_angle=measured[run]["sigma_xp" if plane == "xp" else "sigma_yp"],
                sigma_meas_space=measured[run]["sigma_x" if plane == "xp" else "sigma_y"],
                xbin=xbin, z0=z0, positions_scoring_mm=positions_mm,
                deconvolution_verbose=False, covariance0=covariance0[plane],
            )
        if stores[run] is not None:
            stores[run].update({
                "xgrid_mm": np.array(xbin, dtype=float, copy=True),
                "z_cm": np.asarray(methods[run]["xp"]["Zout_deconv"], dtype=float) / 10.0,
                "pdf_deconvolved": {
                    "x": np.array(methods[run]["xp"]["pdf_deconv"], dtype=float, copy=True),
                    "y": np.array(methods[run]["yp"]["pdf_deconv"], dtype=float, copy=True),
                },
            })

    labels = [f"{z0 / 10.0:.1f} cm", *[f"{z / 10.0:.1f} cm" for z in positions_mm]]
    mv, ma = measured["vacuum"], measured["air"]
    vac = methods["vacuum"]
    direct = pd.DataFrame({
        ("", "Scoring surfaces"): labels,
        ("FROM INTEGRAL DATASET", "STD in x (mm)"): mv["sigma_x"],
        ("FROM INTEGRAL DATASET", "STD in y (mm)"): mv["sigma_y"],
        ("FROM SUM OF SQUARES", "STD in x (mm)"): vac["xp"]["space_prop"],
        ("FROM SUM OF SQUARES", "STD in y (mm)"): vac["yp"]["space_prop"],
        ("FROM CONVOLUTION", "STD in x (mm)"): vac["xp"]["space_conv"],
        ("FROM CONVOLUTION", "STD in y (mm)"): vac["yp"]["space_conv"],
        ("FROM STATE SPACE", "STD in x (mm)"): vac["xp"]["space_ss"],
        ("FROM STATE SPACE", "STD in y (mm)"): vac["yp"]["space_ss"],
    })
    direct.columns = pd.MultiIndex.from_tuples(direct.columns)
    inverse = pd.DataFrame({
        ("", "Scoring surfaces"): labels,
        ("FROM DIFFERENCE OF SQUARES", "STD in x (mm)"): vac["xp"]["space_dq"],
        ("FROM DIFFERENCE OF SQUARES", "STD in y (mm)"): vac["yp"]["space_dq"],
        ("FROM DECONVOLUTION", "STD in x (mm)"): vac["xp"]["space_deconv"],
        ("FROM DECONVOLUTION", "STD in y (mm)"): vac["yp"]["space_deconv"],
        ("FROM STATE SPACE", "STD in x (mm)"): vac["xp"]["space_ss_inv"],
        ("FROM STATE SPACE", "STD in y (mm)"): vac["yp"]["space_ss_inv"],
    })
    inverse.columns = pd.MultiIndex.from_tuples(inverse.columns)

    air = methods["air"]
    z_out = air["xp"]["Zout_prop"]
    direct_air = pd.DataFrame({
        ("IN SPACE", "", "Scoring surfaces"): z_out,
        ("IN SPACE", "FROM INTEGRAL DATASET", "STD in x (mm)"): ma["sigma_x"],
        ("IN SPACE", "FROM INTEGRAL DATASET", "STD in y (mm)"): ma["sigma_y"],
        ("IN SPACE", "FROM SUM OF SQUARES", "STD in x (mm)"): air["xp"]["space_prop"],
        ("IN SPACE", "FROM SUM OF SQUARES", "STD in y (mm)"): air["yp"]["space_prop"],
        ("IN SPACE", "FROM CONVOLUTION", "STD in x (mm)"): air["xp"]["space_conv"],
        ("IN SPACE", "FROM CONVOLUTION", "STD in y (mm)"): air["yp"]["space_conv"],
        ("IN SPACE", "FROM STATE SPACE", "STD in x (mm)"): air["xp"]["space_ss"],
        ("IN SPACE", "FROM STATE SPACE", "STD in y (mm)"): air["yp"]["space_ss"],
    })
    direct_air.columns = pd.MultiIndex.from_tuples(direct_air.columns)
    inverse_air = pd.DataFrame({
        ("IN SPACE", "", "Scoring surfaces"): z_out,
        ("IN SPACE", "FROM DIFFERENCE OF SQUARES", "STD in x (mm)"): air["xp"]["space_dq"],
        ("IN SPACE", "FROM DIFFERENCE OF SQUARES", "STD in y (mm)"): air["yp"]["space_dq"],
        ("IN SPACE", "FROM DECONVOLUTION", "STD in x (mm)"): air["xp"]["space_deconv"],
        ("IN SPACE", "FROM DECONVOLUTION", "STD in y (mm)"): air["yp"]["space_deconv"],
        ("IN SPACE", "FROM INVERSE STATE SPACE", "STD in x (mm)"): air["xp"]["space_ss_inv"],
        ("IN SPACE", "FROM INVERSE STATE SPACE", "STD in y (mm)"): air["yp"]["space_ss_inv"],
    })
    inverse_air.columns = pd.MultiIndex.from_tuples(inverse_air.columns)
    direct_air_angle = pd.DataFrame({
        ("IN ANGLE", "", "Scoring surfaces"): z_out,
        ("IN ANGLE", "FROM INTEGRAL DATASET", "STD in x' (mrad)"): ma["sigma_xp"],
        ("IN ANGLE", "FROM INTEGRAL DATASET", "STD in y' (mrad)"): ma["sigma_yp"],
        ("IN ANGLE", "FROM SUM OF SQUARES", "STD in x' (mrad)"): air["xp"]["angle_prop"],
        ("IN ANGLE", "FROM SUM OF SQUARES", "STD in y' (mrad)"): air["yp"]["angle_prop"],
        ("IN ANGLE", "FROM CONVOLUTION", "STD in x' (mrad)"): air["xp"]["angle_conv"],
        ("IN ANGLE", "FROM CONVOLUTION", "STD in y' (mrad)"): air["yp"]["angle_conv"],
    })
    direct_air_angle.columns = pd.MultiIndex.from_tuples(direct_air_angle.columns)

    rows = {("", "Scatterers"): list(setup["names"])}
    for plane, symbol in (("xp", "x'"), ("yp", "y'")):
        items = contribution_stats[plane]["contributions"]
        rows[("FROM INTEGRAL DATASET (variation of STDs)", f"In {symbol} (mrad)")] = [c["angle_std"] for c in items]
        rows[("FROM DIFFERENTIAL DATASET (STD of variations)", f"In {symbol} (mrad)")] = [c["angle_variation_std"] for c in items]
    rows[("FROM INTEGRAL DATASET (variation of STDs)", "In theta (mrad)")] = [
        c["theta_std"] for c in contribution_stats["xp"]["contributions"]]
    scatterers = pd.DataFrame(rows)
    scatterers.columns = pd.MultiIndex.from_tuples(scatterers.columns)

    result = {
        "scatterers_comparison": scatterers,
        "direct_methods_comparison": direct,
        "inverse_methods_comparison": inverse,
        "direct_methods_comparison_withair": direct_air,
        "direct_methods_comparison_withair_angle": direct_air_angle,
        "inverse_methods_comparison_withair": inverse_air,
        "sigma_scatter_attr_withair": {plane: kicks_used[("air", plane)] for plane in ("xp", "yp")},
    }
    for run in ("vacuum", "air"):
        for key, name in (("sigma_xp", "xp"), ("sigma_yp", "yp"), ("sigma_x", "x"), ("sigma_y", "y"), ("sigma_theta", "theta")):
            result[f"sigma_meas_{name}_{run}"] = measured[run][key]
    return result

def legacy_four_surface_parameters():
    """
    Names, sources and air lengths of the original configuration (window, nozzle, 60 cm of air, 100 cm of air).

    Returns:
        Dict with `contribution_names`, `contribution_sources` and `air_lengths_mm`, ready to be merged into a parameter dict.
    """
    return {
        "contribution_names": list(LEGACY_CONTRIBUTION_NAMES),
        "contribution_sources": list(LEGACY_CONTRIBUTION_SOURCES),
        "air_lengths_mm": list(LEGACY_AIR_LENGTHS_BY_CONTRIBUTION_MM),
        "contribution_kinds": list(LEGACY_CONTRIBUTION_KINDS),
        "contribution_centers_cm": list(LEGACY_CONTRIBUTION_CENTERS_CM),
        "contribution_lengths_mm": list(LEGACY_CONTRIBUTION_LENGTHS_MM),
    }


def contribution_table_rows(setup):
    """
    One dict per contribution (index, name, source, air length, bounding surfaces) for tables and the GUI.

    Args:
        setup: Dict from `normalize_surface_setup`.

    Returns:
        List of dicts.
    """
    return [{
        "index": k + 1, "name": setup["names"][k], "source": setup["sources"][k],
        "air_length_mm": setup["air_lengths_mm"][k],
        "kind": setup["kinds"][k], "center_cm": setup["centers_cm"][k], "length_mm": setup["lengths_mm"][k],
        "from_surface": k if k >= 1 else None, "to_surface": k + 1,
    } for k in range(setup["n_surfaces"])]


def indices_by_source(setup, source):
    """
    0-based indices of the contributions measured in the given run.

    Args:
        setup: Dict from `normalize_surface_setup`.
        source: 'vacuum' or 'air'.

    Returns:
        List of integers.
    """
    return [k for k, value in enumerate(setup["sources"]) if value == source]


def _diff_quadrature(values, k):
    """
    sqrt(values[k]**2 - values[k-1]**2), or values[0] for k = 0; NaN if the argument is negative.

    Args:
        values: Cumulative values along the surfaces.
        k: 0-based index.

    Returns:
        Float.
    """
    square = values[k] ** 2 - (values[k - 1] ** 2 if k >= 1 else 0.0)
    return float(np.sqrt(square)) if square >= 0 else float("nan")


def air_ranges(setup):
    """
    All contiguous ranges (a, b), 0-based and inclusive, of contributions: n*(n+1)/2 ranges.

    Args:
        setup: Dict from `normalize_surface_setup`.

    Returns:
        List of (first, last) tuples.
    """
    n = setup["n_surfaces"]
    return [(a, b) for a in range(n) for b in range(a, n)]


def air_range_label(setup, a, b):
    """
    Readable label of the range of contributions a..b.

    Args:
        setup: Dict from `normalize_surface_setup`.
        a: First contribution (0-based).
        b: Last contribution (0-based).

    Returns:
        String.
    """
    return setup["names"][a] if a == b else f"{setup['names'][a]} -> {setup['names'][b]}"


def air_range_from_cumulative(setup, a, b, vacuum_cum, air_cum):
    """
    Air-only angular scattering of the contributions a..b from the cumulative sigmas of the two runs: the quadrature difference of the air run between the ends of the range, minus the scattering of the solid contributions of the range (source 'vacuum') measured in the vacuum run.

    Args:
        setup: Dict from `normalize_surface_setup`.
        a: First contribution (0-based).
        b: Last contribution (0-based).
        vacuum_cum: Cumulative sigmas along the surfaces in the vacuum run.
        air_cum: Cumulative sigmas along the surfaces in the air run.

    Returns:
        Float [same unit as the sigmas]; NaN if the argument of the square root is negative.
    """
    vacuum_cum = np.asarray(vacuum_cum, dtype=float)
    air_cum = np.asarray(air_cum, dtype=float)
    square = air_cum[b] ** 2 - (air_cum[a - 1] ** 2 if a >= 1 else 0.0)
    for k in range(a, b + 1):
        if setup["sources"][k] == "vacuum":
            square -= vacuum_cum[k] ** 2 - (vacuum_cum[k - 1] ** 2 if k >= 1 else 0.0)
    return float(np.sqrt(square)) if square >= 0 else float("nan")


def air_range_from_variations(setup, a, b, vacuum_var, air_var):
    """
    Same as `air_range_from_cumulative`, from the sigmas of the variations between consecutive surfaces (independent contributions: the squares are added).

    Args:
        setup: Dict from `normalize_surface_setup`.
        a: First contribution (0-based).
        b: Last contribution (0-based).
        vacuum_var: Sigmas of the variations in the vacuum run, one per surface.
        air_var: Sigmas of the variations in the air run, one per surface.

    Returns:
        Float; NaN if the argument of the square root is negative.
    """
    vacuum_var = np.asarray(vacuum_var, dtype=float)
    air_var = np.asarray(air_var, dtype=float)
    square = float(np.sum(air_var[a:b + 1] ** 2))
    for k in range(a, b + 1):
        if setup["sources"][k] == "vacuum":
            square -= vacuum_var[k] ** 2
    return float(np.sqrt(square)) if square >= 0 else float("nan")


def air_range_length_mm(setup, a, b):
    """
    Air length [mm] of the range a..b (sum over its contributions).

    Args:
        setup: Dict from `normalize_surface_setup`.
        a: First contribution (0-based).
        b: Last contribution (0-based).

    Returns:
        Float, or None if the length of one contribution is unknown.
    """
    lengths = setup["air_lengths_mm"][a:b + 1]
    return None if any(length is None for length in lengths) else float(sum(lengths))


def compute_contribution_stats(dataframe_std, setup, verbose=True):
    """
    Angular contribution of every material between the scoring surfaces, for x' and y' (generalization of `compute_all_stats` to any number of surfaces).

    Args:
        dataframe_std: Table from `generate_comparison_dataframe` (one row per surface, columns such as 'STD(xp) Vacuum', 'STD(delta xp) Air', 'STD (theta) Vacuum').
        setup: Dict from `normalize_surface_setup`.
        verbose: If True, print the contributions and the air checks. Default: True.

    Returns:
        {'xp': {...}, 'yp': {...}}; each value has `contributions` (one dict per contribution with name, source, angle_std, theta_std, angle_variation_std, theta_variation_std, in mrad) and `air_ranges` (one dict per range of contributions with first, last, label, length_mm, value, value_delta in mrad, check, check_delta in mrad/sqrt(mm), None if the length is unknown).
    """
    n = setup["n_surfaces"]
    if len(dataframe_std) != n:
        raise ValueError(f"The table has {len(dataframe_std)} rows but {n} scoring surfaces are configured.")
    names, sources = setup["names"], setup["sources"]
    runs = ("Vacuum", "Air")
    result = {}
    for attr in ("xp", "yp"):
        cum = {r: np.asarray(dataframe_std[f"STD({attr}) {r}"], dtype=float) for r in runs}
        theta = {r: np.asarray(dataframe_std[f"STD (theta) {r}"], dtype=float) for r in runs}
        var = {r: np.asarray(dataframe_std[f"STD(delta {attr}) {r}"], dtype=float) for r in runs}
        var_theta = {r: np.asarray(dataframe_std[f"STD (variation theta) {r}"], dtype=float) for r in runs}
        contributions = []
        for k in range(n):
            run = "Vacuum" if sources[k] == "vacuum" else "Air"
            contributions.append({
                "name": names[k], "source": sources[k],
                "angle_std": _diff_quadrature(cum[run], k),
                "theta_std": _diff_quadrature(theta[run], k),
                "angle_variation_std": float(var[run][k]),
                "theta_variation_std": float(var_theta[run][k]),
            })
        ranges = []
        for a, b in air_ranges(setup):
            length = air_range_length_mm(setup, a, b)
            value = air_range_from_cumulative(setup, a, b, cum["Vacuum"], cum["Air"])
            value_delta = air_range_from_variations(setup, a, b, var["Vacuum"], var["Air"])
            ranges.append({
                "first": a, "last": b, "label": air_range_label(setup, a, b), "length_mm": length,
                "value": value, "value_delta": value_delta,
                "check": None if length is None else value / math.sqrt(length),
                "check_delta": None if length is None else value_delta / math.sqrt(length),
            })
        result[attr] = {"contributions": contributions, "air_ranges": ranges}
        if verbose:
            print(f"Standard deviations in {attr[0]}' [mrad]:")
            for c in contributions:
                print(f"  {c['name']} (from the {c['source']} run): from the fit {c['angle_std']:.15e}, "
                      f"from the variations {c['angle_variation_std']:.15e}")
            for r in ranges:
                if r["check"] is not None:
                    print(f"  Air check [mrad/sqrt(mm)] on {r['label']} ({r['length_mm']:g} mm): "
                          f"{r['check']:.15e} (fit), {r['check_delta']:.15e} (variations)")
    return result


def legacy_stats_angle(stats, setup):
    """
    Old-style `stats_angle` dict (window_*, nozzle_* / nozzle_ripple_*, air_133 ... air_1893) built from the new statistics, for the parts of the library not yet moved to the new structure. Only for four scoring surfaces.

    Args:
        stats: Output of `compute_contribution_stats`.
        setup: Dict from `normalize_surface_setup`.

    Returns:
        Dict {'xp': {...}, 'yp': {...}} with the old keys. Raises ValueError if the setup does not have four surfaces.
    """
    if setup["n_surfaces"] != 4:
        raise ValueError("The old stats_angle structure exists only for four scoring surfaces.")
    legacy = {}
    for attr, data in stats.items():
        window, nozzle = data["contributions"][0], data["contributions"][1]
        key = "nozzle_ripple" if setup["ripple_filters"] else "nozzle"
        out = {
            "window_angle_std": window["angle_std"], "window_theta_std": window["theta_std"],
            "window_angle_variation_std": window["angle_variation_std"],
            "window_theta_variation_std": window["theta_variation_std"],
            f"{key}_angle_std": nozzle["angle_std"], f"{key}_theta_std": nozzle["theta_std"],
            f"{key}_angle_variation_std": nozzle["angle_variation_std"],
            f"{key}_theta_variation_std": nozzle["theta_variation_std"],
        }
        for r in data["air_ranges"]:
            mm = LEGACY_AIR_LENGTHS_MM[(r["first"], r["last"])]
            out[f"air_{mm}"] = r["value"]
            out[f"air_{mm}_delta"] = r["value_delta"]
            out[f"check_{mm}"] = r["value"] / math.sqrt(mm)
            out[f"check_{mm}_delta"] = r["value_delta"] / math.sqrt(mm)
        legacy[attr] = out
    return legacy


########################################
# 1. Functions for the pre-processing
########################################

def load_data(filepath, column_names):
    """
    Read a whitespace-separated simulation output file into a DataFrame with the given column names.

    Args:
        filepath: Path of the file (quotes and spaces around the path are removed).
        column_names: Column names of the input file.

    Returns:
        DataFrame, or None if the file is missing or unreadable (the reason is printed).
    """
    path = Path(str(filepath).strip().strip('"').strip("'")).expanduser()
    if not path.is_file():
        print(f"File not found: {path}  (current folder: {Path.cwd()})")
        return None
    try:
        return pd.read_csv(path, sep=r"\s+", header=None, names=column_names)
    except Exception as exc:
        print(f"Error while reading {path}: {exc}")
        return None


def conversion(df, E_0):
  """
  Convert raw simulation columns to analysis units: direction cosines to x' / y' / theta [mrad], positions cm -> mm, energies and momenta GeV -> MeV, and add `delta energy` (energy loss with respect to E_0).

  Args:
      df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
      E_0: Reference total energy [MeV].

  Returns:
      The same DataFrame (modified in place).
  """
  df['x_prime'] = (df['cx']/df['cz'])*1e3 # milli radians
  df['y_prime'] = (df['cy']/df['cz'])*1e3 # milli radians
  df['theta'] = (np.sqrt((df['x_prime'])**2 + (df['y_prime'])**2)) # milli radians

  df.drop(columns=['cx', 'cy', 'cz'], inplace=True)

  df['x - coordinate'] = df['x - coordinate']*10 # mm
  df['y - coordinate'] = df['y - coordinate']*10 # mm

  df['total energy'] = df['total energy']*1e3 # MeV
  df['momentum'] = df['momentum']*1e3 # MeV/c

  df['delta energy'] = (- (df['total energy'] - E_0))
  
  return df


def assign_scoring_surface(df, positions, tolerance):
    """
    Assign each row to the nominal scoring surface; rows within `tolerance` of a surface are snapped to it and reported.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        positions: See the function body; the default is shown below.
        tolerance: Tolerance [cm] used to snap rows to a scoring surface.

    Returns:
        DataFrame with a `scoring_surface` column (NaN where no surface matches).
    """
    df['scoring_surface'] = np.nan

    for position in positions:
        mask_exact = (df['scoring position'] == position)
        df.loc[mask_exact, 'scoring_surface'] = position

        mask_near = ((df['scoring position'] >= position - tolerance) & (df['scoring position'] <= position + tolerance) & (df['scoring position'] != position))

        n_matched = mask_near.sum()
        if n_matched > 0:
            print(f"Assigned scoring_surface = {position} cm to {n_matched} rows (corrected values).")
            examples = df.loc[mask_near, ['scoring position']].head()
            print("  Examples of corrected rows:")
            for idx, row in examples.iterrows():
                sp = row['scoring position']
                print(f"    index {idx}: scoring position = {sp}")

        df.loc[mask_near, 'scoring_surface'] = position

    for position in positions:
        if not (df['scoring_surface'] == position).any():
            found = np.sort(df['scoring position'].round(3).unique())[:10]
            raise ValueError(
                f"No row of the file is within {tolerance} cm of the scoring surface z = {position} cm. "
                f"z values found in the file (first 10): {found.tolist()}"
            )

    unassigned_mask = df['scoring_surface'].isnull()
    no_position_count = unassigned_mask.sum()
    if no_position_count > 0:
        print(f"{no_position_count} rows were lost (no scoring_surface assigned).")
        print("Examples of unassigned rows (up to 5):")
        examples_unassigned = df.loc[unassigned_mask, ['scoring position']].head(5)
        for idx, row in examples_unassigned.iterrows():
            sp = row['scoring position']
            print(f"  index {idx}: scoring position = {sp}")
    if no_position_count == 0:
        print("All rows were successfully assigned a scoring_surface.")

    return df


def build_sequential_particles(df, label, positions_scoring):
    """
    Rebuild particle identities: a particle is kept only if its rows visit the scoring surfaces exactly in the order given by `positions_scoring`.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        label: Text label of the dataset (logs and plot titles).
        positions_scoring: Scoring-surface positions [cm], in beam order.

    Returns:
        (DataFrame of kept rows with `particle_id`, Index of dropped rows).
    """
    surface_col = "scoring_surface" 
    pattern = positions_scoring
    n = len(df)

    particle_ids = np.full(n, np.nan)
    i = 0
    pid = 1

    while i <= n - len(pattern):
        window = df.iloc[i:i+len(pattern)][surface_col].tolist()
        if window == pattern:
            particle_ids[i:i+len(pattern)] = pid
            pid += 1
            i += len(pattern)
        else:
            i += 1

    df_new = df.copy()
    df_new["particle_id"] = particle_ids

    df_particles = df_new.dropna(subset=["particle_id"]).copy()
    df_particles["particle_id"] = df_particles["particle_id"].astype(int)

    if df_particles.empty:
        counts = df[surface_col].value_counts(dropna=False).sort_index()
        raise ValueError(
            f"{label}: no particle visits the scoring surfaces {list(pattern)} in this order "
            f"(each particle must have one row per surface, in consecutive rows).\n"
            f"Rows found per surface (NaN = no surface matched within the tolerance):\n{counts.to_string()}"
        )

    df_dropped = df_new[df_new["particle_id"].isna()].copy()
    dropped_indices = df_dropped.index

    print(f"Initial rows in {label}: {len(df)}")
    print(f"Kept rows in {label}: {len(df_particles)}")
    print(f"Dropped rows in {label}: {len(df_dropped)}")
    if not df_dropped.empty:
        print("Indexes of the dropped rows:")
        print(df_dropped.head(5)[[surface_col,"x - coordinate","y - coordinate", "delta energy"]])

    return df_particles, dropped_indices


def beam_parameters(df, col_space, col_angle):
    """
    Compute emittance and Twiss parameters of one phase-space plane from the covariance of the sample.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        col_space: See the function body; the default is shown below.
        col_angle: See the function body; the default is shown below.

    Returns:
        (emittance, alpha, beta, gamma).
    """
    space = df[col_space].values
    angle = df[col_angle].values

    mask = np.isfinite(space) & np.isfinite(angle)
    space = space[mask]
    angle = angle[mask]

    space = space - space.mean()
    angle = angle - angle.mean()

    beam_matrix = np.cov(space, angle, ddof=0)
    s11 = beam_matrix[0, 0]
    s12 = beam_matrix[0, 1]
    s22 = beam_matrix[1, 1]

    det = s11 * s22 - s12**2

    emittance = np.sqrt(det)
    alpha = -s12 / emittance
    beta  =  s11 / emittance
    gamma =  s22 / emittance

    return emittance, alpha, beta, gamma


def get_clean_data(df, column):
    """
    Extract the finite numeric values of one DataFrame column.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.

    Returns:
        1D NumPy array without NaN/inf.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "df must be a pandas DataFrame."
        )

    if column not in df.columns:
        raise KeyError(
            f"Column {column!r} is absent from the dataframe. "
            f"Available columns: {list(df.columns)}"
        )

    data = pd.to_numeric(
        df[column],
        errors="coerce",
    ).to_numpy(dtype=float)

    return data[
        np.isfinite(data)
    ]

def calculate_variations(df, z_position, label):
    """
    Per-particle variation of x', y', energy loss and theta with respect to the previous scoring surface (for the first surface, the values themselves), matching particles by `particle_id`.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        z_position: Scoring-surface position (same units as `scoring_surface`).
        label: Text label of the dataset (logs and plot titles).

    Returns:
        (DataFrame with `delta_xp`, `delta_yp`, `delta_energy`, `delta_theta`, plus the four arrays).
    """
    surface_df = df[df['scoring_surface'] == z_position].copy()

    positions = sorted(df['scoring_surface'].unique())
    idx = positions.index(z_position)

    if idx == 0:
        surface_df['delta_xp'] = surface_df['x_prime'].values
        surface_df['delta_yp'] = surface_df['y_prime'].values
        surface_df['delta_energy'] = surface_df['delta energy'].values
        surface_df['delta_theta'] = surface_df['theta'].values
        
        return surface_df, surface_df['delta_xp'].values, surface_df['delta_yp'].values, surface_df['delta_energy'].values, surface_df['delta_theta'].values

    z_prev = positions[idx - 1]
    prev_df = df[df['scoring_surface'] == z_prev].copy()
    merged = surface_df.merge(prev_df[['particle_id', 'x_prime', 'y_prime', 'delta energy', 'theta']],on='particle_id',suffixes=('', '_prev'))

    merged['delta_xp'] = merged['x_prime'] - merged['x_prime_prev']
    merged['delta_yp'] = merged['y_prime'] - merged['y_prime_prev']
    merged['delta_energy'] = merged['delta energy'] - merged['delta energy_prev']
    merged['delta_theta'] = np.sqrt(merged['delta_xp']**2 + merged['delta_yp']**2)
    return merged, merged['delta_xp'].values, merged['delta_yp'].values, merged['delta_energy'].values, merged['delta_theta'].values

def reconstruct_optics_from_full_covariance(
    df,
    positions_scoring_mm,
    scatterer_models,
    z_reference_mm,
):
    """
    Reconstruct the source optics from the full covariance matrices at the scoring surfaces and the scatterer models.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        positions_scoring_mm: Scoring-surface positions [mm], in beam order.
        scatterer_models: See the function body; the default is shown below.
        z_reference_mm: Value in mm.

    Returns:
        Dict with a results table and matrices.
    """
    positions_scoring_mm = np.asarray(
        positions_scoring_mm,
        dtype=float,
    )
    z_reference_mm = float(z_reference_mm)

    rows = []
    matrices = {}

    for plane, space_column, angle_column in (
        ("xp", "x - coordinate", "x_prime"),
        ("yp", "y - coordinate", "y_prime"),
    ):
        model = scatterer_models[plane]

        z_kicks = np.asarray(
            model["z_scatt"],
            dtype=float,
        )
        sigma_kicks = np.asarray(
            model["sigma_scatt_angle"],
            dtype=float,
        )
        segments = model["distributed_segments"]

        if z_kicks.shape != sigma_kicks.shape:
            raise ValueError(
                f"{plane}: scatterer e sigma incompatibili."
            )

        active_starts = list(z_kicks)

        if segments is not None:
            active_starts.extend(
                float(segment[0])
                for segment in segments
            )

        if active_starts and z_reference_mm > min(active_starts):
            raise ValueError(
                "Il piano di riferimento deve essere a monte "
                "degli scatterer inclusi nella sottrazione."
            )

        scoring_cm = df["scoring_surface"].to_numpy(
            dtype=float,
        )

        for z_mm in positions_scoring_mm:
            mask = np.isclose(
                scoring_cm,
                z_mm / 10.0,
                rtol=0.0,
                atol=1.0e-9,
            )

            values = df.loc[
                mask,
                [space_column, angle_column],
            ].to_numpy(dtype=float)

            values = values[
                np.all(np.isfinite(values), axis=1)
            ]

            if len(values) < 3:
                raise ValueError(
                    f"{plane}, z={z_mm}: "
                    "meno di tre coppie finite."
                )

            P_measured = np.cov(
                values,
                rowvar=False,
                ddof=0,
            )

            Q = np.zeros((2, 2), dtype=float)

            for z_kick, sigma_kick in zip(
                z_kicks,
                sigma_kicks,
            ):
                if z_kick >= z_mm:
                    continue

                lever = (z_mm - z_kick) * 1.0e-3
                direction = np.array(
                    [lever, 1.0],
                    dtype=float,
                )

                Q += (
                    sigma_kick**2
                    * np.outer(direction, direction)
                )

            var_space_air, cov_air, var_angle_air = (
                distributed_scattering_moments(
                    z_mm,
                    segments,
                )
            )

            Q += np.array([
                [var_space_air, cov_air],
                [cov_air, var_angle_air],
            ], dtype=float)

            P_clean = P_measured - Q
            P_clean = 0.5 * (P_clean + P_clean.T)

            L = (z_mm - z_reference_mm) * 1.0e-3

            transport_inverse = np.array([
                [1.0, -L],
                [0.0, 1.0],
            ], dtype=float)

            P_reference = (
                transport_inverse
                @ P_clean
                @ transport_inverse.T
            )
            P_reference = 0.5 * (
                P_reference + P_reference.T
            )

            determinant = float(
                np.linalg.det(P_reference)
            )

            valid = bool(
                np.all(np.isfinite(P_reference))
                and np.min(
                    np.linalg.eigvalsh(P_reference)
                ) > 0.0
            )

            epsilon = np.nan
            alpha = np.nan
            beta = np.nan
            gamma = np.nan

            if valid:
                epsilon = np.sqrt(determinant)
                alpha = -P_reference[0, 1] / epsilon
                beta = P_reference[0, 0] / epsilon
                gamma = P_reference[1, 1] / epsilon

            rows.append({
                "Plane": plane,
                "Scoring z [mm]": float(z_mm),
                "Reference z [mm]": z_reference_mm,
                "N": len(values),
                "Var space measured [mm2]": P_measured[0, 0],
                "Cov measured [mm*mrad]": P_measured[0, 1],
                "Var angle measured [mrad2]": P_measured[1, 1],
                "Var space reference [mm2]": P_reference[0, 0],
                "Cov reference [mm*mrad]": P_reference[0, 1],
                "Var angle reference [mrad2]": P_reference[1, 1],
                "Determinant": determinant,
                "Valid": valid,
                "Emittance [mm*mrad]": epsilon,
                "Alpha": alpha,
                "Beta [mm/mrad]": beta,
                "Gamma [mrad/mm]": gamma,
            })

            matrices[(plane, float(z_mm))] = {
                "measured": P_measured.copy(),
                "scattering": Q.copy(),
                "clean": P_clean.copy(),
                "reference": P_reference.copy(),
            }

    return {
        "table": pd.DataFrame(rows),
        "matrices": matrices,
    }

########################################
# 2. Helpers fot the histograms construction
########################################

def make_auto_binning_from_dataframe(
    df,
    column,
    *,
    low_percentile=1.0,
    high_percentile=99.0,
    padding_fraction=1.0,
    min_bins=80,
    max_bins=400,
    fine_grid_size=2048,
):
    """
    Build a standardized automatic histogram binning: robust percentile range with padding (expanded to include all finite data) and Freedman-Diaconis bin width clipped to [min_bins, max_bins].

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        low_percentile: See the function body; the default is shown below. Default: 1.0.
        high_percentile: See the function body; the default is shown below. Default: 99.0.
        padding_fraction: See the function body; the default is shown below. Default: 1.0.
        min_bins: See the function body; the default is shown below. Default: 80.
        max_bins: See the function body; the default is shown below. Default: 400.
        fine_grid_size: See the function body; the default is shown below. Default: 2048.

    Returns:
        Dict with column, range, nbins, edges, centers, binwidth, fine grid and protocol info.
    """

    if not (
        0.0 <= low_percentile
        < high_percentile
        <= 100.0
    ):
        raise ValueError(
            "Percentiles must satisfy "
            "0 <= low_percentile < high_percentile <= 100."
        )

    if padding_fraction < 0.0:
        raise ValueError(
            "padding_fraction must be non-negative."
        )

    if min_bins < 2:
        raise ValueError(
            "min_bins must be at least 2."
        )

    if max_bins < min_bins:
        raise ValueError(
            "max_bins must be greater than or equal to min_bins."
        )

    data = get_clean_data(
        df,
        column,
    )

    if data.size == 0:
        raise ValueError(
            f"Column {column!r} contains no finite values."
        )

    data_min = float(
        np.min(data)
    )

    data_max = float(
        np.max(data)
    )

    robust_min, robust_max = np.percentile(
        data,
        [
            low_percentile,
            high_percentile,
        ],
    )

    robust_min = float(
        robust_min
    )

    robust_max = float(
        robust_max
    )

    robust_width = robust_max - robust_min

    if not np.isfinite(robust_width) or robust_width <= 1.0e-14:
        centre = float(
            np.mean(data)
        )

        half_width = max(
            abs(centre) * 0.05,
            1.0e-6,
        )

        robust_min = centre - half_width
        robust_max = centre + half_width
        robust_width = robust_max - robust_min

    padding = max(
        float(padding_fraction) * robust_width,
        1.0e-9,
    )

    xmin = min(
        data_min,
        robust_min - padding,
    )

    xmax = max(
        data_max,
        robust_max + padding,
    )

    if not np.isfinite(xmin) or not np.isfinite(xmax):
        raise ValueError(
            f"Non-finite binning range for column {column!r}."
        )

    if xmax <= xmin:
        centre = 0.5 * (
            xmin + xmax
        )

        half_width = max(
            abs(centre) * 0.05,
            1.0e-6,
        )

        xmin = centre - half_width
        xmax = centre + half_width

    q25, q75 = np.percentile(
        data,
        [
            25.0,
            75.0,
        ],
    )

    iqr = float(
        q75 - q25
    )

    if iqr > 0.0:
        target_bin_width = (
            2.0
            * iqr
            / (data.size ** (1.0 / 3.0))
        )
    else:
        standard_deviation = (
            float(
                np.std(
                    data,
                    ddof=1,
                )
            )
            if data.size > 1
            else 0.0
        )

        if standard_deviation > 0.0:
            target_bin_width = (
                3.5
                * standard_deviation
                / (data.size ** (1.0 / 3.0))
            )
        else:
            target_bin_width = (
                (xmax - xmin)
                / float(min_bins)
            )

    if (
        not np.isfinite(target_bin_width)
        or target_bin_width <= 0.0
    ):
        target_bin_width = (
            (xmax - xmin)
            / float(min_bins)
        )

    nbins = int(
        np.ceil(
            (xmax - xmin)
            / target_bin_width
        )
    )

    nbins = int(
        np.clip(
            nbins,
            min_bins,
            max_bins,
        )
    )

    edges = np.linspace(
        xmin,
        xmax,
        nbins + 1,
        dtype=float,
    )

    centers = 0.5 * (
        edges[:-1]
        + edges[1:]
    )

    finegrid = np.linspace(
        xmin,
        xmax,
        int(fine_grid_size),
        dtype=float,
    )

    return {
        "column": column,
        "range": (
            float(xmin),
            float(xmax),
        ),
        "nbins": int(nbins),
        "edges": edges,
        "centers": centers,
        "bin_width": float(
            edges[1] - edges[0]
        ),
        "finegrid": finegrid,
        "finedx": float(
            finegrid[1] - finegrid[0]
        ),
        "data_min": data_min,
        "data_max": data_max,
        "protocol": (
            "auto_percentile_padding_"
            "freedman_diaconis"
        ),
    }


def histogram_from_data(data, binning):
    """
    Histogram an array using an already prepared binning.

    Args:
        data: See the function body; the default is shown below.
        binning: Binning dict from `make_auto_binning_from_dataframe`; built automatically if None.

    Returns:
        Dict with counts (`hist`), `edges`, `centers`, `bin_width` and total counts `N`.
    """

    hist, _ = np.histogram(
        data,
        bins=binning["edges"],
        density=False,
    )

    return {
        "hist": hist.astype(float),
        "edges": binning["edges"],
        "centers": binning["centers"],
        "bin_width": float(
            binning["bin_width"]
        ),
        "N": float(
            np.sum(hist)
        ),
    }


def histogram_from_df(
    df,
    column,
    binning=None,
    **binning_params,
):
    """
    Build the binning (if not supplied) and the histogram of one DataFrame column; the same data are used for range, histogram and every later fit.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe`; built automatically if None. Default: None.
        **binning_params: See the function body; the default is shown below.

    Returns:
        Dict from `histogram_from_data` plus `data` and `binning`.
    """

    if binning is None:
        binning = make_auto_binning_from_dataframe(
            df,
            column,
            **binning_params,
        )

    data = get_clean_data(
        df,
        column,
    )

    result = histogram_from_data(
        data,
        binning,
    )

    result["data"] = data
    result["binning"] = binning

    return result

########################################
# 3. Fit functions
########################################

def gaussian_model_counts(x, N_eff, mu, sigma, baseline, bin_width):
    """
    Gaussian model in counts per bin: baseline + N_eff * pdf * bin_width.

    Args:
        x: 1D array of abscissa values.
        N_eff: See the function body; the default is shown below.
        mu: See the function body; the default is shown below.
        sigma: Standard deviation.
        baseline: See the function body; the default is shown below.
        bin_width: See the function body; the default is shown below.

    Returns:
        Array of counts.
    """
    sigma = max(abs(float(sigma)), 1e-12)
    pdf = (1.0 / (np.sqrt(2.0 * np.pi) * sigma)) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)
    return baseline + N_eff * pdf * bin_width


def gaussian_model(
    df,
    column,
    binning=None,
    n_points=2048,
    withbaseline=False,
):
    """
    Fit a Gaussian (optionally with a constant baseline) to the histogram of a column by least squares on the counts.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.
        withbaseline: Include a constant baseline in the fit. Default: False.

    Returns:
        (x_fit, y_fit, n_events, mu, sigma, baseline).
    """

    if binning is None:
        binning = make_auto_binning_from_dataframe(
            df,
            column,
        )

    histogram = histogram_from_df(
        df=df,
        column=column,
        binning=binning,
    )

    data = histogram["data"]
    hist = histogram["hist"]
    edges = histogram["edges"]
    centers = histogram["centers"]
    bin_width = histogram["bin_width"]

    xfit = np.linspace(
        edges[0],
        edges[-1],
        int(n_points),
    )

    if data.size < 5 or np.sum(hist) <= 0:
        mu = float(
            np.mean(data)
        ) if data.size else 0.0

        sigma = max(
            float(
                np.std(
                    data,
                    ddof=1,
                )
            )
            if data.size > 1
            else 0.0,
            1.0e-6,
        )

        yfit = np.zeros_like(
            xfit
        )

        return (
            xfit,
            yfit,
            float(data.size),
            mu,
            sigma,
            0.0,
        )

    n0 = float(
        np.sum(hist)
    )

    mu0 = float(
        np.mean(data)
    )

    sigma0 = max(
        float(
            np.std(
                data,
                ddof=1,
            )
        ),
        1.0e-6,
    )

    baseline0 = (
        float(np.min(hist))
        if withbaseline
        else 0.0
    )

    if withbaseline:

        def model(
            x,
            n_events,
            mu,
            sigma,
            baseline,
        ):
            return gaussian_model_counts(
                x,
                n_events,
                mu,
                sigma,
                baseline,
                bin_width,
            )

        p0 = (
            n0,
            mu0,
            sigma0,
            baseline0,
        )

        lower_bounds = (
            0.0,
            float(edges[0]),
            1.0e-9,
            0.0,
        )

        upper_bounds = (
            np.inf,
            float(edges[-1]),
            np.inf,
            np.inf,
        )

    else:

        def model(
            x,
            n_events,
            mu,
            sigma,
        ):
            return gaussian_model_counts(
                x,
                n_events,
                mu,
                sigma,
                0.0,
                bin_width,
            )

        p0 = (
            n0,
            mu0,
            sigma0,
        )

        lower_bounds = (
            0.0,
            float(edges[0]),
            1.0e-9,
        )

        upper_bounds = (
            np.inf,
            float(edges[-1]),
            np.inf,
        )

    margin = max(
        1.0e-12,
        1.0e-9
        * (
            edges[-1] - edges[0]
        ),
    )

    p0 = list(p0)

    p0[1] = float(
        np.clip(
            p0[1],
            edges[0] + margin,
            edges[-1] - margin,
        )
    )

    p0[2] = max(
        float(p0[2]),
        1.0e-9,
    )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore",
                OptimizeWarning,
            )

            popt, _ = curve_fit(
                model,
                centers,
                hist,
                p0=p0,
                bounds=(
                    lower_bounds,
                    upper_bounds,
                ),
                maxfev=50000,
            )

    except (
        RuntimeError,
        ValueError,
    ):
        popt = p0

    if withbaseline:
        n_fit, mu_fit, sigma_fit, baseline_fit = (
            map(float, popt)
        )
    else:
        n_fit, mu_fit, sigma_fit = map(
            float,
            popt,
        )
        baseline_fit = 0.0

    sigma_fit = max(
        abs(sigma_fit),
        1.0e-9,
    )

    yfit = gaussian_model_counts(
        xfit,
        n_fit,
        mu_fit,
        sigma_fit,
        baseline_fit,
        bin_width,
    )

    return (
        xfit,
        yfit,
        n_fit,
        mu_fit,
        sigma_fit,
        baseline_fit,
    )


def gaussian_curve(
    df,
    column,
    binning=None,
    n_points=2048,
    withbaseline=False,
):
    """
    Public wrapper of `gaussian_model`.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.
        withbaseline: Include a constant baseline in the fit. Default: False.

    Returns:
        Same tuple as `gaussian_model`.
    """

    return gaussian_model(
        df=df,
        column=column,
        binning=binning,
        n_points=n_points,
        withbaseline=withbaseline,
    )


def langau_curve(
    df,
    column,
    x_scale_factor=1.0,
    binning=None,
    n_points=2048,
):
    """
    Fit a Landau-Gaussian convolution (Langau) to the histogram of a column; the fit works in a scaled coordinate and results are converted back to physical units.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        x_scale_factor: See the function body; the default is shown below. Default: 1.0.
        binning: Binning dict from `make_auto_binning_from_dataframe`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.

    Returns:
        (x_fit, y_fit, amplitude, mpv, xi, sigma).
    """

    if x_scale_factor <= 0.0:
        raise ValueError(
            "x_scale_factor must be positive."
        )

    if binning is None:
        binning = make_auto_binning_from_dataframe(
            df,
            column,
        )

    histogram = histogram_from_df(
        df=df,
        column=column,
        binning=binning,
    )

    data = histogram["data"]
    hist = histogram["hist"]
    edges = histogram["edges"]
    centers = histogram["centers"]
    bin_width = histogram["bin_width"]

    xfit = np.linspace(
        edges[0],
        edges[-1],
        int(n_points),
    )

    if data.size < 10 or np.sum(hist) <= 0:
        mpv = float(
            np.median(data)
        ) if data.size else 0.0

        sigma = max(
            float(
                np.std(
                    data,
                    ddof=1,
                )
            )
            if data.size > 1
            else 0.0,
            1.0e-6,
        )

        xi = max(
            0.30 * sigma,
            1.0e-6,
        )

        return (
            xfit,
            np.zeros_like(xfit),
            float(data.size),
            mpv,
            xi,
            sigma,
        )

    nonzero_mask = hist > 0.0

    xhist_physical = centers[
        nonzero_mask
    ]

    yhist = hist[
        nonzero_mask
    ]

    if xhist_physical.size < 5:
        mpv = float(
            np.median(data)
        )

        sigma = max(
            float(
                np.std(
                    data,
                    ddof=1,
                )
            ),
            1.0e-6,
        )

        xi = max(
            0.30 * sigma,
            1.0e-6,
        )

        return (
            xfit,
            np.zeros_like(xfit),
            float(np.sum(hist)),
            mpv,
            xi,
            sigma,
        )

    # Everything below is represented in scaled coordinates.
    xhist = (
        xhist_physical
        / float(x_scale_factor)
    )

    bin_width_scaled = (
        float(bin_width)
        / float(x_scale_factor)
    )

    xmin = float(
        edges[0]
        / float(x_scale_factor)
    )

    xmax = float(
        edges[-1]
        / float(x_scale_factor)
    )

    a0 = float(
        np.sum(yhist)
    )

    mpv0 = float(
        np.median(data)
        / float(x_scale_factor)
    )

    std0 = max(
        float(
            np.std(
                data,
                ddof=1,
            )
        )
        / float(x_scale_factor),
        1.0e-6,
    )

    xi0 = max(
        0.30 * std0,
        1.0e-6,
    )

    sigma0 = max(
        0.20 * std0,
        1.0e-6,
    )

    # Prevent initial MPV from landing on/outside a finite bound.
    margin = max(
        1.0e-9,
        1.0e-9
        * abs(xmax - xmin),
    )

    mpv0 = float(
        np.clip(
            mpv0,
            xmin + margin,
            xmax - margin,
        )
    )

    def langau_model(
        x,
        amplitude,
        mpv,
        xi,
        sigma,
    ):
        xi = max(
            abs(float(xi)),
            1.0e-12,
        )

        sigma = max(
            abs(float(sigma)),
            1.0e-12,
        )

        return (
            amplitude
            * langauss.pdf(
                x,
                landau_x_mpv=mpv,
                landau_xi=xi,
                gauss_sigma=sigma,
            )
            * bin_width_scaled
        )

    lower_bounds = np.array(
        [
            0.0,
            xmin,
            1.0e-9,
            1.0e-9,
        ],
        dtype=float,
    )

    upper_bounds = np.array(
        [
            np.inf,
            xmax,
            np.inf,
            np.inf,
        ],
        dtype=float,
    )

    p0 = np.array(
        [
            a0,
            mpv0,
            xi0,
            sigma0,
        ],
        dtype=float,
    )

    # Guarantee that all starting values lie in their valid bounds.
    p0[0] = max(
        p0[0],
        1.0e-12,
    )

    p0[1] = float(
        np.clip(
            p0[1],
            xmin + margin,
            xmax - margin,
        )
    )

    p0[2] = max(
        p0[2],
        1.0e-9,
    )

    p0[3] = max(
        p0[3],
        1.0e-9,
    )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore",
                OptimizeWarning,
            )

            popt, _ = curve_fit(
                langau_model,
                xhist,
                yhist,
                p0=p0,
                bounds=(
                    lower_bounds,
                    upper_bounds,
                ),
                maxfev=50000,
            )

    except (
        RuntimeError,
        ValueError,
    ):
        # A controlled fallback is preferable to interrupting
        # the whole simulation due to a single unstable fit.
        popt = p0

    amplitude_scaled, mpv_scaled, xi_scaled, sigma_scaled = map(
        float,
        popt,
    )

    amplitude = amplitude_scaled

    mpv = (
        mpv_scaled
        * float(x_scale_factor)
    )

    xi = (
        xi_scaled
        * float(x_scale_factor)
    )

    sigma = (
        sigma_scaled
        * float(x_scale_factor)
    )

    xfit_scaled = (
        xfit
        / float(x_scale_factor)
    )

    yfit = langau_model(
        xfit_scaled,
        amplitude_scaled,
        mpv_scaled,
        xi_scaled,
        sigma_scaled,
    )

    return (
        xfit,
        yfit,
        amplitude,
        mpv,
        xi,
        sigma,
    )


def mask_theta(
    theta,
    amplitude,
    tail_amplitude,
    sigma,
    cut1,
    cut2,
):
    """
    Model of the theta distribution: Gaussian-like core below `cut1` and a Rutherford-like 1/theta^4 tail above `cut2`.

    Args:
        theta: See the function body; the default is shown below.
        amplitude: See the function body; the default is shown below.
        tail_amplitude: See the function body; the default is shown below.
        sigma: Standard deviation.
        cut1: See the function body; the default is shown below.
        cut2: See the function body; the default is shown below.

    Returns:
        Array with the model value at each theta.
    """
    theta = np.asarray(
        theta,
        dtype=float,
    )

    y = np.zeros_like(
        theta,
        dtype=float,
    )

    sigma = max(
        abs(float(sigma)),
        1.0e-12,
    )

    core_mask = theta <= cut1
    tail_mask = theta >= cut2

    y[core_mask] = (
        amplitude
        * theta[core_mask]
        * np.exp(
            -(
                theta[core_mask] ** 2
            )
            / (
                2.0
                * sigma**2
            )
        )
    )

    positive_tail_mask = (
        tail_mask
        & (theta > 0.0)
    )

    y[positive_tail_mask] = (
        tail_amplitude
        / np.maximum(
            theta[positive_tail_mask],
            1.0e-12,
        ) ** 4
    )

    return y


def theta_model(
    df,
    column,
    binning=None,
    n_points=2048,
):
    """
    Fit the theta distribution with a core plus a Rutherford-like tail.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.

    Returns:
        (x_fit, y_fit, theta_peak, amplitude, tail_amplitude, sigma, cut1, cut2).
    """

    if binning is None:
        binning = make_auto_binning_from_dataframe(
            df,
            column,
        )

    histogram = histogram_from_df(
        df=df,
        column=column,
        binning=binning,
    )

    data = histogram["data"]
    hist = histogram["hist"]
    edges = histogram["edges"]
    centers = histogram["centers"]

    xfit = np.linspace(
        edges[0],
        edges[-1],
        int(n_points),
    )

    if data.size < 5 or np.sum(hist) <= 0:
        sigma = max(
            float(
                np.std(
                    data,
                    ddof=1,
                )
            )
            if data.size > 1
            else 0.0,
            1.0e-6,
        )

        return (
            xfit,
            np.zeros_like(xfit),
            0.0,
            0.0,
            0.0,
            sigma,
            0.0,
            0.0,
        )

    peak_index = int(
        np.argmax(hist)
    )

    theta_peak = float(
        centers[peak_index]
    )

    if theta_peak <= 0.0:
        positive_centers = centers[
            centers > 0.0
        ]

        theta_peak = (
            float(positive_centers[0])
            if positive_centers.size
            else 1.0e-6
        )

    cut1 = 1.8 * theta_peak
    cut2 = 2.5 * theta_peak

    mask = hist > 0.0

    xhist = centers[mask]
    yhist = hist[mask].astype(float)

    if xhist.size < 5:
        sigma = max(
            float(
                np.std(
                    data,
                    ddof=1,
                )
            )
            if data.size > 1
            else theta_peak,
            1.0e-6,
        )

        return (
            xfit,
            np.zeros_like(xfit),
            theta_peak,
            float(np.max(hist)),
            0.0,
            sigma,
            cut1,
            cut2,
        )

    a0 = max(
        float(np.max(yhist)),
        1.0,
    )

    sigma0 = max(
        theta_peak,
        1.0e-6,
    )

    positive_x = xhist[
        xhist > 0.0
    ]

    if positive_x.size:
        xlast = float(
            positive_x[-1]
        )

        ylast = float(
            yhist[
                xhist > 0.0
            ][-1]
        )

        b0 = max(
            ylast
            * xlast**4,
            1.0e-12,
        )
    else:
        b0 = 1.0e-12

    def model(
        theta,
        amplitude,
        tail_amplitude,
        sigma,
    ):
        return mask_theta(
            theta,
            amplitude,
            tail_amplitude,
            sigma,
            cut1,
            cut2,
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore",
                OptimizeWarning,
            )

            popt, _ = curve_fit(
                model,
                xhist,
                yhist,
                p0=(
                    a0,
                    b0,
                    sigma0,
                ),
                bounds=(
                    (
                        0.0,
                        0.0,
                        1.0e-9,
                    ),
                    (
                        np.inf,
                        np.inf,
                        np.inf,
                    ),
                ),
                maxfev=100000,
            )

    except (
        RuntimeError,
        ValueError,
    ):
        popt = (
            a0,
            b0,
            sigma0,
        )

    amplitude, tail_amplitude, sigma = map(
        float,
        popt,
    )

    sigma = max(
        abs(sigma),
        1.0e-9,
    )

    yfit = mask_theta(
        xfit,
        amplitude,
        tail_amplitude,
        sigma,
        cut1,
        cut2,
    )

    return (
        xfit,
        yfit,
        theta_peak,
        amplitude,
        tail_amplitude,
        sigma,
        cut1,
        cut2,
    )


def fit_theta(
    df,
    column,
    binning=None,
    n_points=2048,
):
    """
    Public wrapper of `theta_model`.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.

    Returns:
        Same tuple as `theta_model`.
    """

    return theta_model(
        df=df,
        column=column,
        binning=binning,
        n_points=n_points,
    )

def triangular_symmetric_curve(
    df,
    column,
    binning=None,
    n_points=2048,
):
    """
    Fit a symmetric triangular model to the histogram of a column.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.

    Returns:
        (x_fit, y_fit, n_events, centre, half-width, sigma).
    """

    if binning is None:
        binning = make_auto_binning_from_dataframe(
            df,
            column,
        )

    histogram = histogram_from_df(
        df=df,
        column=column,
        binning=binning,
    )

    data = histogram["data"]
    hist = histogram["hist"]
    edges = histogram["edges"]
    centers = histogram["centers"]
    bin_width = histogram["bin_width"]

    xfit = np.linspace(
        edges[0],
        edges[-1],
        int(n_points),
    )

    if data.size < 10 or np.sum(hist) <= 0:
        mpv = float(
            np.median(data)
        ) if data.size else 0.0

        xi = max(
            0.5 * (
                edges[-1] - edges[0]
            ),
            bin_width,
            1.0e-6,
        )

        sigma = max(
            xi / np.sqrt(6.0),
            1.0e-6,
        )

        return (
            xfit,
            np.zeros_like(xfit),
            float(data.size),
            mpv,
            xi,
            sigma,
        )

    mask = hist > 0.0

    xhist = centers[mask]
    yhist = hist[mask].astype(float)

    peak_index = int(
        np.argmax(yhist)
    )

    a0 = max(
        float(yhist[peak_index]),
        1.0e-12,
    )

    mpv0 = float(
        xhist[peak_index]
    )

    xi0 = max(
        0.5
        * (
            float(xhist.max())
            - float(xhist.min())
        ),
        bin_width,
        1.0e-6,
    )

    def model(
        x,
        amplitude,
        mpv,
        xi,
    ):
        xi = max(
            abs(float(xi)),
            1.0e-12,
        )

        distance = np.abs(
            x - mpv
        )

        return np.where(
            distance <= xi,
            amplitude
            * (
                1.0
                - distance / xi
            ),
            0.0,
        )

    margin = max(
        1.0e-9,
        1.0e-9
        * (
            edges[-1] - edges[0]
        ),
    )

    mpv0 = float(
        np.clip(
            mpv0,
            edges[0] + margin,
            edges[-1] - margin,
        )
    )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore",
                OptimizeWarning,
            )

            popt, _ = curve_fit(
                model,
                xhist,
                yhist,
                p0=(
                    a0,
                    mpv0,
                    xi0,
                ),
                bounds=(
                    (
                        0.0,
                        edges[0],
                        1.0e-9,
                    ),
                    (
                        np.inf,
                        edges[-1],
                        np.inf,
                    ),
                ),
                maxfev=20000,
            )

    except (
        RuntimeError,
        ValueError,
    ):
        popt = (
            a0,
            mpv0,
            xi0,
        )

    amplitude, mpv, xi = map(
        float,
        popt,
    )

    sigma = max(
        xi / np.sqrt(6.0),
        1.0e-9,
    )

    yfit = model(
        xfit,
        amplitude,
        mpv,
        xi,
    )

    return (
        xfit,
        yfit,
        amplitude,
        mpv,
        xi,
        sigma,
    )

def get_histogram_and_fit(
    surface_df,
    column,
    particle_type,
    fit_kind=None,
    binning=None,
    ripple_filters=None,
):
    """
    Build the histogram of one variable and apply the requested fit (`fit_kind`), if any.

    Args:
        surface_df: See the function body; the default is shown below.
        column: Name of the DataFrame column to use.
        particle_type: Particle species, 'proton' or 'carbon ion'.
        fit_kind: See the function body; the default is shown below. Default: None.
        binning: Binning dict from `make_auto_binning_from_dataframe`; built automatically if None. Default: None.

    Returns:
        Dict with histogram, binning and fit results.
    """
    if binning is None:
        binning = make_auto_binning_from_dataframe(
            surface_df,
            column=column,
        )

    histogram = histogram_from_df(
        surface_df,
        column,
        binning=binning,
    )

    result = {
        "column": column,
        "unit": binning.get("unit"),
        "binning": binning,
        "hist": histogram["hist"],
        "edges": histogram["edges"],
        "centers": histogram["centers"],
        "bin_width": histogram["bin_width"],
        "data": histogram["data"],
        "fit_kind": fit_kind,
        "xfit": None,
        "yfit": None,
        "params": None,
    }

    if fit_kind == "gaussian":
        (
            xfit,
            yfit,
            nfit,
            mu_fit,
            sigma_fit,
            baseline_fit,
        ) = gaussian_model(
            surface_df,
            column=column,
            binning=binning,
            n_points=2048,
            withbaseline=False,
        )

        result["xfit"] = xfit
        result["yfit"] = yfit
        result["params"] = {
            "N": float(nfit),
            "mu": float(mu_fit),
            "sigma": float(sigma_fit),
            "baseline": float(baseline_fit),
        }

    elif fit_kind == "theta":
        (
            xfit,
            yfit,
            theta_peak,
            A_fit,
            B_fit,
            sigma_fit,
            cut1,
            cut2,
        ) = theta_model(
            surface_df,
            column=column,
            binning=binning,
            n_points=2048,
        )

        result["xfit"] = xfit
        result["yfit"] = yfit
        result["params"] = {
            "theta_peak": float(theta_peak),
            "A": float(A_fit),
            "B": float(B_fit),
            "sigma": float(sigma_fit),
            "cut1": float(cut1),
            "cut2": float(cut2),
        }

    elif fit_kind == "langau":
        (
            xfit,
            yfit,
            A_fit,
            mpv_fit,
            xi_fit,
            sigma_fit,
        ) = langau_curve(
            surface_df,
            column=column,
            x_scale_factor=(
                1.0
                if particle_type == "proton"
                else 10.0
            ),
            binning=binning,
            n_points=2048,
        )

        result["xfit"] = xfit
        result["yfit"] = yfit
        result["params"] = {
            "A": float(A_fit),
            "mpv": float(mpv_fit),
            "xi": float(xi_fit),
            "sigma": float(sigma_fit),
        }

    elif fit_kind == "triangular_symmetric":
        (
            xfit,
            yfit,
            A_fit,
            mpv_fit,
            xi_fit,
            sigma_fit,
        ) = triangular_symmetric_curve(
            surface_df,
            column=column,
            binning=binning,
            n_points=2048,
        )

        result["xfit"] = xfit
        result["yfit"] = yfit
        result["params"] = {
            "A": float(A_fit),
            "mpv": float(mpv_fit),
            "xi": float(xi_fit),
            "sigma": float(sigma_fit),
        }

    return result

def _surface_index(z_position, positions_scoring):
    """
    Index (0-based) of the scoring surface at `z_position`, or None if no surface is at that position.

    Args:
        z_position: Scoring-surface position (same units as `positions_scoring`).
        positions_scoring: Scoring-surface positions [cm], in beam order.

    Returns:
        Integer index or None.
    """
    positions = np.asarray(positions_scoring, dtype=float)
    hits = np.flatnonzero(np.isclose(positions, float(z_position), rtol=0, atol=1e-9))
    return int(hits[0]) if hits.size else None


def energy_fit_function_for_surface(z_position, positions_scoring, ripple_filters):
    """
    Choose the energy-loss fit for a surface: Landau-Gaussian (`langau_curve`) for the surfaces before the contribution that contains the ripple filters (or when there are no ripple filters), symmetric triangular from that contribution on.

    Args:
        z_position: Scoring-surface position (same units as `positions_scoring`).
        positions_scoring: Scoring-surface positions [cm], in beam order.
        ripple_filters: False/None for no ripple filters; True for ripple filters in the second contribution (the original configuration); an integer k >= 1 for ripple filters in contribution k (the material between surface k-1 and surface k).

    Returns:
        Fit function (callable).
    """
    contribution = ripple_contribution_from_flag(ripple_filters)
    if contribution is None:
        return langau_curve
    index = _surface_index(z_position, positions_scoring)
    if index is not None and index < contribution - 1:
        return langau_curve
    return triangular_symmetric_curve


def energy_fit_function_for_surface_diff(z_position, positions_scoring, ripple_filters):
    """
    Same choice as `energy_fit_function_for_surface`, used for the energy-loss variation between surfaces: the symmetric triangular fit is used only at the surface that closes the contribution containing the ripple filters.

    Args:
        z_position: Scoring-surface position (same units as `positions_scoring`).
        positions_scoring: Scoring-surface positions [cm], in beam order.
        ripple_filters: False/None for no ripple filters; True for ripple filters in the second contribution; an integer k >= 1 for ripple filters in contribution k.

    Returns:
        Fit function (callable).
    """
    contribution = ripple_contribution_from_flag(ripple_filters)
    if contribution is None:
        return langau_curve
    if _surface_index(z_position, positions_scoring) == contribution - 1:
        return triangular_symmetric_curve
    return langau_curve


########
# 4. Helpers for the 3D plots and Twiss parameters analysis
########################################

def compute_kde_surface(x, y, xlim, ylim, gridsize = 100):
    """
    Gaussian-KDE density evaluated on a regular grid.

    Args:
        x: 1D array of abscissa values.
        y: Ordinate values.
        xlim: See the function body; the default is shown below.
        ylim: See the function body; the default is shown below.
        gridsize: Number of grid points per axis. Default: 100.

    Returns:
        (X, Y, Z) grids, or (None, None, None) on failure.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)
    mask &= (x >= xlim[0]) & (x <= xlim[1])
    mask &= (y >= ylim[0]) & (y <= ylim[1])

    x = x[mask]
    y = y[mask]

    if len(x) < 5:
        return None, None, None

    xx = np.linspace(xlim[0], xlim[1], gridsize)
    yy = np.linspace(ylim[0], ylim[1], gridsize)
    X, Y = np.meshgrid(xx, yy)

    kde = gaussian_kde(np.vstack([x, y]))
    Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)

    return X, Y, Z


def twiss_ellipse_residuals(params, x, xp):
    """
    Residuals of the Twiss ellipse equation gamma x^2 + 2 alpha x x' + beta x'^2 - epsilon.

    Args:
        params: Parameter dict.
        x: 1D array of abscissa values.
        xp: Angular coordinate [mrad].

    Returns:
        Residual array.
    """
    alpha, beta, epsilon = params

    beta = float(beta)
    epsilon = float(epsilon)

    if beta <= 0 or epsilon <= 0:
        # penalizza fortemente soluzioni non fisiche
        return np.ones_like(x) * 1e6

    gamma = (1.0 + alpha**2) / beta

    return gamma * x**2 + 2.0 * alpha * x * xp + beta * xp**2 - epsilon


def fit_twiss_snyder_global(x, xp, p0=None, center_data=False):
    """
    Fit a Twiss ellipse to a phase-space point cloud (Courant-Snyder parametrisation).

    Args:
        x: 1D array of abscissa values.
        xp: Angular coordinate [mrad].
        p0: See the function body; the default is shown below. Default: None.
        center_data: Subtract the mean before computing the Twiss parameters. Default: False.

    Returns:
        (alpha, beta, gamma, epsilon, x0, xp0).
    """
    x = np.asarray(x, dtype=float)
    xp = np.asarray(xp, dtype=float)

    mask = np.isfinite(x) & np.isfinite(xp)
    x = x[mask]
    xp = xp[mask]

    #if len(x) < 6:
    #    raise ValueError("Not enough valid points for Twiss fit.")

    if center_data:
        x0 = float(np.mean(x))
        xp0 = float(np.mean(xp))
        x_fit = x - x0
        xp_fit = xp - xp0
    else:
        x0 = 0.0
        xp0 = 0.0
        x_fit = x.copy()
        xp_fit = xp.copy()

    if p0 is None:
        x_abs = np.max(np.abs(x_fit)) if len(x_fit) else 1.0
        xp_abs = np.max(np.abs(xp_fit)) if len(xp_fit) else 1.0

        alpha0 = 0.0
        beta0 = max(x_abs / max(xp_abs, 1e-6), 1e-3)
        epsilon0 = max(x_abs**2 / max(beta0, 1e-6), 1e-6)

        p0 = np.array([alpha0, beta0, epsilon0], dtype=float)

    lower_bounds = np.array([-np.inf, 1e-12, 1e-12], dtype=float)
    upper_bounds = np.array([ np.inf,  np.inf,  np.inf], dtype=float)

    res = least_squares(
        fun=twiss_ellipse_residuals,
        x0=p0,
        args=(x_fit, xp_fit),
        bounds=(lower_bounds, upper_bounds),
        max_nfev=20000
    )

    alpha_fit, beta_fit, epsilon_fit = res.x
    gamma_fit = (1.0 + alpha_fit**2) / beta_fit

    return alpha_fit, beta_fit, gamma_fit, epsilon_fit, x0, xp0


def contour_area(contour):
    """
    Area of a closed contour (shoelace formula).

    Args:
        contour: See the function body; the default is shown below.

    Returns:
        Area (float).
    """
    contour = np.asarray(
        contour,
        dtype=float,
    )

    if contour.ndim != 2 or contour.shape[0] < 3:
        return 0.0

    x = contour[:, 1]
    y = contour[:, 0]

    return 0.5 * abs(
        np.dot(x, np.roll(y, -1))
        - np.dot(y, np.roll(x, -1))
    )


def twiss_from_phase_space_data(
    x,
    xp,
    center_data=True,
):
    """
    Compute Twiss parameters directly from the particles in a phase-space region.

    Args:
        x: 1D array of abscissa values.
        xp: Angular coordinate [mrad].
        center_data: Subtract the mean before computing the Twiss parameters. Default: True.

    Returns:
        Dict with alpha, beta, gamma, epsilon, centre and covariance terms.
    """

    x = np.asarray(
        x,
        dtype=float,
    )

    xp = np.asarray(
        xp,
        dtype=float,
    )

    valid_mask = (
        np.isfinite(x)
        & np.isfinite(xp)
    )

    x = x[valid_mask]
    xp = xp[valid_mask]

    if x.size < 3:
        raise ValueError(
            "At least three finite points are required "
            "to calculate Twiss parameters."
        )

    if center_data:
        x0 = float(np.mean(x))
        xp0 = float(np.mean(xp))
    else:
        x0 = 0.0
        xp0 = 0.0

    x_centered = x - x0
    xp_centered = xp - xp0

    sigma_xx = float(
        np.mean(x_centered**2)
    )

    sigma_xpxp = float(
        np.mean(xp_centered**2)
    )

    sigma_xxp = float(
        np.mean(
            x_centered
            * xp_centered
        )
    )

    determinant = (
        sigma_xx
        * sigma_xpxp
        - sigma_xxp**2
    )

    if determinant <= 0.0:
        raise ValueError(
            "Non-positive covariance determinant; "
            "cannot calculate physical emittance."
        )

    epsilon = float(
        np.sqrt(determinant)
    )

    beta = float(
        sigma_xx / epsilon
    )

    alpha = float(
        -sigma_xxp / epsilon
    )

    gamma = float(
        sigma_xpxp / epsilon
    )

    gamma_cs = float(
        (1.0 + alpha**2) / beta
    )

    return {
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "gamma_cs": gamma_cs,
        "epsilon": epsilon,
        "x0": x0,
        "xp0": xp0,
        "sigma_xx": sigma_xx,
        "sigma_xpxp": sigma_xpxp,
        "sigma_xxp": sigma_xxp,
        "n_selected": int(x.size),
    }


def apply_twiss_ellipse_mask(
    x,
    xp,
    alpha,
    beta,
    epsilon,
    x0=0.0,
    xp0=0.0,
    level=1.0,
):
    """
    Boolean mask of the points inside a Twiss ellipse scaled by `level`.

    Args:
        x: 1D array of abscissa values.
        xp: Angular coordinate [mrad].
        alpha: Twiss alpha.
        beta: Twiss beta (mm/mrad).
        epsilon: Ellipse area parameter [mm*mrad].
        x0: See the function body; the default is shown below. Default: 0.0.
        xp0: See the function body; the default is shown below. Default: 0.0.
        level: See the function body; the default is shown below. Default: 1.0.

    Returns:
        Boolean array.
    """

    x = np.asarray(
        x,
        dtype=float,
    )

    xp = np.asarray(
        xp,
        dtype=float,
    )

    if beta <= 0.0:
        raise ValueError(
            "beta must be positive."
        )

    if epsilon <= 0.0:
        raise ValueError(
            "epsilon must be positive."
        )

    if level <= 0.0:
        raise ValueError(
            "level must be positive."
        )

    gamma = (
        1.0 + alpha**2
    ) / beta

    dx = x - x0
    dxp = xp - xp0

    ellipse_quantity = (
        gamma * dx**2
        + 2.0 * alpha * dx * dxp
        + beta * dxp**2
    )

    valid_mask = (
        np.isfinite(x)
        & np.isfinite(xp)
    )

    ellipse_mask = (
        ellipse_quantity
        <= level * epsilon
    )

    return (
        valid_mask
        & ellipse_mask
    )


def twiss_statistics_after_ellipse_cut(
    x,
    xp,
    ellipse_alpha,
    ellipse_beta,
    ellipse_epsilon,
    ellipse_x0=0.0,
    ellipse_xp0=0.0,
    ellipse_level=1.0,
):
    """
    Cut a point cloud with a Twiss ellipse and compute the Twiss parameters of the remaining particles.

    Args:
        x: 1D array of abscissa values.
        xp: Angular coordinate [mrad].
        ellipse_alpha: See the function body; the default is shown below.
        ellipse_beta: See the function body; the default is shown below.
        ellipse_epsilon: See the function body; the default is shown below.
        ellipse_x0: See the function body; the default is shown below. Default: 0.0.
        ellipse_xp0: See the function body; the default is shown below. Default: 0.0.
        ellipse_level: See the function body; the default is shown below. Default: 1.0.

    Returns:
        Dict of statistics.
    """

    x = np.asarray(
        x,
        dtype=float,
    )

    xp = np.asarray(
        xp,
        dtype=float,
    )

    mask = apply_twiss_ellipse_mask(
        x=x,
        xp=xp,
        alpha=ellipse_alpha,
        beta=ellipse_beta,
        epsilon=ellipse_epsilon,
        x0=ellipse_x0,
        xp0=ellipse_xp0,
        level=ellipse_level,
    )

    x_selected = x[mask]
    xp_selected = xp[mask]

    statistics = twiss_from_phase_space_data(
        x_selected,
        xp_selected,
        center_data=True,
    )

    statistics["mask"] = mask
    statistics["n_total"] = int(x.size)
    statistics["fraction_selected"] = float(
        x_selected.size / x.size
    ) if x.size > 0 else np.nan

    return statistics

########################################
# 5. Functions for 1D, 2D and 3D plots
########################################

def histogram_limits_for_surface(
    surface_df_masked,
    surface_data_masked_cut,
    ripple_filters,
    particle_type,
    padding_frac=0.06
):
    """
    Compute common axis limits for all histograms of one scoring surface (masked, filtered and cut data) with relative padding.

    Args:
        surface_df_masked: Masked (cleaned) DataFrame of one surface.
        surface_data_masked_cut: Masked data after the additional cut, for one surface.
        ripple_filters: True if the ripple filters are in the beam line.
        particle_type: Particle species, 'proton' or 'carbon ion'.
        padding_frac: See the function body; the default is shown below. Default: 0.06.

    Returns:
        Dict of axis limits per variable.
    """
    cols_main = [
        "x - coordinate",
        "y - coordinate",
        "x_prime",
        "y_prime",
        "theta",
        "delta energy",
    ]

    cols_var = [
        "delta_xp",
        "delta_yp",
        "delta_energy",
    ]

    limits = {"main": {}, "var": {}}

    for col in cols_main:
        if col in surface_df_masked.columns:
            df = surface_df_masked
        else:
            continue

        binning = make_auto_binning_from_dataframe(surface_df_masked, column=col)

        res = get_histogram_and_fit(
            surface_df_masked,
            column=col,
            ripple_filters = ripple_filters,
            particle_type= particle_type,
            fit_kind=None,
            binning=binning
        )

        hist = res["hist"]
        edges = res["edges"]

        if edges.size < 2 or hist.size == 0:
            continue

        xmin = float(edges[0])
        xmax = float(edges[-1])
        ymax = float(np.max(hist)) if np.max(hist) > 0 else 1.0
        dx = xmax - xmin if xmax > xmin else 1.0

        limits["main"][col] = {
            "xlim": (xmin - padding_frac * dx, xmax + padding_frac * dx),
            "ylim": (0.0, ymax + padding_frac * ymax),
        }

    for col in cols_var:
        if col not in surface_data_masked_cut.columns:
            continue

        binning = make_auto_binning_from_dataframe(surface_data_masked_cut, column=col)

        res = get_histogram_and_fit(
            surface_data_masked_cut,
            column=col,
            ripple_filters = ripple_filters,
            particle_type= particle_type,
            fit_kind=None,
            binning=binning
        )

        hist = res["hist"]
        edges = res["edges"]

        if edges.size < 2 or hist.size == 0:
            continue

        xmin = float(edges[0])
        xmax = float(edges[-1])
        ymax = float(np.max(hist)) if np.max(hist) > 0 else 1.0
        dx = xmax - xmin if xmax > xmin else 1.0

        limits["var"][col] = {
            "xlim": (xmin - padding_frac * dx, xmax + padding_frac * dx),
            "ylim": (0.0, ymax + padding_frac * ymax),
        }

    return limits


def plot_histograms_surface(
    surface_df_masked,
    surface_data_masked_cut,
    z_position,
    theta_peak,
    A,
    B,
    sigma,
    label,
    ripple_filters,
    particle_type,
    positions_scoring,
    show=True,
    axis_limits=None,
    bar_fits=None,
):
    """
    Plot all histograms and fits of one scoring surface (x, y, x', y', theta, energy loss) for masked/filtered data, optionally with bar-of-charge fits.

    Args:
        surface_df_masked: Masked (cleaned) DataFrame of one surface.
        surface_df_filtered: Filtered DataFrame of one surface.
        surface_data_masked_cut: Masked data after the additional cut, for one surface.
        z_position: Scoring-surface position (same units as `scoring_surface`).
        theta_peak: See the function body; the default is shown below.
        A: See the function body; the default is shown below.
        B: See the function body; the default is shown below.
        sigma: Standard deviation.
        label: Text label of the dataset (logs and plot titles).
        ripple_filters: True if the ripple filters are in the beam line.
        particle_type: Particle species, 'proton' or 'carbon ion'.
        positions_scoring: Scoring-surface positions [cm], in beam order.
        show: If True, display the figure(s) immediately. Default: True.
        axis_limits: Optional dict of axis limits. Default: None.
        binning: Binning dict from `make_auto_binning_from_dataframe`; built automatically if None. Default: None.
        bar_fits: See the function body; the default is shown below. Default: None.

    Returns:
        Dict with the plotted data (histograms, edges, centers, data) of the surface.
    """
    def set_ylim_from_res(ax, res, safety_factor=1.10):
        hist = np.asarray(res["hist"], dtype=float)
        yfit = res.get("yfit")

        ymax_hist = float(np.max(hist)) if hist.size else 0.0
        ymax_fit = 0.0

        if yfit is not None:
            yfit = np.asarray(yfit, dtype=float)
            finite_y = yfit[np.isfinite(yfit)]

            if finite_y.size:
                ymax_fit = float(np.max(finite_y))

        ax.set_ylim(
            0.0,
            safety_factor * max(ymax_hist, ymax_fit, 1.0),
        )
        
    def set_xlim_from_fit(ax, res, margin=0.05):
            """
            Limiti di visualizzazione:
            intervallo di xfit + margine su ciascun lato.

            Fallback agli edges dell'istogramma se xfit
            è assente o non definisce un intervallo.
            """
            xfit = res.get("xfit")

            if xfit is None:
                xs = np.array([], dtype=float)
            else:
                xs = np.asarray(xfit, dtype=float).ravel()
                xs = xs[np.isfinite(xs)]

            if xs.size < 2 or np.ptp(xs) <= 0:
                xs = np.asarray(
                    res["edges"],
                    dtype=float,
                ).ravel()

                xs = xs[np.isfinite(xs)]

            if xs.size < 2 or np.ptp(xs) <= 0:
                raise ValueError(
                    "Impossibile determinare un intervallo X valido."
                )

            xmin = float(np.min(xs))
            xmax = float(np.max(xs))

            padding = margin * (xmax - xmin)

            ax.set_xlim(
                xmin - padding,
                xmax + padding,
            )

    def set_safe_ylim_from_ax(ax, margin=0.10):
        ymax = 0.0

        for line in ax.lines:
            values = np.asarray(
                line.get_ydata(),
                dtype=float,
            )
            values = values[np.isfinite(values)]

            if values.size:
                ymax = max(ymax, float(np.max(values)))

        for patch in ax.patches:
            if hasattr(patch, "get_height"):
                height = float(patch.get_height())

                if np.isfinite(height):
                    ymax = max(ymax, height)

        ax.set_ylim(
            0.0,
            max(ymax, 1.0) * (1.0 + margin),
        )

    def finish_histogram(
        ax,
        res,
        title,
        xlabel,
        group="main",
    ):
        ax.set_title(
            title,
            fontsize=22,
            fontweight="bold",
        )

        ax.set_xlabel(
            xlabel,
            fontsize=16,
            fontweight="bold",
        )

        ax.set_ylabel(
            "Counts",
            fontsize=16,
            fontweight="bold",
        )

        ax.grid(
            axis="y",
            alpha=0.5,
        )

        ax.legend()

        set_xlim_from_fit(
            ax,
            res,
            margin=0.05,
        )

        set_ylim_from_res(
            ax,
            res,
        )

    def get_standard_result(df, column, fit_kind):
        return get_histogram_and_fit(
            df,
            column,
            ripple_filters=ripple_filters,
            particle_type=particle_type,
            fit_kind=fit_kind,
            binning=make_auto_binning_from_dataframe(
                df,
                column=column,
            ),
        )

    def get_transverse_result(column, key):
        if bar_fits is None:
            return get_standard_result(
                surface_df_masked,
                column,
                "gaussian",
            )

        if key not in bar_fits:
            raise KeyError(
                f"bar_fits is missing the transverse fit {key!r}."
            )

        fit = bar_fits[key]

        required = (
            "edges",
            "counts",
            "yfit",
            "width",
            "sigma_gaussian",
        )

        missing = [
            name for name in required
            if name not in fit
        ]

        if missing:
            raise KeyError(
                f"bar_fits[{key!r}] is missing keys: {missing}."
            )

        edges = np.asarray(fit["edges"], dtype=float)
        counts = np.asarray(fit["counts"], dtype=float)
        expected = np.asarray(fit["yfit"], dtype=float)

        if (
            edges.ndim != 1
            or counts.ndim != 1
            or expected.ndim != 1
            or edges.size != counts.size + 1
            or expected.shape != counts.shape
            or not np.all(np.isfinite(edges))
            or not np.all(np.isfinite(counts))
            or not np.all(np.isfinite(expected))
            or np.any(np.diff(edges) <= 0.0)
            or np.any(counts < 0.0)
            or np.any(expected < 0.0)
        ):
            raise ValueError(
                f"Invalid saved histogram or fit for {key!r}."
            )

        # Check that the saved fit belongs to the supplied dataset.
        data = pd.to_numeric(
            surface_df_masked[column],
            errors="coerce",
        ).to_numpy(dtype=float)

        data = data[np.isfinite(data)]

        current_counts, _ = np.histogram(
            data,
            bins=edges,
        )

        if not np.allclose(
            current_counts,
            counts,
            rtol=0.0,
            atol=1e-8,
        ):
            raise ValueError(
                f"The saved bar fit for {key!r} does not match "
                "surface_df_masked. Pass the fit calculated from "
                "the same surface and the same selected particles."
            )

        return {
            "hist": counts,
            "edges": edges,
            "centers": 0.5 * (edges[:-1] + edges[1:]),
            "data": data,
            "xfit": 0.5 * (edges[:-1] + edges[1:]),
            "yfit": expected,
            "params": fit,
        }

    if len(positions_scoring) == 0:
        raise ValueError("positions_scoring cannot be empty.")

    if bar_fits is not None:
        missing_profiles = [
            key for key in ("x", "y", "xp", "yp")
            if key not in bar_fits
        ]

        if missing_profiles:
            raise KeyError(
                f"Incomplete bar_fits: missing {missing_profiles}."
            )

    main_limits = (
        axis_limits.get("main", {})
        if axis_limits is not None
        else {}
    )

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(17, 24),
    )

    fig.suptitle(
        f"Histograms regarding the scoring surface "
        f"at {z_position} cm in {label}",
        fontsize=22,
        fontweight="bold"
    )

    axes = axes.flatten()

    # ------------------------------------------------------------
    # Main transverse distributions: X, Y, X', Y'.
    # ------------------------------------------------------------

    transverse_configs = (
        (
            "x",
            "x - coordinate",
            "Distribution of X",
            "X [mm]",
            "blue",
            "red",
            "x data",
            "mm",
        ),
        (
            "y",
            "y - coordinate",
            "Distribution of Y",
            "Y [mm]",
            "green",
            "red",
            "y data",
            "mm",
        ),
        (
            "xp",
            "x_prime",
            "Distribution of X'",
            "X' [mrad]",
            "red",
            "black",
            "x' data",
            "mrad",
        ),
        (
            "yp",
            "y_prime",
            "Distribution of Y'",
            "Y' [mrad]",
            "purple",
            "black",
            "y' data",
            "mrad",
        ),
    )

    for ax, config in zip(
        axes[:4],
        transverse_configs,
    ):
        (
            key,
            column,
            title,
            xlabel,
            histogram_color,
            fit_color,
            data_label,
            unit,
        ) = config

        res = get_transverse_result(column, key)

        ax.hist(
            res["data"],
            bins=res["edges"],
            density=False,
            color=histogram_color,
            alpha=0.7,
            label=data_label,
        )

        if bar_fits is not None:
            params_fit = res["params"]

            fit_label = (
                "Bar–Gaussian fit\n"
                f"W = {params_fit['width']:.4g} {unit}; "
                f"sigma G = "
                f"{params_fit['sigma_gaussian']:.4g} {unit}"
            )

            # These are expected counts integrated in each bin.
            ax.stairs(
                res["yfit"],
                res["edges"],
                color=fit_color,
                linewidth=2,
                label=fit_label,
            )

        elif res["xfit"] is not None:
            ax.plot(
                res["xfit"],
                res["yfit"],
                color=fit_color,
                linewidth=2,
                label="Gaussian fit",
            )

        finish_histogram(
            ax,
            res,
            title,
            xlabel,
        )
        

    # ------------------------------------------------------------
    # Theta: unchanged fit model.
    # ------------------------------------------------------------

    res_theta = get_standard_result(
        surface_df_masked,
        "theta",
        "theta",
    )

    axes[4].hist(
        res_theta["data"],
        bins=res_theta["edges"],
        density=False,
        color="cyan",
        alpha=0.7,
        label="theta data",
    )

    if res_theta["xfit"] is not None:
        axes[4].plot(
            res_theta["xfit"],
            res_theta["yfit"],
            "r-",
            label="LinGaus + 1/theta^4 fit",
        )

        params_theta = res_theta["params"]

        A_fit = params_theta["A"]
        sigma_fit = params_theta["sigma"]
        B_fit = params_theta["B"]
        theta_peak_fit = params_theta["theta_peak"]

        xs = np.asarray(
            res_theta["xfit"],
            dtype=float,
        )

        A_use = A if A is not None else A_fit
        sigma_use = (
            sigma if sigma is not None else sigma_fit
        )

        if (
            A_use is not None
            and sigma_use is not None
            and np.isfinite(float(sigma_use))
            and float(sigma_use) > 0.0
        ):
            ys_gauss = (
                float(A_use)
                * xs
                * np.exp(
                    -xs**2
                    / (2.0 * float(sigma_use)**2)
                )
            )

            axes[4].plot(
                xs,
                ys_gauss,
                "g--",
                label="Linear Gaussian only",
            )

        B_use = B if B is not None else B_fit
        theta_peak_use = (
            theta_peak
            if theta_peak is not None
            else theta_peak_fit
        )

        if theta_peak_use is not None and B_use is not None:
            mask_tail = xs >= max(
                float(theta_peak_use) * 1.5,
                1e-9,
            )

            xs_tail = xs[mask_tail]

            if xs_tail.size:
                ys_tail = (
                    float(B_use)
                    / np.maximum(xs_tail, 1e-12)**4
                )

                axes[4].plot(
                    xs_tail,
                    ys_tail,
                    "m-.",
                    label="1/theta^4 only",
                )

    axes[4].set_title("Distribution of theta", fontsize=22, fontweight="bold")
    axes[4].set_xlabel("Theta [mrad]", fontsize=16, fontweight="bold")
    axes[4].set_ylabel("Counts", fontsize=16, fontweight="bold")
    axes[4].grid(axis="y", alpha=0.5)
    axes[4].legend()

    
    set_xlim_from_fit(
        axes[4],
        res_theta,
        margin=0.05,
    )

    set_safe_ylim_from_ax(axes[4])

    # ------------------------------------------------------------
    # Energy-model selection: unchanged logic.
    # ------------------------------------------------------------

    is_first_surface = np.isclose(
        z_position,
        positions_scoring[0],
        rtol=0.0,
        atol=1e-9,
    )

    is_second_surface = (
        len(positions_scoring) > 1
        and np.isclose(
            z_position,
            positions_scoring[1],
            rtol=0.0,
            atol=1e-9,
        )
    )

    if ripple_filters and not is_first_surface:
        energy_fit_kind_int = "triangular_symmetric"
        energy_fit_label_int = "Triangular symmetric fit"
    else:
        energy_fit_kind_int = "langau"
        energy_fit_label_int = "Langau fit"

    if ripple_filters and is_second_surface:
        energy_fit_kind_diff = "triangular_symmetric"
        energy_fit_label_diff = "Triangular symmetric fit"
    else:
        energy_fit_kind_diff = "langau"
        energy_fit_label_diff = "Langau fit"

    # ------------------------------------------------------------
    # Main energy distribution.
    # ------------------------------------------------------------

    res_de = get_standard_result(
        surface_df_masked,
        "delta energy",
        energy_fit_kind_int,
    )

    print("\n--- Delta energy diagnostic ---")
    print("Range binning:", res_de["binning"]["range"])
    print(
        "Primo e ultimo edge:",
        res_de["edges"][0],
        res_de["edges"][-1],
    )

    energy_data = np.asarray(
        res_de["data"],
        dtype=float,
    )

    if energy_data.size:
        print("Min dato:", np.min(energy_data))
        print("Max dato:", np.max(energy_data))
    else:
        print("No finite energy data.")

    print("Numero bin:", len(res_de["hist"]))
    print(
        "Numero bin non vuoti:",
        np.count_nonzero(res_de["hist"]),
    )

    axes[5].hist(
        res_de["data"],
        bins=res_de["edges"],
        density=False,
        color="orange",
        alpha=0.7,
        label="delta energy data",
    )

    if res_de["xfit"] is not None:
        axes[5].plot(
            res_de["xfit"],
            res_de["yfit"],
            "r-",
            label=energy_fit_label_int,
        )

    finish_histogram(
        axes[5],
        res_de,
        "Distribution of delta energy",
        "Delta energy [MeV]",
    )

    fig.tight_layout(
        rect=[0, 0.03, 1, 0.95],
    )

    if show:
        plt.show()

    # ------------------------------------------------------------
    # Variation histograms: unchanged fit models.
    # ------------------------------------------------------------

    fig2, axes2 = plt.subplots(
        1,
        4,
        figsize=(25, 7),
    )

    fig2.suptitle(
        f"Variation histograms regarding the scoring surface "
        f"at {z_position} cm in {label}",
        fontsize=22,
        fontweight="bold"
    )

    axes2 = axes2.flatten()

    variation_configs = (
        (
            "delta_xp",
            "gaussian",
            "Distribution of variation of X'",
            "delta X' [mrad]",
            "red",
            "black",
            "delta x prime data",
            "Gaussian fit",
        ),
        (
            "delta_yp",
            "gaussian",
            "Distribution of variation of Y'",
            "delta Y' [mrad]",
            "purple",
            "black",
            "delta y prime data",
            "Gaussian fit",
        ),
        (
            "delta_theta",
            "theta",
            "Distribution of variation of theta",
            "delta theta [mrad]",
            "blue",
            "black",
            "delta theta data",
            "LinGauss fit",
        ),
        (
            "delta_energy",
            energy_fit_kind_diff,
            "Distribution of variation of energy",
            "Variation of delta energy [MeV]",
            "orange",
            "red",
            "delta energy data",
            energy_fit_label_diff,
        ),
    )

    for ax, config in zip(
        axes2,
        variation_configs,
    ):
        (
            column,
            fit_kind,
            title,
            xlabel,
            histogram_color,
            fit_color,
            data_label,
            fit_label,
        ) = config

        res = get_standard_result(
            surface_data_masked_cut,
            column,
            fit_kind,
        )

        ax.hist(
            res["data"],
            bins=res["edges"],
            density=False,
            color=histogram_color,
            alpha=0.7,
            label=data_label,
        )

        if res["xfit"] is not None:
            ax.plot(
                res["xfit"],
                res["yfit"],
                color=fit_color,
                linewidth=2,
                label=fit_label,
            )


        finish_histogram(
            ax,
            res,
            title,
            xlabel,
            group="var",
        )

    fig2.tight_layout(
        rect=[0, 0.03, 1, 0.95],
        w_pad=0.8,
    )

    if show:
        plt.show()

    return fig, fig2


def build_histogram_frames(
    stored_surface_plots,
    surface_df_masked,
    surface_data_masked_cut,
    ripple_filters, 
    particle_type,
    positions_scoring
):
    """
    Render the stored surface plots as PNG frames for a slider.

    Args:
        stored_surface_plots: List of stored per-surface histogram data.
        surface_df_masked: Masked (cleaned) DataFrame of one surface.
        surface_df_filtered: Filtered DataFrame of one surface.
        surface_data_masked_cut: Masked data after the additional cut, for one surface.
        ripple_filters: True if the ripple filters are in the beam line.
        particle_type: Particle species, 'proton' or 'carbon ion'.
        positions_scoring: Scoring-surface positions [cm], in beam order.

    Returns:
        (frames, options).
    """
    frames_main = []
    frames_var = []

    axis_limits = histogram_limits_for_surface(
        surface_df_masked,
        surface_data_masked_cut,
        ripple_filters = ripple_filters,
        particle_type= particle_type
    )

    for item in stored_surface_plots:
        fig1, fig2 = plot_histograms_surface(
            surface_df_masked=item["surface_df_masked"],
            surface_data_masked_cut=item["surface_data_masked_cut"],
            z_position=item["z_position"],
            theta_peak=item.get("theta_peak", None),
            A=item.get("A", None),
            B=item.get("B", None),
            sigma=item.get("sigma", None),
            label=item.get("label", "Dataset"),
            ripple_filters=ripple_filters,
            particle_type= particle_type,
            positions_scoring=positions_scoring,
            show=False,
            axis_limits=axis_limits,
            bar_fits=item.get("bar_fits"),
        )

        frames_main.append(fig_to_png_bytes(fig1))
        frames_var.append(fig_to_png_bytes(fig2))

    return frames_main, frames_var


def show_surface_plots_slider(stored_surface_plots,  surface_df_masked, surface_df_filtered, surface_data_masked_cut, ripple_filters, particle_type, positions_scoring,show = True):
    """
    Show the per-surface histogram plots with an interactive slider (notebook widgets).

    Args:
        stored_surface_plots: List of stored per-surface histogram data.
        surface_df_masked: Masked (cleaned) DataFrame of one surface.
        surface_df_filtered: Filtered DataFrame of one surface.
        surface_data_masked_cut: Masked data after the additional cut, for one surface.
        ripple_filters: True if the ripple filters are in the beam line.
        particle_type: Particle species, 'proton' or 'carbon ion'.
        positions_scoring: Scoring-surface positions [cm], in beam order.
        show: If True, display the figure(s) immediately. Default: True.

    Returns:
        Frames and options used by the slider.
    """
    frames_main, frames_var = build_histogram_frames(stored_surface_plots, surface_df_masked, surface_data_masked_cut, ripple_filters,particle_type, positions_scoring=positions_scoring)

    options = [(f"{item['z_position']} cm", i) for i, item in enumerate(stored_surface_plots)]

    if not show: 
        return{"frames_main": frames_main,
               "frames_var": frames_var,
               "options":options}
    
    slider = widgets.SelectionSlider(
        options=options,
        description='Surface',
        continuous_update=True
    )

    img1 = widgets.Image(
        value=frames_main[0],
        format='png',
        layout=widgets.Layout(width='900px', height='720px')
    )

    img2 = widgets.Image(
        value=frames_var[0],
        format='png',
        layout=widgets.Layout(width='900px', height='300px')
    )

    def update(change=None):
        idx = slider.value
        img1.value = frames_main[idx]
        img2.value = frames_var[idx]

    slider.observe(update, names='value')
    update()

    display(widgets.VBox([slider, img1, img2]))

    return {"frames_main": frames_main,
            "frames_var": frames_var,
            "options":options
            }


def get_density_colors(x, y):
    """
    Subsample a point cloud and compute a Gaussian-KDE density per point, for colour-coded scatter plots.

    Args:
        x: 1D array of abscissa values.
        y: Ordinate values.

    Returns:
        (x, y, density) arrays.
    """
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) == 0:
        return x, y, np.array([])

    xy = np.vstack([x, y])
    z = gaussian_kde(xy)(xy)
    idx = z.argsort()
    return x[idx], y[idx], z[idx]

def set_zoom_limits(ax_ins, x, y, zoom_frac):
    """
    Set the limits of an inset axis around the data according to the zoom fraction.

    Args:
        ax_ins: See the function body; the default is shown below.
        x: 1D array of abscissa values.
        y: Ordinate values.
        zoom_frac: See the function body; the default is shown below.

    Returns:
        None (modifies the axis).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    if len(x) == 0 or len(y) == 0:
        return

    x0 = np.median(x)
    y0 = np.median(y)

    dx = np.nanmax(x) - np.nanmin(x)
    dy = np.nanmax(y) - np.nanmin(y)

    if dx == 0:
        dx = 1.0
    if dy == 0:
        dy = 1.0

    half_x = 0.5 * zoom_frac * dx
    half_y = 0.5 * zoom_frac * dy

    ax_ins.set_xlim(x0 - half_x, x0 + half_x)
    ax_ins.set_ylim(y0 - half_y, y0 + half_y)


def plot_distribution(
    surface_df_original,
    surface_df_filtered,
    z_pos,
    results_filtered,
    show=True,
):
    """
    Plot the phase-space distributions (x-x', y-y') of one scoring surface, original versus filtered data.

    Args:
        surface_df_original: See the function body; the default is shown below.
        surface_df_filtered: Filtered DataFrame of one surface.
        z_pos: Position along the beam line.
        label: Text label of the dataset (logs and plot titles).
        results_filtered: List of per-surface result dicts of the filtered data.
        show: If True, display the figure(s) immediately. Default: True.
        axis_limits: Optional dict of axis limits. Default: None.

    Returns:
        Matplotlib Figure.
    """
    alpha_stat_x = float(results_filtered["alpha_x"])
    beta_stat_x = float(results_filtered["beta_x"])
    epsilon_stat_x = float(results_filtered["emittance_x"])

    alpha_stat_y = float(results_filtered["alpha_y"])
    beta_stat_y = float(results_filtered["beta_y"])
    epsilon_stat_y = float(results_filtered["emittance_y"])

    x_stat_ellipse_x, y_stat_ellipse_x = twiss_ellipse_points(
        alpha=alpha_stat_x,
        beta=beta_stat_x,
        epsilon=epsilon_stat_x,
        x0=0.0,
        xp0=0.0,
        npts=600
    )

    x_stat_ellipse_y, y_stat_ellipse_y = twiss_ellipse_points(
        alpha=alpha_stat_y,
        beta=beta_stat_y,
        epsilon=epsilon_stat_y,
        x0=0.0,
        xp0=0.0,
        npts=600
    )

    fig, axes = plt.subplots(2, 2, figsize=(20, 20))
    fig.suptitle(f'Distributions regarding the scoring surface at {z_pos} cm', fontsize=22, fontweight="bold")

    plot_df_filtered = surface_df_filtered.sample(
        n=min(len(surface_df_filtered), 25000),
        random_state=42
    )
    plot_df_original = surface_df_original.sample(
        n=min(len(surface_df_original), 25000),
        random_state=42
    )

    # =========================
    # X vs X'
    # =========================
    axes[0, 0].set_title("Phase space X vs X'", fontsize=22, fontweight="bold")
    axes[0, 0].set_xlabel("X [mm]", fontsize=16, fontweight="bold")
    axes[0, 0].set_ylabel("X' [mrad]", fontsize=16, fontweight="bold")
    axes[0, 0].grid(True, linestyle='--')
    axes[0, 0].set_xlim(-50, 50)
    axes[0, 0].set_ylim(-50, 50)
    axes[0, 0].set_aspect('equal')

    axes[0, 0].scatter(
        plot_df_original['x - coordinate'].values,
        plot_df_original['x_prime'].values,
        c='0.8',
        s=5,
        alpha=0.5,
        label='Original dataset'
    )

    x_c, x_prime_c, z_c = get_density_colors(
        plot_df_filtered['x - coordinate'].values,
        plot_df_filtered['x_prime'].values
    )

    if len(z_c) > 0:
        axes[0, 0].scatter(
            x_c, x_prime_c,
            c=z_c,
            s=5,
            cmap='viridis',
            label='Filtered dataset'
        )

    axes[0, 0].plot(
        x_stat_ellipse_x,
        y_stat_ellipse_x,
        color="tab:red",
        lw=2.2,
        ls="-",
        alpha=0.9,
        label="Twiss ellipse"
    )

    axes[0, 0].legend(loc='upper left', markerscale=2)

    ax_ins = inset_axes(axes[0, 0], width="35%", height="35%", loc="upper right")
    ax_ins.scatter(x_c, x_prime_c, c=z_c, s=5, cmap='viridis')
    ax_ins.plot(
        x_stat_ellipse_x,
        y_stat_ellipse_x,
        color="tab:red",
        lw=2.2,
        ls="-",
        alpha=0.9
    )
    set_zoom_limits(
        ax_ins,
        np.concatenate([x_c, x_stat_ellipse_x]),
        np.concatenate([x_prime_c, y_stat_ellipse_x]),
        zoom_frac=0.25
    )
    ax_ins.grid(True, linestyle='--', alpha=0.4)
    ax_ins.set_xticks([])
    ax_ins.set_yticks([])

    # =========================
    # Y vs Y'
    # =========================
    axes[0, 1].set_title("Phase space Y vs Y'", fontsize=22, fontweight="bold")
    axes[0, 1].set_xlabel("Y [mm]", fontsize=16, fontweight="bold")
    axes[0, 1].set_ylabel("Y' [mrad]", fontsize=16, fontweight="bold")
    axes[0, 1].grid(True, linestyle='--')
    axes[0, 1].set_xlim(-50, 50)
    axes[0, 1].set_ylim(-50, 50)
    axes[0, 1].set_aspect('equal')

    axes[0, 1].scatter(
        plot_df_original['y - coordinate'].values,
        plot_df_original['y_prime'].values,
        c='0.8',
        s=5,
        alpha=0.5,
        label='Original dataset'
    )

    y_c, y_prime_c, z_c = get_density_colors(
        plot_df_filtered['y - coordinate'].values,
        plot_df_filtered['y_prime'].values
    )

    if len(z_c) > 0:
        axes[0, 1].scatter(
            y_c, y_prime_c,
            c=z_c,
            s=5,
            cmap='viridis',
            label='Filtered dataset'
        )

    axes[0, 1].plot(
        x_stat_ellipse_y,
        y_stat_ellipse_y,
        color="tab:red",
        lw=2.2,
        ls="-",
        alpha=0.9,
        label="Twiss ellipse"
    )

    axes[0, 1].legend(loc='upper left', markerscale=2)

    ax_ins = inset_axes(axes[0, 1], width="35%", height="35%", loc="upper right")
    ax_ins.scatter(y_c, y_prime_c, c=z_c, s=5, cmap='viridis')
    ax_ins.plot(
        x_stat_ellipse_y,
        y_stat_ellipse_y,
        color="tab:red",
        lw=2.2,
        ls="-",
        alpha=0.9
    )
    set_zoom_limits(
        ax_ins,
        np.concatenate([y_c, x_stat_ellipse_y]),
        np.concatenate([y_prime_c, y_stat_ellipse_y]),
        zoom_frac=0.25
    )
    ax_ins.grid(True, linestyle='--', alpha=0.4)
    ax_ins.set_xticks([])
    ax_ins.set_yticks([])

    # =========================
    # X' vs Y'
    # =========================
    axes[1, 0].set_title("X' vs Y'", fontsize=22, fontweight="bold")
    axes[1, 0].set_xlabel("X' [mrad]", fontsize=16, fontweight="bold")
    axes[1, 0].set_ylabel("Y' [mrad]", fontsize=16, fontweight="bold")
    axes[1, 0].grid(True, linestyle='--')
    axes[1, 0].set_aspect('equal')
    axes[1, 0].set_xlim(-50, 50)
    axes[1, 0].set_ylim(-50, 50)

    axes[1, 0].scatter(
        plot_df_original['x_prime'].values,
        plot_df_original['y_prime'].values,
        c='0.8',
        s=5,
        alpha=0.25,
        label='Original dataset'
    )

    x_p, y_p, z_p = get_density_colors(
        plot_df_filtered['x_prime'].values,
        plot_df_filtered['y_prime'].values
    )

    axes[1, 0].scatter(
        x_p, y_p,
        c=z_p,
        s=5,
        cmap='cividis',
        label='Filtered dataset'
    )

    axes[1, 0].legend(loc='upper left', markerscale=2)

    ax_ins = inset_axes(axes[1, 0], width="35%", height="35%", loc="upper right")
    ax_ins.scatter(x_p, y_p, c=z_p, s=5, cmap='cividis')
    set_zoom_limits(ax_ins, x_p, y_p, zoom_frac=0.25)
    ax_ins.set_aspect('equal')
    ax_ins.grid(True, linestyle='--', alpha=0.4)
    ax_ins.set_xticks([])
    ax_ins.set_yticks([])

    # =========================
    # X vs Y
    # =========================
    axes[1, 1].set_title('Beam profile', fontsize=22, fontweight="bold")
    axes[1, 1].set_xlabel('X [mm]', fontsize=16, fontweight="bold")
    axes[1, 1].set_ylabel('Y [mm]', fontsize=16, fontweight="bold")
    axes[1, 1].grid(True, linestyle='--')
    axes[1, 1].set_aspect('equal')
    axes[1, 1].set_xlim(-50, 50)
    axes[1, 1].set_ylim(-50, 50)

    axes[1, 1].scatter(
        plot_df_original['x - coordinate'].values,
        plot_df_original['y - coordinate'].values,
        c='0.8',
        s=5,
        alpha=0.5,
        label='Original dataset'
    )

    x_p, y_p, z_p = get_density_colors(
        plot_df_filtered['x - coordinate'].values,
        plot_df_filtered['y - coordinate'].values
    )

    axes[1, 1].scatter(
        x_p, y_p,
        c=z_p,
        s=5,
        cmap='viridis',
        label='Filtered dataset'
    )

    axes[1, 1].legend(loc='upper left', markerscale=2)

    ax_ins = inset_axes(axes[1, 1], width="35%", height="35%", loc="upper right")
    ax_ins.scatter(x_p, y_p, c=z_p, s=5, cmap='viridis')
    set_zoom_limits(ax_ins, x_p, y_p, zoom_frac=0.55)
    ax_ins.set_aspect('equal')
    ax_ins.grid(True, linestyle='--', alpha=0.4)
    ax_ins.set_xticks([])
    ax_ins.set_yticks([])

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    if show:
        plt.show()

    return fig


def build_distribution_frames(stored_distribution_plots, results_filtered):
    """
    Render the stored distribution plots as PNG frames for a slider.

    Args:
        stored_distribution_plots: List of stored per-surface distribution data.
        results_filtered: List of per-surface result dicts of the filtered data.

    Returns:
        List of frames.
    """
    frames = []


    for item, res in zip(stored_distribution_plots, results_filtered):
        fig = plot_distribution(
            item["surface_df_original"],
            item["surface_df_masked"],
            item["z_position"],
            res,
            show=False,
        )

        frames.append(fig_to_png_bytes(fig))
        plt.close(fig)

    return frames


def show_distribution_slider(stored_distribution_plots, results_filtered, show=True):
    """
    Show the distribution plots with an interactive slider.

    Args:
        stored_distribution_plots: List of stored per-surface distribution data.
        results_filtered: List of per-surface result dicts of the filtered data.
        show: If True, display the figure(s) immediately. Default: True.

    Returns:
        Frames and options.
    """
    frames = build_distribution_frames(stored_distribution_plots, results_filtered)

    options = [(f"{item['z_position']} cm", i) for i, item in enumerate(stored_distribution_plots)]

    if not show:
        return {
            "frames_main": frames,
            "options": options
        }

    slider = widgets.SelectionSlider(
        options=options,
        description='Surface',
        continuous_update=True
    )

    img = widgets.Image(
        value=frames[0],
        format='png',
        layout=widgets.Layout(width='850px', height='850px')
    )

    def update(change=None):
        idx = slider.value
        img.value = frames[idx]

    slider.observe(update, names='value')
    update()

    display(widgets.VBox([slider, img]))

    return frames

def build_phase_space_3d_plotly(
    df,
    zpos,
    label="",
    lim=(-50, 50),
    gridsize = 100,
    plane="x_xp"
):
    """
    Build a 3D (x, x', density) Plotly figure of the phase space, with Twiss ellipse information.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        zpos: See the function body; the default is shown below.
        label: Text label of the dataset (logs and plot titles). Default: ''.
        lim: Axis limits (min, max) [mm]. Default: (-50, 50).
        gridsize: Number of grid points per axis. Default: 100.
        plane: Transverse plane ('x' / 'y', or 'xp' / 'yp' for the angular model). Default: 'x_xp'.

    Returns:
        (Plotly figure, Twiss results).
    """
    fig = go.Figure()
    twiss_results = []

    if plane == "x_xp":
        coordinate_column = "x - coordinate"
        angle_column = "x_prime"

        title = (
            f"{label} | z = {zpos} cm | "
            "phase space x-x'"
        )

        xlabel = "x [mm]"
        ylabel = "x' [mrad]"
        colorscale = "Viridis"

    elif plane == "y_yp":
        coordinate_column = "y - coordinate"
        angle_column = "y_prime"

        title = (
            f"{label} | z = {zpos} cm | "
            "phase space y-y'"
        )

        xlabel = "y [mm]"
        ylabel = "y' [mrad]"
        colorscale = "Plasma"

    else:
        raise ValueError(
            f"Invalid plane: {plane}. "
            "Use 'x_xp' or 'y_yp'."
        )

    coordinate_data = pd.to_numeric(
        df[coordinate_column],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    angle_data = pd.to_numeric(
        df[angle_column],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    finite_mask = (
        np.isfinite(coordinate_data)
        & np.isfinite(angle_data)
    )

    coordinate_data = coordinate_data[
        finite_mask
    ]

    angle_data = angle_data[
        finite_mask
    ]

    X, Y, Z = compute_kde_surface(
        coordinate_data,
        angle_data,
        xlim=lim,
        ylim=lim,
        gridsize=gridsize,
    )

    if Z is None:
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title=xlabel,
                yaxis_title=ylabel,
                zaxis_title="Density",
                xaxis=dict(range=[lim[0], lim[1]]),
                yaxis=dict(range=[lim[0], lim[1]])
            ),
            margin=dict(l=0, r=0, t=50, b=0),
            uirevision=f"{label}_{plane}"
        )
        return fig, twiss_results

    zmax = float(np.nanmax(Z))

    fig.add_trace(
        go.Surface(
            x=X,
            y=Y,
            z=Z,
            colorscale=colorscale,
            showscale=True,
            showlegend=False,
            colorbar=dict(title="Density")
        )
    )

    levels = [
        0.90 * zmax,
        0.75 * zmax,
        0.6065 * zmax,
        0.50 * zmax,
        0.10 * zmax
    ]

    level_labels = [
        "90% peak density",
        "75% peak density",
        "60.65% peak density",
        "50% peak density",
        "10% peak density"
    ]
    

    for level, level_label in zip(
        levels,
        level_labels,
    ):
        contours = measure.find_contours(
            Z,
            level=level,
        )

        if not contours:
            print(
                f"WARNING: no contour found for "
                f"{plane}, level {level_label}."
            )
            continue

        contour = max(
            contours,
            key=contour_area,
        )

        rows = contour[:, 0]
        cols = contour[:, 1]

        x_line = np.interp(
            cols,
            np.arange(Z.shape[1]),
            X[0, :],
        )

        xp_line = np.interp(
            rows,
            np.arange(Z.shape[0]),
            Y[:, 0],
        )

        alpha_ellipse, beta_ellipse, gamma_ellipse, epsilon_ellipse, x0_ellipse, xp0_ellipse = (
            fit_twiss_snyder_global(
                x_line,
                xp_line,
                p0=None,
                center_data=True,
            )
        )

        ellipse_x, ellipse_xp = twiss_ellipse_points(
            alpha=alpha_ellipse,
            beta=beta_ellipse,
            epsilon=epsilon_ellipse,
            x0=x0_ellipse,
            xp0=xp0_ellipse,
            npts=600,
        )

        
        masked_twiss = twiss_statistics_after_ellipse_cut(
            x=coordinate_data,
            xp=angle_data,
            ellipse_alpha=alpha_ellipse,
            ellipse_beta=beta_ellipse,
            ellipse_epsilon=epsilon_ellipse,
            ellipse_x0=x0_ellipse,
            ellipse_xp0=xp0_ellipse,
            ellipse_level=1.0,
        )

        fig.add_trace(
            go.Scatter3d(
                x=x_line,
                y=xp_line,
                z=np.full_like(
                    x_line,
                    level,
                ),
                mode="lines",
                showlegend=False,
                line=dict(
                    width=6,
                    color="white",
                ),
            )
        )

        twiss_results.append(
            {
                "level": float(level),
                "label": level_label,
                "plane": plane,

                "ellipse_alpha": float(
                    alpha_ellipse
                ),

                "ellipse_beta": float(
                    beta_ellipse
                ),

                "ellipse_gamma": float(
                    gamma_ellipse
                ),

                "ellipse_epsilon": float(
                    epsilon_ellipse
                ),

                "ellipse_x0": float(
                    x0_ellipse
                ),

                "ellipse_xp0": float(
                    xp0_ellipse
                ),

                "alpha": float(
                    masked_twiss["alpha"]
                ),

                "beta": float(
                    masked_twiss["beta"]
                ),

                "gamma": float(
                    masked_twiss["gamma"]
                ),

                "gamma_cs": float(
                    masked_twiss["gamma_cs"]
                ),

                "epsilon": float(
                    masked_twiss["epsilon"]
                ),

                "x0": float(
                    masked_twiss["x0"]
                ),

                "y0": float(
                    masked_twiss["xp0"]
                ),

                "n_selected": int(
                    masked_twiss["n_selected"]
                ),

                "n_total": int(
                    masked_twiss["n_total"]
                ),

                "fraction_selected": float(
                    masked_twiss[
                        "fraction_selected"
                    ]
                ),

                "x_contour": np.asarray(
                    x_line,
                    dtype=float,
                ),

                "y_contour": np.asarray(
                    xp_line,
                    dtype=float,
                ),

                "x_fit_ellipse": np.asarray(
                    ellipse_x,
                    dtype=float,
                ),

                "y_fit_ellipse": np.asarray(
                    ellipse_xp,
                    dtype=float,
                ),
            }
        )

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title=xlabel,
            yaxis_title=ylabel,
            zaxis_title="Density",
            xaxis=dict(range=[lim[0], lim[1]]),
            yaxis=dict(range=[lim[0], lim[1]])
        ),
        margin=dict(l=0, r=0, t=50, b=0),
        uirevision=f"{label}_{plane}"
    )

    return fig, twiss_results


def show_phase_space_3d_plotly_slider(
    stored_distribution_plots,
    show=True,
    lim=(-50, 50),
    gridsize = 100
):
    """
    Show the 3D phase-space Plotly figures with a slider over scoring surfaces.

    Args:
        stored_distribution_plots: List of stored per-surface distribution data.
        show: If True, display the figure(s) immediately. Default: True.
        lim: Axis limits (min, max) [mm]. Default: (-50, 50).
        gridsize: Number of grid points per axis. Default: 100.

    Returns:
        Dict with the frames.
    """
    figures_xxp = []
    figures_yyp = []
    twiss_results_xxp_all = []
    twiss_results_yyp_all = []
    options = []

    for i, item in enumerate(stored_distribution_plots):
        df = item["surface_df_original"]
        zpos = item["z_position"]
        label = item["label"]

        fig_xxp, twiss_results_xxp = build_phase_space_3d_plotly(
            df=df,
            zpos=zpos,
            label=label,
            lim=lim,
            gridsize=gridsize,
            plane="x_xp"
        )

        fig_yyp, twiss_results_yyp = build_phase_space_3d_plotly(
            df=df,
            zpos=zpos,
            label=label,
            lim=lim,
            gridsize=gridsize,
            plane="y_yp"
        )

        figures_xxp.append(fig_xxp)
        figures_yyp.append(fig_yyp)
        twiss_results_xxp_all.append(twiss_results_xxp)
        twiss_results_yyp_all.append(twiss_results_yyp)
        options.append((f"{zpos} cm", i))

    result = {
        "figures_xxp": figures_xxp,
        "figures_yyp": figures_yyp,
        "twiss_results_xxp": twiss_results_xxp_all,
        "twiss_results_yyp": twiss_results_yyp_all,
        "options": options
    }

    return result


def plot_evolution_fit (result_list_original, result_list_masked, show = True):

    """
    Plot the evolution of the fit parameters versus scoring-surface position for original, filtered and masked results.

    Args:
        result_list_original: See the function body; the default is shown below.
        result_list_filtered: See the function body; the default is shown below.
        result_list_masked: See the function body; the default is shown below.
        show: If True, display the figure(s) immediately. Default: True.

    Returns:
        (fig1, fig2).
    """
    z_positions = [r['z_position'] for r in result_list_original]
    counts = [r['counts'] for r in result_list_original]

    mu_x = [r['mu_x'] for r in result_list_masked]
    sigma_x = [r['sigma_x'] for r in result_list_masked]
    mu_y = [r['mu_y'] for r in result_list_masked]
    sigma_y = [r['sigma_y'] for r in result_list_masked]

    mu_xp = [r['mu_xp'] for r in result_list_masked]
    sigma_xp = [r['sigma_xp'] for r in result_list_masked]
    mu_yp = [r['mu_yp'] for r in result_list_masked]
    sigma_yp = [r['sigma_yp'] for r in result_list_masked]

    mu_delta_energy = [r['mu_delta_energy'] for r in result_list_masked]

    sigma_theta = [r['sigma_theta'] for r in result_list_masked]

    emittance_x = [r['emittance_x'] for r in result_list_masked]
    emittance_y = [r['emittance_y'] for r in result_list_masked]

    alpha_x = [r['alpha_x'] for r in result_list_masked]
    alpha_y = [r['alpha_y'] for r in result_list_masked]

    beta_x = [r['beta_x'] for r in result_list_masked]
    beta_y = [r['beta_y'] for r in result_list_masked]

    gamma_x = [r['gamma_x'] for r in result_list_masked]
    gamma_y = [r['gamma_y'] for r in result_list_masked]


    fig1, axes = plt.subplots(3, 2, figsize=(12, 11))
    fig1.suptitle('Evolution of the beam along the different scoring surfaces', fontsize=22, fontweight="bold")

    # Survival
    axes[0, 0].plot(z_positions, counts, 'o-', color='black')
    axes[0, 0].set_title('Particle survival', fontsize=22, fontweight="bold")
    axes[0, 0].set_xlabel('Scoring position [cm]', fontsize=16, fontweight="bold")
    axes[0, 0].set_ylabel('Number of particles', fontsize=16, fontweight="bold")
    axes[0, 0].grid(True)

    # Mean of the delta energy
    axes[0, 1].plot(z_positions, mu_delta_energy, 'o-', color='cyan', label ='Mean theta')
    axes[0, 1].set_title('Mean value of delta energy', fontsize=22, fontweight="bold")
    axes[0, 1].set_xlabel('Scoring position [cm]', fontsize=16, fontweight="bold")
    axes[0, 1].set_ylabel('Mean energy [MeV]', fontsize=16, fontweight="bold")
    axes[0, 1].grid(True)

    # RMS X and Y
    axes[1, 0].plot(z_positions, sigma_x, 'o--', color='blue', label='std(x)')
    axes[1, 0].plot(z_positions, sigma_y, '*-', color='green', label='std(y)')
    axes[1, 0].set_title('STD of X and Y', fontsize=22, fontweight="bold")
    axes[1, 0].set_xlabel('Scoring position [cm]', fontsize=16, fontweight="bold")
    axes[1, 0].set_ylabel('Standard deviation [mm]', fontsize=16, fontweight="bold")
    axes[1, 0].grid(True)
    axes[1, 0].legend()
    
    # Mean X and Y
    axes[1, 1].plot(z_positions, mu_x, 'o--', color='blue')
    axes[1, 1].plot(z_positions, mu_y, '*-', color='green')
    axes[1, 1].set_title('Mean of X and Y', fontsize=22, fontweight="bold")
    axes[1, 1].set_xlabel('Scoring position [cm]', fontsize=16, fontweight="bold")
    axes[1, 1].set_ylabel('Mean valued [mm]', fontsize=16, fontweight="bold")
    axes[1, 1].grid(True)
    axes[1, 1].legend()

    # RMS X' and Y'
    axes[2, 0].plot(z_positions, sigma_xp, 'o--', color='blue', label='std(x)')
    axes[2, 0].plot(z_positions, sigma_yp, '*-', color='green', label='std(y)')
    axes[2, 0].plot(z_positions, sigma_theta, 'o-', color='cyan', label ='Mean theta')
    axes[2, 0].set_title("STD of X', Y' and theta", fontsize=22, fontweight="bold")
    axes[2, 0].set_xlabel('Scoring position [cm]', fontsize=16, fontweight="bold")
    axes[2, 0].set_ylabel('Standard deviation [mrad]', fontsize=16, fontweight="bold")
    axes[2, 0].grid(True)
    axes[2, 0].legend()
    
    # Mean X and Y
    axes[2, 1].plot(z_positions, mu_xp, 'o--', color='blue')
    axes[2, 1].plot(z_positions, mu_yp, '*-', color='green')
    axes[2, 1].set_title("'Mean of X' and Y'", fontsize=22, fontweight="bold")
    axes[2, 1].set_xlabel('Scoring position [cm]', fontsize=16, fontweight="bold")
    axes[2, 1].set_ylabel('Mean valued [mm]', fontsize=16, fontweight="bold")
    axes[2, 1].grid(True)
    axes[2, 1].legend()

    fig1.tight_layout(rect=[0, 0.03, 1, 0.95])
    if show: 
        plt.show()

    fig2, axes2 = plt.subplots(2, 2, figsize=(12, 11))
    fig2.suptitle('Evolution of the Twiss parameters along the different scoring surfaces', fontsize=22, fontweight="bold")

    # Emittance X vs Y
    axes2[0, 0].plot(z_positions, emittance_x, 'o--', color='blue', label='std(x)')
    axes2[0, 0].plot(z_positions, emittance_y, '*-', color='green', label='std(y)')
    axes2[0, 0].set_title('Emittance in X vs Y', fontsize=22, fontweight="bold")
    axes2[0, 0].set_xlabel('Scoring position [cm]', fontsize=16, fontweight="bold")
    axes2[0, 0].set_ylabel('Emittance [mm*mrad]', fontsize=16, fontweight="bold")
    axes2[0, 0].grid(True)
    axes2[0, 0].legend()

    # Alpha X vs Y
    axes2[0, 1].plot(z_positions, alpha_x, 'o--', color='blue', label='std(x)')
    axes2[0, 1].plot(z_positions, alpha_y, '*-', color='green', label='std(y)')
    axes2[0, 1].set_title('Alpha in X vs Y', fontsize=22, fontweight="bold")
    axes2[0, 1].set_xlabel('Scoring position [cm]', fontsize=16, fontweight="bold")
    axes2[0, 1].set_ylabel('Alpha []', fontsize=16, fontweight="bold")
    axes2[0, 1].grid(True)
    axes2[0, 1].legend()

    # Beta X vs Y
    axes2[1, 0].plot(z_positions, beta_x, 'o--', color='blue', label='std(x)')
    axes2[1, 0].plot(z_positions, beta_y, '*-', color='green', label='std(y)')
    axes2[1, 0].set_title('Beta in X vs Y', fontsize=22, fontweight="bold")
    axes2[1, 0].set_xlabel('Scoring position [cm]', fontsize=16, fontweight="bold")
    axes2[1, 0].set_ylabel('Beta [m]', fontsize=16, fontweight="bold")
    axes2[1, 0].grid(True)
    axes2[1, 0].legend()

    # Gamma X vs Y
    axes2[1, 1].plot(z_positions, gamma_x, 'o--', color='blue', label='std(x)')
    axes2[1, 1].plot(z_positions, gamma_y, '*-', color='green', label='std(y)')
    axes2[1, 1].set_title('Gamma in X vs Y', fontsize=22, fontweight="bold")
    axes2[1, 1].set_xlabel('Scoring position [cm]', fontsize=16, fontweight="bold")
    axes2[1, 1].set_ylabel('Gamma [1/m]', fontsize=16, fontweight="bold")
    axes2[1, 1].grid(True)
    axes2[1, 1].legend()
    

    fig2.tight_layout(rect=[0, 0.03, 1, 0.95])
    if show: 
        plt.show()

    return fig1, fig2


def twiss_from_different_cuts(
    df_original,
    cut_levels=(
        0.90,
        0.75,
        0.6065,
        0.50,
        0.10,
    ),
    positions_scoring=None,
    label="",
    lim=(-50.0, 50.0),
    gridsize=100,
):
    """
    Compute Twiss parameters after KDE-based elliptical cuts at several density levels, for every scoring surface and both planes.

    Args:
        df_original: Original (unfiltered) dataset.
        cut_levels: See the function body; the default is shown below. Default: (0.9, 0.75, 0.6065, 0.5, 0.1).
        positions_scoring: Scoring-surface positions [cm], in beam order. Default: None.
        label: Text label of the dataset (logs and plot titles). Default: ''.
        lim: Axis limits (min, max) [mm]. Default: (-50.0, 50.0).
        gridsize: Number of grid points per axis. Default: 100.

    Returns:
        (DataFrame of Twiss parameters per cut, per-surface results).
    """

    if df_original is None or df_original.empty:
        raise ValueError(
            "df_original is empty."
        )

    required_columns = [
        "scoring_surface",
        "x - coordinate",
        "y - coordinate",
        "x_prime",
        "y_prime",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df_original.columns
    ]

    if missing_columns:
        raise KeyError(
            "Missing required columns: "
            f"{missing_columns}"
        )

    lim_min = float(lim[0])
    lim_max = float(lim[1])

    if lim_max <= lim_min:
        raise ValueError(
            "lim[1] must be larger than lim[0]."
        )

    gridsize = int(gridsize)

    if gridsize < 10:
        raise ValueError(
            "gridsize must be at least 10."
        )

    cut_levels = tuple(
        float(level)
        for level in cut_levels
    )

    if not cut_levels:
        raise ValueError(
            "cut_levels cannot be empty."
        )

    for level in cut_levels:
        if not 0.0 < level < 1.0:
            raise ValueError(
                "Every cut level must satisfy "
                "0 < level < 1."
            )

    if positions_scoring is None:
        positions_scoring = sorted(
            pd.to_numeric(
                df_original["scoring_surface"],
                errors="coerce",
            )
            .dropna()
            .unique()
            .tolist()
        )

    positions_scoring = [
        float(position)
        for position in positions_scoring
    ]

    if not positions_scoring:
        raise ValueError(
            "No scoring surfaces available."
        )

    plane_configs = {
        "x": {
            "plane": "x_xp",
            "coordinate_column": "x - coordinate",
            "angle_column": "x_prime",
        },

        "y": {
            "plane": "y_yp",
            "coordinate_column": "y - coordinate",
            "angle_column": "y_prime",
        },
    }

    def _level_key(level):
        """
        Convert a KDE fraction into a stable column suffix.

        Examples:
        0.90   -> 90
        0.75   -> 75
        0.6065 -> 6065
        0.50   -> 50
        0.10   -> 10
        """

        percent = 100.0 * float(level)

        if np.isclose(
            percent,
            round(percent),
            atol=1e-10,
        ):
            return str(
                int(round(percent))
            )

        return (
            f"{percent:.4f}"
            .replace(".", "")
            .rstrip("0")
        )

    def _level_label(level):
        return (
            f"{100.0 * level:.2f}% "
            "peak density"
        )

    results_rows = []
    cuts_data = {}

    for z_position in positions_scoring:

        surface_df = df_original.loc[
            np.isclose(
                pd.to_numeric(
                    df_original[
                        "scoring_surface"
                    ],
                    errors="coerce",
                ).to_numpy(
                    dtype=float
                ),
                z_position,
                rtol=0.0,
                atol=1e-9,
            )
        ].copy()

        if surface_df.empty:
            print(
                f"WARNING: no original data found "
                f"at z={z_position} cm."
            )
            continue

        row = {
            "label": label,
            "z_position": float(
                z_position
            ),
            "n_original": int(
                len(surface_df)
            ),
        }

        cuts_data[float(z_position)] = {
            "label": label,
            "z_position": float(
                z_position
            ),
            "n_original": int(
                len(surface_df)
            ),
            "x": {},
            "y": {},
        }

        for axis_name, cfg in plane_configs.items():

            coordinate_column = cfg[
                "coordinate_column"
            ]

            angle_column = cfg[
                "angle_column"
            ]

            plane_name = cfg["plane"]

            coordinate_values = pd.to_numeric(
                surface_df[
                    coordinate_column
                ],
                errors="coerce",
            ).to_numpy(
                dtype=float
            )

            angle_values = pd.to_numeric(
                surface_df[
                    angle_column
                ],
                errors="coerce",
            ).to_numpy(
                dtype=float
            )

            finite_mask = (
                np.isfinite(
                    coordinate_values
                )
                & np.isfinite(
                    angle_values
                )
            )

            plane_df = surface_df.loc[
                finite_mask
            ].copy()

            coordinate_values = coordinate_values[
                finite_mask
            ]

            angle_values = angle_values[
                finite_mask
            ]

            if coordinate_values.size < 10:
                print(
                    f"WARNING: insufficient finite data "
                    f"for {plane_name} at "
                    f"z={z_position} cm."
                )
                continue

            X, Y, Z = compute_kde_surface(
                coordinate_values,
                angle_values,
                xlim=(lim_min, lim_max),
                ylim=(lim_min, lim_max),
                gridsize=gridsize,
            )

            if (
                X is None
                or Y is None
                or Z is None
                or not np.any(
                    np.isfinite(Z)
                )
            ):
                print(
                    f"WARNING: KDE failed for "
                    f"{plane_name} at "
                    f"z={z_position} cm."
                )
                continue

            zmax = float(
                np.nanmax(Z)
            )

            if (
                not np.isfinite(zmax)
                or zmax <= 0.0
            ):
                print(
                    f"WARNING: invalid KDE maximum for "
                    f"{plane_name} at "
                    f"z={z_position} cm."
                )
                continue

            for cut_level in cut_levels:

                level_key = _level_key(
                    cut_level
                )

                level_label = _level_label(
                    cut_level
                )

                kde_level = float(
                    cut_level * zmax
                )

                contours = measure.find_contours(
                    Z,
                    level=kde_level,
                )

                if not contours:
                    print(
                        f"WARNING: no contour for "
                        f"{plane_name}, "
                        f"z={z_position} cm, "
                        f"cut={level_label}."
                    )
                    continue

                contour = max(
                    contours,
                    key=contour_area,
                )

                if (
                    contour is None
                    or contour.shape[0] < 6
                ):
                    print(
                        f"WARNING: contour too short for "
                        f"{plane_name}, "
                        f"z={z_position} cm, "
                        f"cut={level_label}."
                    )
                    continue

                rows = contour[:, 0]
                cols = contour[:, 1]

                coordinate_contour = np.interp(
                    cols,
                    np.arange(
                        Z.shape[1]
                    ),
                    X[0, :],
                )

                angle_contour = np.interp(
                    rows,
                    np.arange(
                        Z.shape[0]
                    ),
                    Y[:, 0],
                )

                contour_mask = (
                    np.isfinite(
                        coordinate_contour
                    )
                    & np.isfinite(
                        angle_contour
                    )
                )

                coordinate_contour = (
                    coordinate_contour[
                        contour_mask
                    ]
                )

                angle_contour = angle_contour[
                    contour_mask
                ]

                if coordinate_contour.size < 6:
                    print(
                        f"WARNING: too few contour points "
                        f"for {plane_name}, "
                        f"z={z_position} cm, "
                        f"cut={level_label}."
                    )
                    continue

                try:
                    (
                        alpha_ellipse,
                        beta_ellipse,
                        gamma_ellipse,
                        epsilon_ellipse,
                        coordinate_center,
                        angle_center,
                    ) = fit_twiss_snyder_global(
                        coordinate_contour,
                        angle_contour,
                        p0=None,
                        center_data=True,
                    )

                except Exception as exc:
                    print(
                        f"WARNING: ellipse fit failed for "
                        f"{plane_name}, "
                        f"z={z_position} cm, "
                        f"cut={level_label}. "
                        f"Reason: {exc}"
                    )
                    continue

                if (
                    not np.isfinite(
                        alpha_ellipse
                    )
                    or not np.isfinite(
                        beta_ellipse
                    )
                    or not np.isfinite(
                        epsilon_ellipse
                    )
                    or beta_ellipse <= 0.0
                    or epsilon_ellipse <= 0.0
                ):
                    print(
                        f"WARNING: nonphysical ellipse for "
                        f"{plane_name}, "
                        f"z={z_position} cm, "
                        f"cut={level_label}."
                    )
                    continue

                ellipse_mask = (
                    apply_twiss_ellipse_mask(
                        coordinate_values,
                        angle_values,
                        alpha=alpha_ellipse,
                        beta=beta_ellipse,
                        epsilon=epsilon_ellipse,
                        x0=coordinate_center,
                        xp0=angle_center,
                        level=1.0,
                    )
                )

                df_selected = plane_df.loc[
                    ellipse_mask
                ].copy()

                selected_coordinate = (
                    coordinate_values[
                        ellipse_mask
                    ]
                )

                selected_angle = angle_values[
                    ellipse_mask
                ]

                n_selected = int(
                    len(df_selected)
                )

                n_total = int(
                    len(plane_df)
                )

                if n_selected < 3:
                    print(
                        f"WARNING: only {n_selected} points "
                        f"selected for {plane_name}, "
                        f"z={z_position} cm, "
                        f"cut={level_label}."
                    )
                    continue

                try:
                    (
                        emittance,
                        alpha,
                        beta,
                        gamma,
                    ) = beam_parameters(
                        df_selected,
                        coordinate_column,
                        angle_column,
                    )

                except Exception as exc:
                    print(
                        f"WARNING: beam_parameters failed for "
                        f"{plane_name}, "
                        f"z={z_position} cm, "
                        f"cut={level_label}. "
                        f"Reason: {exc}"
                    )
                    continue

                gamma_cs = (
                    1.0 + float(alpha)**2
                ) / float(beta)

                ellipse_coordinate, ellipse_angle = (
                    twiss_ellipse_points(
                        alpha=alpha_ellipse,
                        beta=beta_ellipse,
                        epsilon=epsilon_ellipse,
                        x0=coordinate_center,
                        xp0=angle_center,
                        npts=600,
                    )
                )

                row[
                    f"alpha{axis_name}{level_key}"
                ] = float(alpha)

                row[
                    f"beta{axis_name}{level_key}"
                ] = float(beta)

                row[
                    f"gamma{axis_name}{level_key}"
                ] = float(gamma)

                row[
                    f"gammacs{axis_name}{level_key}"
                ] = float(gamma_cs)

                row[
                    f"epsilon{axis_name}{level_key}"
                ] = float(emittance)

                row[
                    f"x0_{axis_name}{level_key}"
                ] = float(
                    np.mean(selected_coordinate)
                )

                row[
                    f"xp0_{axis_name}_{level_key}"
                ] = float(
                    np.mean(selected_angle)
                )

                row[
                    f"n_selected_{axis_name}{level_key}"
                ] = n_selected

                row[
                    f"fraction_selected_{axis_name}{level_key}"
                ] = (
                    n_selected / n_total
                    if n_total > 0
                    else np.nan
                )

                row[
                    f"ellipse_alpha_{axis_name}_{level_key}"
                ] = float(alpha_ellipse)

                row[
                    f"ellipse_beta_{axis_name}_{level_key}"
                ] = float(beta_ellipse)

                row[
                    f"ellipse_gamma_{axis_name}_{level_key}"
                ] = float(gamma_ellipse)

                row[
                    f"ellipse_epsilon_{axis_name}_{level_key}"
                ] = float(epsilon_ellipse)

                row[
                    f"ellipse_x0_{axis_name}_{level_key}"
                ] = float(coordinate_center)

                row[
                    f"ellipse_xp0_{axis_name}_{level_key}"
                ] = float(angle_center)

                cuts_data[
                    float(z_position)
                ][axis_name][level_key] = {
                    "label": label,

                    "z_position": float(
                        z_position
                    ),

                    "plane": plane_name,

                    "cut_level": float(
                        cut_level
                    ),

                    "cut_label": level_label,

                    "coordinate_column": (
                        coordinate_column
                    ),

                    "angle_column": angle_column,

                    "kde_X": X,

                    "kde_Y": Y,

                    "kde_Z": Z,

                    "kde_level": float(
                        kde_level
                    ),

                    "contour_coordinate": (
                        np.asarray(
                            coordinate_contour,
                            dtype=float,
                        )
                    ),

                    "contour_angle": np.asarray(
                        angle_contour,
                        dtype=float,
                    ),

                    "ellipse_coordinate": np.asarray(
                        ellipse_coordinate,
                        dtype=float,
                    ),

                    "ellipse_angle": np.asarray(
                        ellipse_angle,
                        dtype=float,
                    ),

                    "ellipse_alpha": float(
                        alpha_ellipse
                    ),

                    "ellipse_beta": float(
                        beta_ellipse
                    ),

                    "ellipse_gamma": float(
                        gamma_ellipse
                    ),

                    "ellipse_epsilon": float(
                        epsilon_ellipse
                    ),

                    "ellipse_coordinate_center": (
                        float(coordinate_center)
                    ),

                    "ellipse_angle_center": float(
                        angle_center
                    ),

                    "selected_dataframe": df_selected,

                    "selected_coordinate": np.asarray(
                        selected_coordinate,
                        dtype=float,
                    ),

                    "selected_angle": np.asarray(
                        selected_angle,
                        dtype=float,
                    ),

                    "n_total": n_total,

                    "n_selected": n_selected,

                    "fraction_selected": (
                        n_selected / n_total
                        if n_total > 0
                        else np.nan
                    ),

                    "alpha": float(alpha),

                    "beta": float(beta),

                    "gamma": float(gamma),

                    "gamma_cs": float(gamma_cs),

                    "gammacs": float(gamma_cs),

                    "epsilon": float(emittance),
                }

        results_rows.append(
            row
        )

    twiss_dataframe = pd.DataFrame(
        results_rows
    )

    if not twiss_dataframe.empty:
        twiss_dataframe = twiss_dataframe.sort_values(
            "z_position"
        ).reset_index(
            drop=True
        )

    return twiss_dataframe, cuts_data


def plot_one_surface_twiss_evolution(
    cut_percentages,
    cut_labels,
    alpha_x_cuts,
    alpha_y_cuts,
    alpha_x_statistics,
    alpha_y_statistics,
    beta_x_cuts,
    beta_y_cuts,
    beta_x_statistics,
    beta_y_statistics,
    gamma_x_cuts,
    gamma_y_cuts,
    gamma_x_statistics,
    gamma_y_statistics,
    emittance_x_cuts,
    emittance_y_cuts,
    emittance_x_statistics,
    emittance_y_statistics,
    surface_label=None,
    axis_limits=None,
    show=False,
):
    """
    Plot alpha, beta, gamma and emittance at one scoring surface versus KDE cut percentage (cuts versus reference statistics, both planes).

    Args:
        cut_percentages: See the function body; the default is shown below.
        cut_labels: See the function body; the default is shown below.
        alpha_x_cuts: See the function body; the default is shown below.
        alpha_y_cuts: See the function body; the default is shown below.
        alpha_x_statistics: See the function body; the default is shown below.
        alpha_y_statistics: See the function body; the default is shown below.
        beta_x_cuts: See the function body; the default is shown below.
        beta_y_cuts: See the function body; the default is shown below.
        beta_x_statistics: See the function body; the default is shown below.
        beta_y_statistics: See the function body; the default is shown below.
        gamma_x_cuts: See the function body; the default is shown below.
        gamma_y_cuts: See the function body; the default is shown below.
        gamma_x_statistics: See the function body; the default is shown below.
        gamma_y_statistics: See the function body; the default is shown below.
        emittance_x_cuts: See the function body; the default is shown below.
        emittance_y_cuts: See the function body; the default is shown below.
        emittance_x_statistics: See the function body; the default is shown below.
        emittance_y_statistics: See the function body; the default is shown below.
        surface_label: See the function body; the default is shown below. Default: None.
        axis_limits: Optional dict of axis limits. Default: None.
        show: If True, display the figure(s) immediately. Default: False.

    Returns:
        Matplotlib Figure.
    """

    cut_percentages = np.asarray(
        cut_percentages,
        dtype=float,
    )

    cut_labels = list(
        cut_labels
    )

    alpha_x_cuts = np.asarray(
        alpha_x_cuts,
        dtype=float,
    )

    alpha_y_cuts = np.asarray(
        alpha_y_cuts,
        dtype=float,
    )

    beta_x_cuts = np.asarray(
        beta_x_cuts,
        dtype=float,
    )

    beta_y_cuts = np.asarray(
        beta_y_cuts,
        dtype=float,
    )

    gamma_x_cuts = np.asarray(
        gamma_x_cuts,
        dtype=float,
    )

    gamma_y_cuts = np.asarray(
        gamma_y_cuts,
        dtype=float,
    )

    emittance_x_cuts = np.asarray(
        emittance_x_cuts,
        dtype=float,
    )

    emittance_y_cuts = np.asarray(
        emittance_y_cuts,
        dtype=float,
    )

    fig, axs = plt.subplots(
        2,
        2,
        figsize=(13, 9),
        sharex=True,
    )

    axs = axs.ravel()

    curve_style_x = {
        "color": "tab:blue",
        "marker": "s",
        "linewidth": 2.4,
        "markersize": 6,
    }

    curve_style_y = {
        "color": "tab:orange",
        "marker": "o",
        "linewidth": 2.0,
        "markersize": 5,
    }

    stat_style_x = {
        "color": "tab:blue",
        "linestyle": "--",
        "linewidth": 2.0,
        "alpha": 0.85,
    }

    stat_style_y = {
        "color": "tab:orange",
        "linestyle": "--",
        "linewidth": 1.7,
        "alpha": 0.85,
    }

    configs = [
        {
            "axis": axs[0],
            "title": "Twiss α",
            "ylabel": "α",
            "x_values": alpha_x_cuts,
            "y_values": alpha_y_cuts,
            "x_statistics": alpha_x_statistics,
            "y_statistics": alpha_y_statistics,
        },
        {
            "axis": axs[1],
            "title": "Twiss β",
            "ylabel": "β [mm/mrad]",
            "x_values": beta_x_cuts,
            "y_values": beta_y_cuts,
            "x_statistics": beta_x_statistics,
            "y_statistics": beta_y_statistics,
        },
        {
            "axis": axs[2],
            "title": "Twiss γ",
            "ylabel": "γ [mrad/mm]",
            "x_values": gamma_x_cuts,
            "y_values": gamma_y_cuts,
            "x_statistics": gamma_x_statistics,
            "y_statistics": gamma_y_statistics,
        },
        {
            "axis": axs[3],
            "title": "Emittance ε",
            "ylabel": "ε [mm·mrad]",
            "x_values": emittance_x_cuts,
            "y_values": emittance_y_cuts,
            "x_statistics": emittance_x_statistics,
            "y_statistics": emittance_y_statistics,
        },
    ]

    for config in configs:
        ax = config["axis"]

        ax.plot(
            cut_percentages,
            config["x_values"],
            label="KDE elliptical cut x-x'",
            **curve_style_x,
        )

        ax.plot(
            cut_percentages,
            config["y_values"],
            label="KDE elliptical cut y-y'",
            **curve_style_y,
        )

        ax.axhline(
            float(config["x_statistics"]),
            label="Statistical x-x'",
            **stat_style_x,
        )

        ax.axhline(
            float(config["y_statistics"]),
            label="Statistical y-y'",
            **stat_style_y,
        )

        ax.set_title(
            config["title"],
            fontsize=22,
            fontweight="bold"
        )

        ax.set_ylabel(
            config["ylabel"],
            fontsize=16,
            fontweight="bold"
        )

        ax.grid(
            True,
            alpha=0.30,
        )

        ax.legend(
            fontsize=16,
            loc="best",
        )

    for ax in axs:
        ax.set_xticks(cut_percentages)

        ax.set_xticklabels(
            cut_labels,
            rotation=0,
            fontsize=16,
            fontweight="bold"
        )

        ax.set_xlabel(
            "KDE contour level [% of peak density]", fontsize=16, fontweight="bold"
        )

    if axis_limits is not None:
        if axis_limits.get("alpha") is not None:
            axs[0].set_ylim(
                axis_limits["alpha"], fontsize=16, fontweight="bold"
            )

        if axis_limits.get("beta") is not None:
            axs[1].set_ylim(
                axis_limits["beta"], fontsize=16, fontweight="bold"
            )

        if axis_limits.get("gamma") is not None:
            axs[2].set_ylim(
                axis_limits["gamma"], fontsize=16, fontweight="bold"
            )

        if axis_limits.get("epsilon") is not None:
            axs[3].set_ylim(
                axis_limits["epsilon"], fontsize=16, fontweight="bold"
            )

    title = (
        "Twiss parameters versus KDE elliptical-cut level"
    )

    if surface_label is not None:
        title += f" — {surface_label}"

    fig.suptitle(
        title,
        fontsize=22,
        fontweight="bold"
    )

    fig.tight_layout(
        rect=[0.0, 0.03, 1.0, 0.95]
    )

    if show:
        plt.show()

    return fig


def build_twiss_fit_frames(
    statistics_reference,
    twiss_cuts_dataframe,
):
    """
    Build one PNG frame per scoring surface with the Twiss-versus-cut curves.

    Args:
        statistics_reference: Reference statistics per scoring surface.
        twiss_cuts_dataframe: DataFrame of Twiss parameters for each KDE cut.

    Returns:
        (frames, options).
    """

    if (
        twiss_cuts_dataframe is None
        or twiss_cuts_dataframe.empty
    ):
        raise ValueError(
            "twiss_cuts_dataframe is empty."
        )

    if "z_position" not in twiss_cuts_dataframe.columns:
        raise KeyError(
            "twiss_cuts_dataframe requires the "
            "'z_position' column."
        )

    if isinstance(
        statistics_reference,
        dict,
    ):
        statistics_reference = list(
            statistics_reference.values()
        )

    elif isinstance(
        statistics_reference,
        tuple,
    ):
        statistics_reference = list(
            statistics_reference
        )

    elif not isinstance(
        statistics_reference,
        list,
    ):
        statistics_reference = [
            statistics_reference
        ]

    cut_levels = [
        ("90", 90.0, "90%"),
        ("75", 75.0, "75%"),
        ("6065", 60.65, "60.65%"),
        ("50", 50.0, "50%"),
        ("10", 10.0, "10%"),
    ]

    cut_percentages = np.asarray(
        [
            item[1]
            for item in cut_levels
        ],
        dtype=float,
    )

    cut_labels = [
        item[2]
        for item in cut_levels
    ]

    parameter_prefixes = {
        "alpha": "alpha",
        "beta": "beta",
        "gamma": "gamma",
        "epsilon": "epsilon",
    }

    required_columns = [
        "z_position",
    ]

    for parameter in parameter_prefixes:
        for plane in ("x", "y"):
            for suffix, _, _ in cut_levels:
                required_columns.append(
                    f"{parameter}{plane}{suffix}"
                )

    missing_columns = [
        column
        for column in required_columns
        if column not in twiss_cuts_dataframe.columns
    ]

    if missing_columns:
        raise KeyError(
            "Missing KDE-cut columns in "
            "twiss_cuts_dataframe:\n"
            + "\n".join(
                missing_columns
            )
        )

    stats_by_z = {}

    for item in statistics_reference:
        if not isinstance(item, dict):
            continue

        if "z_position" not in item:
            continue

        z_position = float(
            item["z_position"]
        )

        stats_by_z[z_position] = item

    frames = []
    options = []

    for _, row in twiss_cuts_dataframe.iterrows():
        z_position = float(
            row["z_position"]
        )

        matching_stats = None

        for z_stats, stats in stats_by_z.items():
            if np.isclose(
                z_position,
                z_stats,
                rtol=0.0,
                atol=1e-9,
            ):
                matching_stats = stats
                break

        if matching_stats is None:
            print(
                f"WARNING: no reference Twiss statistics "
                f"found for z={z_position} cm. "
                "This surface is skipped."
            )
            continue

        alpha_x_cuts = np.asarray(
            [
                float(
                    row[f"alphax{suffix}"]
                )
                for suffix, _, _ in cut_levels
            ],
            dtype=float,
        )

        alpha_y_cuts = np.asarray(
            [
                float(
                    row[f"alphay{suffix}"]
                )
                for suffix, _, _ in cut_levels
            ],
            dtype=float,
        )

        beta_x_cuts = np.asarray(
            [
                float(
                    row[f"betax{suffix}"]
                )
                for suffix, _, _ in cut_levels
            ],
            dtype=float,
        )

        beta_y_cuts = np.asarray(
            [
                float(
                    row[f"betay{suffix}"]
                )
                for suffix, _, _ in cut_levels
            ],
            dtype=float,
        )

        gamma_x_cuts = np.asarray(
            [
                float(
                    row[f"gammax{suffix}"]
                )
                for suffix, _, _ in cut_levels
            ],
            dtype=float,
        )

        gamma_y_cuts = np.asarray(
            [
                float(
                    row[f"gammay{suffix}"]
                )
                for suffix, _, _ in cut_levels
            ],
            dtype=float,
        )

        emittance_x_cuts = np.asarray(
            [
                float(
                    row[f"epsilonx{suffix}"]
                )
                for suffix, _, _ in cut_levels
            ],
            dtype=float,
        )

        emittance_y_cuts = np.asarray(
            [
                float(
                    row[f"epsilony{suffix}"]
                )
                for suffix, _, _ in cut_levels
            ],
            dtype=float,
        )

        fig = plot_one_surface_twiss_evolution(
            cut_percentages=cut_percentages,
            cut_labels=cut_labels,

            alpha_x_cuts=alpha_x_cuts,
            alpha_y_cuts=alpha_y_cuts,
            alpha_x_statistics=float(
                matching_stats["alpha_x"]
            ),
            alpha_y_statistics=float(
                matching_stats["alpha_y"]
            ),

            beta_x_cuts=beta_x_cuts,
            beta_y_cuts=beta_y_cuts,
            beta_x_statistics=float(
                matching_stats["beta_x"]
            ),
            beta_y_statistics=float(
                matching_stats["beta_y"]
            ),

            gamma_x_cuts=gamma_x_cuts,
            gamma_y_cuts=gamma_y_cuts,
            gamma_x_statistics=float(
                matching_stats["gamma_x"]
            ),
            gamma_y_statistics=float(
                matching_stats["gamma_y"]
            ),

            emittance_x_cuts=emittance_x_cuts,
            emittance_y_cuts=emittance_y_cuts,
            emittance_x_statistics=float(
                matching_stats["emittance_x"]
            ),
            emittance_y_statistics=float(
                matching_stats["emittance_y"]
            ),

            surface_label=f"{z_position:.3f} cm",

            axis_limits=None,

            show=False,
        )

        frames.append(
            fig_to_png_bytes(
                fig
            )
        )

        plt.close(
            fig
        )

        options.append(
            (
                f"{z_position:.3f} cm",
                len(options),
            )
        )

    if not frames:
        raise RuntimeError(
            "No Twiss KDE-cut frames were generated. "
            "Check matching z_position values and "
            "Twiss input keys."
        )

    return frames, options


def plot_evolution_twiss_fit(
    statistics_reference,
    twiss_cuts_dataframe,
    show=True,
):
    """
    Interactive slider showing the Twiss parameters from the different cuts compared to the reference statistics, one surface at a time.

    Args:
        statistics_reference: Reference statistics per scoring surface.
        twiss_cuts_dataframe: DataFrame of Twiss parameters for each KDE cut.
        show: If True, display the figure(s) immediately. Default: True.

    Returns:
        Dict with frames and options.
    """

    frames, options = build_twiss_fit_frames(
        statistics_reference=statistics_reference,
        twiss_cuts_dataframe=twiss_cuts_dataframe,
    )

    if not show:
        return {
            "frames": frames,
            "options": options,
        }

    slider = widgets.SelectionSlider(
        options=options,
        description="Surface",
        continuous_update=True,
    )

    image = widgets.Image(
        value=frames[0],
        format="png",
        layout=widgets.Layout(
            width="980px",
            height="720px",
        ),
    )

    def update(change=None):
        index = slider.value

        image.value = frames[index]

    slider.observe(
        update,
        names="value",
    )

    update()

    display(
        widgets.VBox(
            [
                slider,
                image,
            ]
        )
    )

    return {
        "frames": frames,
        "options": options,
    }


def plot_comparison_twiss_parameters(
    statistics_reference,
    twiss_cuts_dataframe,
    target_suffix="6065",
    target_label="60.65% peak density",
    dataset_label="",
    show=True,
):
    """
    Compare Twiss parameters along the scoring surfaces: reference statistics (solid) versus the KDE cut selected by `target_suffix` (dashed).

    Args:
        statistics_reference: Reference statistics per scoring surface.
        twiss_cuts_dataframe: DataFrame of Twiss parameters for each KDE cut.
        target_suffix: See the function body; the default is shown below. Default: '6065'.
        target_label: Label of the KDE level to display (e.g. '60.65% peak density'). Default: '60.65% peak density'.
        dataset_label: See the function body; the default is shown below. Default: ''.
        show: If True, display the figure(s) immediately. Default: True.

    Returns:
        Matplotlib Figure.
    """

    if (
        twiss_cuts_dataframe is None
        or twiss_cuts_dataframe.empty
    ):
        raise ValueError(
            "twiss_cuts_dataframe is empty."
        )

    if "z_position" not in twiss_cuts_dataframe.columns:
        raise KeyError(
            "twiss_cuts_dataframe needs column "
            "'z_position'."
        )

    if isinstance(statistics_reference, dict):
        statistics_reference = list(
            statistics_reference.values()
        )

    elif isinstance(statistics_reference, tuple):
        statistics_reference = list(
            statistics_reference
        )

    elif not isinstance(statistics_reference, list):
        statistics_reference = [
            statistics_reference
        ]

    reference_by_z = {}

    for item in statistics_reference:
        if not isinstance(item, dict):
            continue

        if "z_position" not in item:
            continue

        reference_by_z[
            float(item["z_position"])
        ] = item

    z_values = twiss_cuts_dataframe[
        "z_position"
    ].to_numpy(
        dtype=float
    )

    parameter_configs = [
        {
            "name": "alpha",
            "title": "Twiss α",
            "ylabel": "α",
            "reference_x": "alpha_x",
            "reference_y": "alpha_y",
        },
        {
            "name": "beta",
            "title": "Twiss β",
            "ylabel": "β [mm/mrad]",
            "reference_x": "beta_x",
            "reference_y": "beta_y",
        },
        {
            "name": "gamma",
            "title": "Twiss γ",
            "ylabel": "γ [mrad/mm]",
            "reference_x": "gamma_x",
            "reference_y": "gamma_y",
        },
        {
            "name": "epsilon",
            "title": "Emittance ε",
            "ylabel": "ε [mm·mrad]",
            "reference_x": "emittance_x",
            "reference_y": "emittance_y",
        },
    ]

    x_reference = {
        config["name"]: []
        for config in parameter_configs
    }

    y_reference = {
        config["name"]: []
        for config in parameter_configs
    }

    valid_rows = []

    for row_index, z_position in enumerate(
        z_values
    ):
        matching_stats = None

        for z_stat, stats in reference_by_z.items():
            if np.isclose(
                z_position,
                z_stat,
                rtol=0.0,
                atol=1e-9,
            ):
                matching_stats = stats
                break

        if matching_stats is None:
            print(
                f"WARNING: no reference statistics at "
                f"z={z_position} cm."
            )
            continue

        valid_rows.append(
            row_index
        )

        for config in parameter_configs:
            parameter_name = config["name"]

            x_reference[
                parameter_name
            ].append(
                float(
                    matching_stats[
                        config["reference_x"]
                    ]
                )
            )

            y_reference[
                parameter_name
            ].append(
                float(
                    matching_stats[
                        config["reference_y"]
                    ]
                )
            )

    if not valid_rows:
        raise RuntimeError(
            "No scoring surface in twiss_cuts_dataframe "
            "matched statistics_reference."
        )

    valid_rows = np.asarray(
        valid_rows,
        dtype=int,
    )

    z_values = z_values[
        valid_rows
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 10),
        sharex=True,
    )

    axes = axes.ravel()

    for config, ax in zip(
        parameter_configs,
        axes,
    ):
        parameter_name = config["name"]

        kde_x_column = (
            f"{parameter_name}x{target_suffix}"
        )

        kde_y_column = (
            f"{parameter_name}y{target_suffix}"
        )

        if (
            kde_x_column
            not in twiss_cuts_dataframe.columns
        ):
            raise KeyError(
                f"Missing KDE-cut column "
                f"'{kde_x_column}'."
            )

        if (
            kde_y_column
            not in twiss_cuts_dataframe.columns
        ):
            raise KeyError(
                f"Missing KDE-cut column "
                f"'{kde_y_column}'."
            )

        kde_x_values = twiss_cuts_dataframe[
            kde_x_column
        ].to_numpy(
            dtype=float
        )[valid_rows]

        kde_y_values = twiss_cuts_dataframe[
            kde_y_column
        ].to_numpy(
            dtype=float
        )[valid_rows]

        ax.plot(
            z_values,
            x_reference[parameter_name],
            color="tab:blue",
            marker="s",
            linewidth=2.6,
            label="Reference statistics x-x'",
        )

        ax.plot(
            z_values,
            y_reference[parameter_name],
            color="tab:orange",
            marker="o",
            linewidth=2.0,
            label="Reference statistics y-y'",
        )

        ax.plot(
            z_values,
            kde_x_values,
            color="tab:blue",
            linestyle="--",
            marker="s",
            linewidth=2.0,
            alpha=0.85,
            label=f"KDE cut x-x' ({target_label})",
        )

        ax.plot(
            z_values,
            kde_y_values,
            color="tab:orange",
            linestyle="--",
            marker="o",
            linewidth=1.7,
            alpha=0.85,
            label=f"KDE cut y-y' ({target_label})",
        )

        ax.set_title(
            config["title"], fontsize=22, fontweight="bold"
        )

        ax.set_xlabel(
            "Scoring position [cm]", fontsize=16, fontweight="bold"
        )

        ax.set_ylabel(
            config["ylabel"], fontsize=16, fontweight="bold"
        )

        ax.grid(
            alpha=0.30
        )

        ax.legend(
            fontsize=16,
            loc="best",
        )

    title = (
        "Twiss evolution across scoring surfaces: "
        "reference statistics vs KDE elliptical cut"
    )

    if dataset_label:
        title += f" — {dataset_label}"

    fig.suptitle(
        title,
        fontsize=22,
        fontweight="bold"
    )

    fig.tight_layout(
        rect=[0.0, 0.03, 1.0, 0.95]
    )

    if show:
        plt.show()

    return fig


def plot_comparison(results_masked_vacuum, results_masked_air, results_original_vacuum, results_original_air, show = True):
    
    """
    Compare vacuum and air along the scoring surfaces: means and sigmas of x, y, x', y' for masked and original data.

    Args:
        results_masked_vacuum: See the function body; the default is shown below.
        results_masked_air: See the function body; the default is shown below.
        results_original_vacuum: See the function body; the default is shown below.
        results_original_air: See the function body; the default is shown below.
        show: If True, display the figure(s) immediately. Default: True.

    Returns:
        (fig1, fig2) Matplotlib figures.
    """
    z_positions = [r['z_position'] for r in results_masked_vacuum]

    mu_x_vacuum = [r["mu_x"] for r in results_masked_vacuum]
    mu_x_air = [r["mu_x"] for r in results_masked_air]
    mu_y_vacuum = [r["mu_y"] for r in results_masked_vacuum]
    mu_y_air = [r["mu_y"] for r in results_masked_air]

    mu_xp_vacuum = [r["mu_xp"] for r in results_masked_vacuum]
    mu_xp_air = [r["mu_xp"] for r in results_masked_air]
    mu_yp_vacuum = [r["mu_yp"] for r in results_masked_vacuum]
    mu_yp_air = [r["mu_yp"] for r in results_masked_air]

    sigma_x_vacuum = [r["sigma_x"] for r in results_masked_vacuum]
    sigma_x_air = [r["sigma_x"] for r in results_masked_air]
    sigma_y_vacuum = [r["sigma_y"] for r in results_masked_vacuum]
    sigma_y_air = [r["sigma_y"] for r in results_masked_air]
    
    sigma_xp_vacuum = [r["sigma_xp"] for r in results_masked_vacuum]
    sigma_xp_air = [r["sigma_xp"] for r in results_masked_air]
    sigma_yp_vacuum = [r["sigma_yp"] for r in results_masked_vacuum]
    sigma_yp_air = [r["sigma_yp"] for r in results_masked_air] 

    mu_delta_energy_air = [r["mu_delta_energy"] for r in results_masked_air]
    mu_delta_energy_vacuum = [r["mu_delta_energy"] for r in results_masked_vacuum]

    sigma_theta_air = [r["sigma_theta"] for r in results_masked_air]
    sigma_theta_vacuum = [r["sigma_theta"] for r in results_masked_vacuum]

    emittance_x_air = [r["emittance_x"] for r in results_masked_air]
    emittance_x_vacuum = [r["emittance_x"] for r in results_masked_vacuum]

    emittance_y_air = [r["emittance_y"] for r in results_masked_air]
    emittance_y_vacuum = [r["emittance_y"] for r in results_masked_vacuum]

    alpha_x_air = [r["alpha_x"] for r in results_masked_air]
    alpha_x_vacuum = [r["alpha_x"] for r in results_masked_vacuum]

    alpha_y_air = [r["alpha_y"] for r in results_masked_air]
    alpha_y_vacuum = [r["alpha_y"] for r in results_masked_vacuum]

    beta_x_air = [r["beta_x"] for r in results_masked_air]
    beta_x_vacuum = [r["beta_x"] for r in results_masked_vacuum]

    beta_y_air = [r["beta_y"] for r in results_masked_air]
    beta_y_vacuum = [r["beta_y"] for r in results_masked_vacuum]

    gamma_x_air = [r["gamma_x"] for r in results_masked_air]
    gamma_x_vacuum = [r["gamma_x"] for r in results_masked_vacuum]

    gamma_y_air = [r["gamma_y"] for r in results_masked_air]
    gamma_y_vacuum = [r["gamma_y"] for r in results_masked_vacuum]

    counts_vacuum = [r['counts'] for r in results_original_vacuum]
    counts_air = [r['counts'] for r in results_original_air]

    fig1, axes1 = plt.subplots(3, 2, figsize=(18, 18))
    fig1.suptitle('Comparison between Vacuum and Air datasets', fontsize=22, fontweight="bold")

    # STD X
    axes1[0, 0].plot(z_positions, sigma_x_vacuum, 'o-', label='STD of X in Vacuum', color='blue')
    axes1[0, 0].plot(z_positions, sigma_x_air, 'o--', label='STD of X in Air', color='cyan')
    axes1[0, 0].plot(z_positions, sigma_y_vacuum, 'o-', label='STD of Y in Vacuum', color='red')
    axes1[0, 0].plot(z_positions, sigma_y_air, 'o--', label='STD of Y in Air', color='magenta')
    axes1[0, 0].set_title('Standard deviation in X and Y', fontsize=22, fontweight="bold")
    axes1[0, 0].set_xlabel('Scoring Position (cm)', fontsize=16, fontweight="bold")
    axes1[0, 0].set_ylabel('Sigma [mm]', fontsize=16, fontweight="bold")
    axes1[0, 0].legend()
    axes1[0, 0].grid(True)

    # Mean X
    axes1[0, 1].plot(z_positions, mu_x_vacuum, 'o-', label='Mean of X in Vacuum', color='green')
    axes1[0, 1].plot(z_positions, mu_x_air, 'o--', label='Mean of X in Air', color='lime')
    axes1[0, 1].plot(z_positions, mu_y_vacuum, 'o-', label='Mean of Y in Vacuum', color='purple')
    axes1[0, 1].plot(z_positions, mu_y_air, 'o--', label='Mean of Y in Air', color='pink')
    axes1[0, 1].set_title('Mean value of X and Y', fontsize=22, fontweight="bold")
    axes1[0, 1].set_xlabel('Scoring Position (cm)', fontsize=16, fontweight="bold")
    axes1[0, 1].set_ylabel('Mean value [mm]', fontsize=16, fontweight="bold")
    axes1[0, 1].legend()
    axes1[0, 1].grid(True)

    # STD X'
    axes1[1, 0].plot(z_positions, sigma_xp_vacuum, 'o-', label='STD of X\' in Vacuum', color='blue')
    axes1[1, 0].plot(z_positions, sigma_xp_air, 'o--', label='STD of X\' in Air', color='cyan')
    axes1[1, 0].plot(z_positions, sigma_yp_vacuum, 'o-', label='STD of Y\' in Vacuum', color='red')
    axes1[1, 0].plot(z_positions, sigma_yp_air, 'o--', label='STD of Y\' in Air', color='magenta')
    axes1[1, 0].set_title("Standard deviation in X' and Y'")
    axes1[1, 0].set_xlabel('Scoring Position (cm)')
    axes1[1, 0].set_ylabel("Sigma [mrad]")
    axes1[1, 0].legend()
    axes1[1, 0].grid(True)

    # Mean X'
    axes1[1, 1].plot(z_positions, mu_xp_vacuum, 'o-', label='Mean of X\' in Vacuum', color='green')
    axes1[1, 1].plot(z_positions, mu_xp_air, 'o--', label='Mean of X\' in Air', color='lime')
    axes1[1, 1].plot(z_positions, mu_yp_vacuum, 'o-', label='Mean of Y\' in Vacuum', color='purple')
    axes1[1, 1].plot(z_positions, mu_yp_air, 'o--', label='Mean of Y\' in Air', color='pink')
    axes1[1, 1].set_title("Mean value of X' and Y'", fontsize=22, fontweight="bold")
    axes1[1, 1].set_xlabel('Scoring Position (cm)', fontsize=16, fontweight="bold")
    axes1[1, 1].set_ylabel("Mean value [mrad]", fontsize=16, fontweight="bold")
    axes1[1, 1].legend()
    axes1[1, 1].grid(True)

    # STD theta'
    axes1[2, 0].plot(z_positions, sigma_theta_vacuum, 'o-', label='Vacuum', color='blue')
    axes1[2, 0].plot(z_positions, sigma_theta_air, 'o--', label='Air', color='cyan')
    axes1[2, 0].set_title("STD of theta'", fontsize=22, fontweight="bold")
    axes1[2, 0].set_xlabel('Scoring Position (cm)', fontsize=16, fontweight="bold")
    axes1[2, 0].set_ylabel("Sigma of theta [mrad]", fontsize=16, fontweight="bold")
    axes1[2, 0].legend()
    axes1[2, 0].grid(True)
   
   # Mean value delta energy
    axes1[2, 1].plot(z_positions, mu_delta_energy_vacuum, 'o-', label='Vacuum', color='green')
    axes1[2, 1].plot(z_positions, mu_delta_energy_air, 'o--', label='Air', color='lime')
    axes1[2, 1].set_title("Mean value of the delta energy", fontsize=22, fontweight="bold")
    axes1[2, 1].set_xlabel('Scoring Position (cm)', fontsize=16, fontweight="bold")
    axes1[2, 1].set_ylabel("Mean value of energy [MeV]", fontsize=16, fontweight="bold")
    axes1[2, 1].legend()
    axes1[2, 1].grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    if show: 
        plt.show



    fig2, axes2 = plt.subplots(3, 2, figsize=(12, 18))
    fig2.suptitle('Comparison between Vacuum and Air datasets', fontsize=22, fontweight="bold")

    # Emittance X
    axes2[0, 0].plot(z_positions, emittance_x_vacuum, 'o-', label='Emittance in X in Vacuum', color='green')
    axes2[0, 0].plot(z_positions, emittance_x_air, 'o-', label='Emittance in X in Air', color='lime')
    axes2[0, 0].plot(z_positions, emittance_y_vacuum, 'o--', label='Emittance in Y in Vacuum', color='red')
    axes2[0, 0].plot(z_positions, emittance_y_air, 'o--', label='Emittance in Y in Air', color='orange')
    axes2[0, 0].set_title("Emittance in X and Y", fontsize=22, fontweight="bold")
    axes2[0, 0].set_xlabel('Scoring Position (cm)', fontsize=16, fontweight="bold")
    axes2[0, 0].set_ylabel("Emittance [mm*mrad]", fontsize=16, fontweight="bold")
    axes2[0, 0].legend()
    axes2[0, 0].grid(True)

    # Alpha X
    axes2[0, 1].plot(z_positions, alpha_x_vacuum, 'o-', label='Alpha in X in Vacuum', color='green')
    axes2[0, 1].plot(z_positions, alpha_x_air, 'o-', label='Alpha in X in Air', color='lime')
    axes2[0, 1].plot(z_positions, alpha_y_vacuum, 'o--', label='Alpha in Y in Vacuum', color='red')
    axes2[0, 1].plot(z_positions, alpha_y_air, 'o--', label='Alpha in Y in Air', color='orange')
    axes2[0, 1].set_title("Alpha in X and Y", fontsize=22, fontweight="bold")
    axes2[0, 1].set_xlabel('Scoring Position (cm)', fontsize=16, fontweight="bold")
    axes2[0, 1].set_ylabel("Alpha []", fontsize=16, fontweight="bold")
    axes2[0, 1].legend()
    axes2[0, 1].grid(True)

    # Beta X
    axes2[1, 0].plot(z_positions, beta_x_vacuum, 'o-', label='Beta in X in Vacuum', color='green')
    axes2[1, 0].plot(z_positions, beta_x_air, 'o-', label='Beta in X in Air', color='lime')
    axes2[1, 0].plot(z_positions, beta_y_vacuum, 'o--', label='Beta in Y in Vacuum', color='red')
    axes2[1, 0].plot(z_positions, beta_y_air, 'o--', label='Beta in Y in Air', color='orange')
    axes2[1, 0].set_title("Beta in X and Y", fontsize=22, fontweight="bold")
    axes2[1, 0].set_xlabel('Scoring Position (cm)', fontsize=16, fontweight="bold")
    axes2[1, 0].set_ylabel("Beta [m]", fontsize=16, fontweight="bold")
    axes2[1, 0].legend()
    axes2[1, 0].grid(True)

    # Gamma X
    axes2[1, 1].plot(z_positions, gamma_x_vacuum, 'o-', label='Gamma in X in Vacuum', color='green')
    axes2[1, 1].plot(z_positions, gamma_x_air, 'o-', label='Gamma in X in Air', color='lime')
    axes2[1, 1].plot(z_positions, gamma_y_vacuum, 'o--', label=' Gamma in Y in Vacuum', color='red')
    axes2[1, 1].plot(z_positions, gamma_y_air, 'o--', label='Gamma in Y in Air', color='orange')
    axes2[1, 1].set_title("Gamma in X and Y", fontsize=22, fontweight="bold")
    axes2[1, 1].set_xlabel('Scoring Position (cm)', fontsize=16, fontweight="bold")
    axes2[1, 1].set_ylabel("Gamma [1/m]", fontsize=16, fontweight="bold")
    axes2[1, 1].legend()
    axes2[1, 1].grid(True)


    # Survival
    axes2[2, 0].plot(z_positions, counts_vacuum, 'o-', label='Vacuum', color='green')
    axes2[2, 0].plot(z_positions, counts_air, 'o--', label='Air', color='lime')
    axes2[2, 0].set_title('Particle survival', fontsize=22, fontweight="bold")
    axes2[2, 0].set_xlabel('Scoring Position (cm)', fontsize=16, fontweight="bold")
    axes2[2, 0].set_ylabel('Number of particles', fontsize=16, fontweight="bold")
    axes2[2, 0].legend()
    axes2[2, 0].grid(True)

    axes2[2, 1].axis('off')


    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    if show: 
        plt.show()

    return fig1, fig2


try:
    from sklearn.covariance import MinCovDet
    _HAS_SKLEARN = True
except Exception:  # sklearn non installato
    _HAS_SKLEARN = False

def twiss_ellipse_points(alpha, beta, epsilon, x0=0.0, xp0=0.0, npts=600):
    """
    Points of a Twiss ellipse, for plotting.

    Args:
        alpha: Twiss alpha.
        beta: Twiss beta (mm/mrad).
        epsilon: Ellipse area parameter [mm*mrad].
        x0: See the function body; the default is shown below. Default: 0.0.
        xp0: See the function body; the default is shown below. Default: 0.0.
        npts: See the function body; the default is shown below. Default: 600.

    Returns:
        (x, xp) arrays.
    """
    alpha = float(alpha)
    beta = float(beta)
    epsilon = float(epsilon)
    x0 = float(x0)
    xp0 = float(xp0)

    if beta <= 0:
        raise ValueError(f"beta must be positive, found beta={beta}")
    if epsilon <= 0:
        raise ValueError(f"epsilon must be positive, found epsilon={epsilon}")

    t = np.linspace(0.0, 2.0*np.pi, int(npts))
    x = np.sqrt(epsilon * beta) * np.cos(t)
    xp = -np.sqrt(epsilon / beta) * (alpha * np.cos(t) + np.sin(t))

    return x + x0, xp + xp0


def get_twiss_level_result(surface_twiss_results, target_label="60.65% peak density"):
    """
    Select, among the per-surface Twiss results, the entry that matches the target level label.

    Args:
        surface_twiss_results: See the function body; the default is shown below.
        target_label: Label of the KDE level to display (e.g. '60.65% peak density'). Default: '60.65% peak density'.

    Returns:
        Result dict.
    """
    for item in surface_twiss_results:
        if not isinstance(item, dict):
            continue
        if str(item.get("label", "")).strip() == str(target_label).strip():
            return item

    available = [
        item.get("label", None)
        for item in surface_twiss_results
        if isinstance(item, dict)
    ]
    raise ValueError(
        f"Label {target_label!r} not found. Available: {available}"
    )


def plot_twiss_ellipse_comparison(
    stats_surface,
    twiss_surface_results_xxp,
    twiss_surface_results_yyp,
    target_label="60.65% peak density",
    center_stat_ellipse_on_fit=True,
    figsize=(15, 7.5),
    show=False
):
    """
    Compare the statistical Twiss ellipse with the ellipses fitted at the KDE level at one surface.

    Args:
        stats_surface: See the function body; the default is shown below.
        twiss_surface_results_xxp: See the function body; the default is shown below.
        twiss_surface_results_yyp: See the function body; the default is shown below.
        target_label: Label of the KDE level to display (e.g. '60.65% peak density'). Default: '60.65% peak density'.
        center_stat_ellipse_on_fit: See the function body; the default is shown below. Default: True.
        figsize: Figure size (width, height) in inches. Default: (15, 7.5).
        show: If True, display the figure(s) immediately. Default: False.

    Returns:
        Matplotlib Figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    plot_configs = [
        {
            "ax": axes[0],
            "twiss_surface_results": twiss_surface_results_xxp,
            "plane": "x_xp",
            "alpha_key": "alpha_x",
            "beta_key": "beta_x",
            "gamma_key": "gamma_x",
            "epsilon_key": "emittance_x",
            "xlabel": "x [mm]",
            "ylabel": "x' [mrad]",
            "title_plane": "x-x'"
        },
        {
            "ax": axes[1],
            "twiss_surface_results": twiss_surface_results_yyp,
            "plane": "y_yp",
            "alpha_key": "alpha_y",
            "beta_key": "beta_y",
            "gamma_key": "gamma_y",
            "epsilon_key": "emittance_y",
            "xlabel": "y [mm]",
            "ylabel": "y' [mrad]",
            "title_plane": "y-y'"
        }
    ]

    zpos = stats_surface.get("z_position", stats_surface.get("zposition", "N/A"))

    for cfg in plot_configs:
        ax = cfg["ax"]
        twiss_surface_results = cfg["twiss_surface_results"]

        level_res = get_twiss_level_result(
            twiss_surface_results,
            target_label=target_label
        )

        x_fit_ellipse = np.asarray(level_res["x_fit_ellipse"], dtype=float)
        y_fit_ellipse = np.asarray(level_res["y_fit_ellipse"], dtype=float)

        x0_fit = float(level_res.get("x0", 0.0))
        y0_fit = float(level_res.get("y0", level_res.get("xp0", 0.0)))

        alpha_stat = float(stats_surface[cfg["alpha_key"]])
        beta_stat = float(stats_surface[cfg["beta_key"]])
        gamma_stat = float(stats_surface[cfg["gamma_key"]])
        epsilon_stat = float(stats_surface[cfg["epsilon_key"]])

        if center_stat_ellipse_on_fit:
            x0_stat = x0_fit
            y0_stat = y0_fit
        else:
            x0_stat = 0.0
            y0_stat = 0.0

        x_stat_ellipse, y_stat_ellipse = twiss_ellipse_points(
            alpha=alpha_stat,
            beta=beta_stat,
            epsilon=epsilon_stat,
            x0=x0_stat,
            xp0=y0_stat,
            npts=600
        )

        all_labels = []
        for item in twiss_surface_results:
            if not isinstance(item, dict):
                continue
            if "x_contour" not in item:
                continue

            x_cont = np.asarray(item["x_contour"], dtype=float)
            y_cont = np.asarray(item.get("y_contour", item.get("xp_contour")), dtype=float)
            this_label = str(item.get("label", "unknown"))

            is_target = (this_label.strip() == str(target_label).strip())

            ax.scatter(
                x_cont,
                y_cont,
                s=18 if is_target else 12,
                c="black",
                alpha=0.95 if is_target else 0.55,
                linewidths=0,
                label=f"Contour from 3D plot at {this_label}" if this_label not in all_labels else None,
                zorder=3 if is_target else 2
            )
            all_labels.append(this_label)

        ax.plot(
            x_fit_ellipse,
            y_fit_ellipse,
            color="red",
            lw=1.6,
            ls="-",
            alpha=1.0,
            label=f"Ellipse from fit ({target_label})",
            zorder=4
        )

        ax.plot(
            x_stat_ellipse,
            y_stat_ellipse,
            color="tab:blue",
            lw=1.75,
            ls="--",
            alpha=0.5,
            label="Ellipse from covariance matrix",
            zorder=1
        )

        ax.set_title(f"{cfg['title_plane']} | z = {zpos} cm")
        ax.set_xlabel(cfg["xlabel"])
        ax.set_ylabel(cfg["ylabel"])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=16)
        ax.set_aspect("equal", adjustable="box")

        ax.set_xlim(-20, 20)
        ax.set_ylim(-10, 10)

    fig.tight_layout()

    if show:
        plt.show()

    return fig


def build_twiss_ellipse_comparison_frames(
    results_filtered,
    twiss_results_xxp,
    twiss_results_yyp,
    target_label="60.65% peak density",
    center_stat_ellipse_on_fit=True
):
    """
    Build the PNG frames for the ellipse-comparison slider.

    Args:
        results_filtered: List of per-surface result dicts of the filtered data.
        twiss_results_xxp: See the function body; the default is shown below.
        twiss_results_yyp: See the function body; the default is shown below.
        target_label: Label of the KDE level to display (e.g. '60.65% peak density'). Default: '60.65% peak density'.
        center_stat_ellipse_on_fit: See the function body; the default is shown below. Default: True.

    Returns:
        (frames, options).
    """
    frames = []
    options = []

    nsurfaces = min(
        len(results_filtered),
        len(twiss_results_xxp),
        len(twiss_results_yyp)
    )

    for i in range(nsurfaces):
        stats_surface = results_filtered[i]
        twiss_x = twiss_results_xxp[i]
        twiss_y = twiss_results_yyp[i]

        fig = plot_twiss_ellipse_comparison(
            stats_surface=stats_surface,
            twiss_surface_results_xxp=twiss_x,
            twiss_surface_results_yyp=twiss_y,
            target_label=target_label,
            center_stat_ellipse_on_fit=center_stat_ellipse_on_fit,
            show=False
        )

        frames.append(fig_to_png_bytes(fig))

        if isinstance(stats_surface, dict) and "zposition" in stats_surface:
            label = f'{stats_surface["zposition"]} cm'
        elif isinstance(stats_surface, dict) and "z_position" in stats_surface:
            label = f'{stats_surface["z_position"]} cm'
        else:
            label = f"surface {i}"

        options.append((label, i))

    return frames, options


def show_twiss_ellipse_comparison_slider(
    results_filtered,
    twiss_results_xxp,
    twiss_results_yyp,
    target_label="60.65% peak density",
    center_stat_ellipse_on_fit=True,
    show=True
):
    """
    Interactive ellipse-comparison slider across the scoring surfaces.

    Args:
        results_filtered: List of per-surface result dicts of the filtered data.
        twiss_results_xxp: See the function body; the default is shown below.
        twiss_results_yyp: See the function body; the default is shown below.
        target_label: Label of the KDE level to display (e.g. '60.65% peak density'). Default: '60.65% peak density'.
        center_stat_ellipse_on_fit: See the function body; the default is shown below. Default: True.
        show: If True, display the figure(s) immediately. Default: True.

    Returns:
        Dict with frames and options.
    """
    frames, options = build_twiss_ellipse_comparison_frames(
        results_filtered=results_filtered,
        twiss_results_xxp=twiss_results_xxp,
        twiss_results_yyp=twiss_results_yyp,
        target_label=target_label,
        center_stat_ellipse_on_fit=center_stat_ellipse_on_fit
    )

    if not show:
        return {
            "frames": frames,
            "options": options
        }

    slider = widgets.SelectionSlider(
        options=options,
        description="Surface",
        continuous_update=True
    )

    img = widgets.Image(
        value=frames[0],
        format="png",
        layout=widgets.Layout(width="1500px", height="760px")
    )

    def update(change=None):
        idx = slider.value
        img.value = frames[idx]

    slider.observe(update, names="value")
    update()

    display(
        widgets.VBox([
            slider,
            img
        ])
    )

    return {
        "frames": frames,
        "options": options
    }

########################################
# 7. Functions for cuts
########################################

def estimate_center_cov(vf, robust=True, mcd_support_fraction=None,
                         random_state=0):
    
    """
    Estimate centre and covariance of a 2D sample, robustly (Minimum Covariance Determinant) when scikit-learn is available.

    Args:
        vf: See the function body; the default is shown below.
        robust: See the function body; the default is shown below. Default: True.
        mcd_support_fraction: See the function body; the default is shown below. Default: None.
        random_state: See the function body; the default is shown below. Default: 0.

    Returns:
        (centre, covariance).
    """
    if robust and _HAS_SKLEARN:
        mcd = MinCovDet(support_fraction=mcd_support_fraction,
                        random_state=random_state).fit(vf)
        return mcd.location_, mcd.covariance_

    if robust and not _HAS_SKLEARN:
        mu = np.median(vf, axis=0)
        d = vf - mu
        cov = (d.T @ d) / (len(d) - 1)
        return mu, cov

    mu = vf.mean(axis=0)
    cov = np.cov(vf, rowvar=False)
    return mu, cov


def ellipse_cut(
    df,
    pairs,
    peak_fraction,
    robust=True,
    mcd_support_fraction=None,
):
    """
    Row-wise elliptical cut: a particle is kept only if it lies inside every requested phase-space ellipse (e.g. x-x' and y-y').

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        pairs: See the function body; the default is shown below.
        peak_fraction: See the function body; the default is shown below.
        robust: See the function body; the default is shown below. Default: True.
        mcd_support_fraction: See the function body; the default is shown below. Default: None.

    Returns:
        DataFrame with the kept rows.
    """

    if df.empty or not pairs:
        return df.copy()

    dfout = df.copy()

    keep_mask = np.ones(
        len(dfout),
        dtype=bool,
    )

    r2_limit = -2.0 * np.log(
        float(peak_fraction)
    )

    for column_1, column_2 in pairs:
        if (
            column_1 not in dfout.columns
            or column_2 not in dfout.columns
        ):
            continue

        values = dfout[
            [
                column_1,
                column_2,
            ]
        ].to_numpy(
            dtype=float,
        )

        finite = np.isfinite(values).all(
            axis=1
        )

        # If there are too few valid particles, do not attempt a
        # covariance estimate for that phase-space projection.
        if np.count_nonzero(finite) < 10:
            keep_mask &= finite
            continue

        values_finite = values[finite]

        center, covariance = estimate_center_cov(
            values_finite,
            robust=robust,
            mcd_support_fraction=mcd_support_fraction,
        )

        try:
            covariance_inv = np.linalg.inv(
                covariance
            )
        except np.linalg.LinAlgError:
            covariance_inv = np.linalg.pinv(
                covariance
            )

        difference = values - center

        mahalanobis_squared = np.einsum(
            "ij,jk,ik->i",
            difference,
            covariance_inv,
            difference,
        )

        inside = (
            finite
            & np.isfinite(mahalanobis_squared)
            & (mahalanobis_squared <= r2_limit)
        )

        keep_mask &= inside

    return dfout.loc[
        keep_mask
    ].copy()


def independent_attribute_populations(
    df,
    *,
    surface_column="scoring_surface",
    energy_column="delta energy",
    percentile_ranges=None,
    materialize=True,
):
    """
    Independent marginal percentile cuts per scoring surface (never an intersection) for x', y', theta and energy loss.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        surface_column: See the function body; the default is shown below. Default: 'scoring_surface'.
        energy_column: See the function body; the default is shown below. Default: 'delta energy'.
        percentile_ranges: See the function body; the default is shown below. Default: None.
        materialize: See the function body; the default is shown below. Default: True.

    Returns:
        Dict with masks, populations and diagnostics.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if not df.columns.is_unique:
        raise ValueError("DataFrame columns must have unique names")
    ranges = {
        "x_prime": (2.0, 98.0),
        "y_prime": (2.0, 98.0),
        "theta": (0.0, 99.0),
        energy_column: (0.0, 99.9),
    }
    if len(ranges) != 4:
        raise ValueError("energy_column must differ from x_prime, y_prime and theta")
    if percentile_ranges is not None:
        unknown = set(percentile_ranges) - set(ranges)
        if unknown:
            raise ValueError(f"Unknown percentile-range columns: {sorted(unknown)}")
        ranges.update(percentile_ranges)
    for column, limits in ranges.items():
        if len(limits) != 2:
            raise ValueError(f"Two percentile limits required for {column}")
        lo, hi = map(float, limits)
        if not (np.isfinite(lo) and np.isfinite(hi) and 0 <= lo < hi <= 100):
            raise ValueError(f"{column}: require 0 <= lower < upper <= 100")
        ranges[column] = (lo, hi)

    base = df.copy()
    if "theta" not in base:
        if not {"x_prime", "y_prime"}.issubset(base.columns):
            raise KeyError("theta requires original x_prime/y_prime when absent")
        xp = pd.to_numeric(base["x_prime"], errors="coerce").to_numpy(dtype=float)
        yp = pd.to_numeric(base["y_prime"], errors="coerce").to_numpy(dtype=float)
        base["theta"] = np.hypot(xp, yp)
    missing = set(ranges) - set(base.columns)
    if missing:
        raise KeyError(f"Missing observable columns: {sorted(missing)}")
    if surface_column is None:
        groups = [(None, np.arange(len(base), dtype=int))]
    else:
        if surface_column not in base:
            raise KeyError(f"Missing scoring-surface column: {surface_column}")
        if base[surface_column].isna().any():
            raise ValueError("Assign/filter missing scoring surfaces BEFORE computing percentile cuts")
        groups = list(base.groupby(surface_column, sort=False, observed=True).indices.items())
    values = {
        column: pd.to_numeric(base[column], errors="coerce").to_numpy(dtype=float)
        for column in ranges
    }
    masks = {column: np.zeros(len(base), dtype=bool) for column in ranges}
    rows = []
    for surface, positions in groups:
        positions = np.asarray(positions, dtype=int)
        for column, (low_pct, high_pct) in ranges.items():
            sample = values[column][positions]
            finite = np.isfinite(sample)
            count_finite = int(finite.sum())
            if count_finite:
                low, high = np.percentile(sample[finite], [low_pct, high_pct])
                keep = finite & (sample >= low) & (sample <= high)
            else:
                low, high = np.nan, np.nan
                keep = np.zeros(len(positions), dtype=bool)
            masks[column][positions] = keep
            count_kept = int(keep.sum())
            rows.append({
                "surface": surface, "observable": column,
                "lower_percentile": low_pct, "upper_percentile": high_pct,
                "lower_threshold": float(low), "upper_threshold": float(high),
                "rows_base": len(positions), "rows_finite": count_finite,
                "rows_selected": count_kept,
                "retained_fraction_of_finite": count_kept / count_finite if count_finite else np.nan,
            })
    populations = {}
    if materialize:
        for column, mask in masks.items():
            selected = base.iloc[np.flatnonzero(mask)].copy()
            selected[column] = values[column][mask]
            populations[column] = selected
    return {
        "selection_mode": "independent_marginals",
        "base": base,
        "masks": masks,
        "populations": populations,
        "diagnostics": pd.DataFrame(rows, columns=[
            "surface", "observable", "lower_percentile", "upper_percentile", "lower_threshold",
            "upper_threshold", "rows_base", "rows_finite", "rows_selected", "retained_fraction_of_finite",
        ]),
        "percentile_ranges": ranges,
        "surface_column": surface_column,
        "energy_column": energy_column,
    }


def apply_dataset_cleaning_cut(
    df,
    cut_mode="ellipse",
    theta_percentile_min=None,
    theta_percentile_max=None,
    ellipse_peak_fraction=None,
    angle_percentile_min=None,
    angle_percentile_max=None,
    *,
    energy_percentile_min=0.0,
    energy_percentile_max=99.0,
    energy_column="delta energy",
    surface_column="scoring_surface",
    attribute=None,
    return_populations=False,
    materialize=True,
):
    """
    Apply the selected cleaning cut: ellipse (row-wise), theta percentile or independent angle/energy percentile cuts.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        cut_mode: See the function body; the default is shown below. Default: 'ellipse'.
        theta_percentile_min: Percentile bound in [0, 100]. Default: None.
        theta_percentile_max: Percentile bound in [0, 100]. Default: None.
        ellipse_peak_fraction: See the function body; the default is shown below. Default: None.
        angle_percentile_min: Percentile bound in [0, 100]. Default: None.
        angle_percentile_max: Percentile bound in [0, 100]. Default: None.
        energy_percentile_min: Percentile bound in [0, 100]. Default: 0.0.
        energy_percentile_max: Percentile bound in [0, 100]. Default: 99.0.
        energy_column: See the function body; the default is shown below. Default: 'delta energy'.
        surface_column: See the function body; the default is shown below. Default: 'scoring_surface'.
        attribute: See the function body; the default is shown below. Default: None.
        return_populations: See the function body; the default is shown below. Default: False.
        materialize: See the function body; the default is shown below. Default: True.

    Returns:
        Filtered DataFrame, or the populations dict if `return_populations=True`.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "df must be a pandas DataFrame."
        )

    mode = str(cut_mode).strip().lower()

    # --------------------------------------------------------
    # Existing row-wise elliptical cut.
    # --------------------------------------------------------
    if mode == "ellipse":
        if return_populations or attribute is not None:
            raise ValueError(
                "Ellipse mode returns one row-wise selected "
                "DataFrame."
            )

        if ellipse_peak_fraction is None:
            raise ValueError(
                "ellipse_peak_fraction is required "
                "in ellipse mode."
            )

        fraction = float(ellipse_peak_fraction)

        if (
            not np.isfinite(fraction)
            or not 0.0 < fraction < 1.0
        ):
            raise ValueError(
                "ellipse_peak_fraction must satisfy "
                "0 < fraction < 1."
            )

        return ellipse_cut(
            df,
            pairs=[
                ("x - coordinate", "x_prime"),
                ("y - coordinate", "y_prime"),
            ],
            peak_fraction=fraction,
            robust=True,
        )

    # --------------------------------------------------------
    # Independent percentile settings.
    # Explicit caller values override these defaults.
    # --------------------------------------------------------
    ranges = {
        "x_prime": (
            2.0
            if angle_percentile_min is None
            else float(angle_percentile_min),

            98.0
            if angle_percentile_max is None
            else float(angle_percentile_max),
        ),

        "y_prime": (
            2.0
            if angle_percentile_min is None
            else float(angle_percentile_min),

            98.0
            if angle_percentile_max is None
            else float(angle_percentile_max),
        ),

        "theta": (
            0.0
            if theta_percentile_min is None
            else float(theta_percentile_min),

            99.0
            if theta_percentile_max is None
            else float(theta_percentile_max),
        ),

        energy_column: (
            float(energy_percentile_min),
            float(energy_percentile_max),
        ),
    }

    if len(ranges) != 4:
        raise ValueError(
            "energy_column must differ from "
            "x_prime, y_prime and theta."
        )

    # --------------------------------------------------------
    # Independent populations.
    # --------------------------------------------------------
    if mode in (
        "angle_percentile",
        "independent_percentile",
    ):
        if return_populations:
            if attribute is not None:
                raise ValueError(
                    "Choose attribute OR "
                    "return_populations=True, not both."
                )

            return independent_attribute_populations(
                df,
                surface_column=surface_column,
                energy_column=energy_column,
                percentile_ranges=ranges,
                materialize=materialize,
            )

        if attribute is None:
            raise ValueError(
                "Independent cuts cannot return one common "
                "population. Specify attribute='x_prime', "
                "'y_prime', 'theta' or the energy column, "
                "or use return_populations=True."
            )

    # --------------------------------------------------------
    # Standalone theta selection.
    # --------------------------------------------------------
    elif mode == "theta":
        if (
            return_populations
            or attribute not in (None, "theta")
        ):
            raise ValueError(
                "Theta mode returns only the "
                "theta-selected DataFrame."
            )

        attribute = "theta"

    else:
        raise ValueError(
            "Use ellipse, theta, angle_percentile "
            "or independent_percentile."
        )

    # --------------------------------------------------------
    # Return one independently selected population.
    # This branch needs only the requested observable.
    # --------------------------------------------------------
    if attribute not in ranges:
        raise ValueError(
            f"Unsupported observable: {attribute!r}"
        )

    lower_percentile, upper_percentile = ranges[attribute]

    if not (
        np.isfinite(lower_percentile)
        and np.isfinite(upper_percentile)
        and 0.0 <= lower_percentile
        < upper_percentile <= 100.0
    ):
        raise ValueError(
            "Percentiles must satisfy "
            "0 <= lower < upper <= 100."
        )

    work = df

    # Calculate theta from original angles, before their cuts.
    if attribute == "theta" and "theta" not in df:
        if not {"x_prime", "y_prime"}.issubset(df.columns):
            raise KeyError(
                "Original x_prime/y_prime are required "
                "to calculate theta."
            )

        work = df.copy()

        xp = pd.to_numeric(
            df["x_prime"],
            errors="coerce",
        ).to_numpy(float)

        yp = pd.to_numeric(
            df["y_prime"],
            errors="coerce",
        ).to_numpy(float)

        work["theta"] = np.hypot(xp, yp)

    if attribute not in work:
        raise KeyError(
            f"Missing observable column: {attribute}"
        )

    if surface_column is None:
        groups = [
            (
                None,
                np.arange(len(work), dtype=int),
            )
        ]

    else:
        if surface_column not in work:
            raise KeyError(
                f"Missing {surface_column}. "
                "Use surface_column=None for "
                "a single-surface input."
            )

        if work[surface_column].isna().any():
            raise ValueError(
                "Assign/filter missing scoring surfaces "
                "before applying the cut."
            )

        groups = work.groupby(
            surface_column,
            sort=False,
            observed=True,
        ).indices.items()

    values = pd.to_numeric(
        work[attribute],
        errors="coerce",
    ).to_numpy(float)

    mask = np.zeros(
        len(work),
        dtype=bool,
    )

    for surface, positions in groups:
        positions = np.asarray(
            positions,
            dtype=int,
        )

        sample = values[positions]
        finite = np.isfinite(sample)

        if not np.any(finite):
            continue

        low, high = np.percentile(
            sample[finite],
            [
                lower_percentile,
                upper_percentile,
            ],
        )

        mask[positions] = (
            finite
            & (sample >= low)
            & (sample <= high)
        )

    result = work.iloc[
        np.flatnonzero(mask)
    ].copy()

    result[attribute] = values[mask]

    return result


def percentile_cut(percentile_ranges, df, cols):
    """
    Apply percentile ranges to the selected columns.

    Args:
        percentile_ranges: See the function body; the default is shown below.
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        cols: See the function body; the default is shown below.

    Returns:
        Filtered DataFrame.
    """
    if not cols or df.empty:
        return df.copy()

    df_out = df.copy()
    for col in cols:
        p_low, p_high = percentile_ranges[col]
        col_data = df_out[col].dropna().values
        low_c = np.percentile(col_data, p_low)
        high_c = np.percentile(col_data, p_high)
        mask_col = (df_out[col] >= low_c) & (df_out[col] <= high_c)
        df_out.loc[~mask_col, col] = np.nan
    return df_out

########################################
# 8. Functions for surfaces analysis
########################################

def analyze_surface_masked(
    df_masked,
    z_position,
    label,
    ripple_filters,
    positions_scoring,
    particle_type,
):
    """
    Perform all fits and variation analysis of one scoring surface using only the masked data.

    Args:
        df_masked: See the function body; the default is shown below.
        z_position: Scoring-surface position (same units as `scoring_surface`).
        label: Text label of the dataset (logs and plot titles).
        ripple_filters: True if the ripple filters are in the beam line.
        positions_scoring: Scoring-surface positions [cm], in beam order.
        particle_type: Particle species, 'proton' or 'carbon ion'.

    Returns:
        (statistics dict, surface DataFrame, surface DataFrame with variations).
    """

    surface_df = df_masked.loc[
        df_masked["scoring_surface"] == z_position
    ].copy()

    if surface_df.empty:
        raise ValueError(
            f"No masked particles found at "
            f"z = {z_position}."
        )

    # ---------------------------------------------------------------
    # Main spatial and angular fits:
    # all performed on the masked DataFrame.
    # ---------------------------------------------------------------

    (
        _,
        _,
        A_x,
        mu_x,
        sigma_x,
        _,
    ) = gaussian_curve(
        surface_df,
        "x - coordinate",
    )

    (
        _,
        _,
        A_y,
        mu_y,
        sigma_y,
        _,
    ) = gaussian_curve(
        surface_df,
        "y - coordinate",
    )

    (
        _,
        _,
        A_xp,
        mu_xp,
        sigma_xp,
        _,
    ) = gaussian_curve(
        surface_df,
        "x_prime",
    )

    (
        _,
        _,
        A_yp,
        mu_yp,
        sigma_yp,
        _,
    ) = gaussian_curve(
        surface_df,
        "y_prime",
    )

    # ---------------------------------------------------------------
    # Energy fit:
    # performed on the masked DataFrame.
    # ---------------------------------------------------------------

    energy_fit_function = energy_fit_function_for_surface(
        z_position,
        positions_scoring,
        ripple_filters,
    )

    energy_binning = make_auto_binning_from_dataframe(
        df=df_masked,
        column="delta energy",
    )

    if energy_fit_function is langau_curve:
        x_scale_factor = (
            1.0 if particle_type == "proton" else 0.05
        )

        (
            _,
            _,
            _,
            mu_delta_energy,
            _,
            sigma_delta_energy,
        ) = energy_fit_function(
            surface_df,
            "delta energy",
            binning=energy_binning,
            x_scale_factor=x_scale_factor,
        )

    else:
        (
            _,
            _,
            _,
            mu_delta_energy,
            _,
            sigma_delta_energy,
        ) = energy_fit_function(
            surface_df,
            "delta energy",
            binning=energy_binning,
        )

    # ---------------------------------------------------------------
    # Theta fit:
    # performed on the masked DataFrame.
    # ---------------------------------------------------------------

    (
        _,
        _,
        theta_peak,
        A_theta,
        B_theta,
        sigma_theta,
        _,
        _,
    ) = fit_theta(
        surface_df,
        "theta",
    )

    # ---------------------------------------------------------------
    # Twiss statistical parameters:
    # performed on the masked DataFrame.
    # ---------------------------------------------------------------

    (
        emittance_x,
        alpha_x,
        beta_x,
        gamma_x,
    ) = beam_parameters(
        surface_df,
        "x - coordinate",
        "x_prime",
    )

    (
        emittance_y,
        alpha_y,
        beta_y,
        gamma_y,
    ) = beam_parameters(
        surface_df,
        "y - coordinate",
        "y_prime",
    )

    cov_x_stat = np.cov(
        surface_df["x - coordinate"],
        surface_df["x_prime"],
        ddof=0,
    )[0, 1]

    cov_y_stat = np.cov(
        surface_df["y - coordinate"],
        surface_df["y_prime"],
        ddof=0,
    )[0, 1]

    # ---------------------------------------------------------------
    # Variations:
    #
    # IMPORTANT:
    # calculate_variations receives the complete masked DataFrame,
    # not only the current surface.
    #
    # No percentile cut is applied afterwards.
    # ---------------------------------------------------------------

    (
        df_masked_variations,
        _,
        _,
        _,
        _,
    ) = calculate_variations(
        df_masked,
        z_position,
        label,
    )

    df_masked_variations = df_masked_variations.copy()
    surface_df_masked_variations = df_masked_variations[df_masked_variations['scoring_surface'] == z_position].copy()

    if df_masked_variations.empty:
        raise ValueError(
            f"No masked variation data found at "
            f"z = {z_position}."
        )

    (
        _,
        _,
        _,
        mu_var_xp,
        sigma_var_xp,
        _,
    ) = gaussian_curve(
        surface_df_masked_variations,
        "delta_xp",
    )

    (
        _,
        _,
        _,
        mu_var_yp,
        sigma_var_yp,
        _,
    ) = gaussian_curve(
        surface_df_masked_variations,
        "delta_yp",
    )
    

    variation_energy_fit_function = (
        energy_fit_function_for_surface_diff(
            z_position,
            positions_scoring,
            ripple_filters,
        )
    )

    variation_energy_binning = (
        make_auto_binning_from_dataframe(
            df=df_masked_variations,
            column="delta_energy",
        )
    )

    if variation_energy_fit_function is langau_curve:
        x_scale_factor = (
            1.0
            if particle_type == "proton"
            else 0.05
        )

        (
            _,
            _,
            _,
            mpv,
            _,
            sigma_var_delta_energy,
        ) = variation_energy_fit_function(
            surface_df_masked_variations,
            "delta_energy",
            binning=variation_energy_binning,
            x_scale_factor=x_scale_factor,
        )

    else:
        (
            _,
            _,
            _,
            mpv,
            _,
            sigma_var_delta_energy,
        ) = variation_energy_fit_function(
            surface_df_masked_variations,
            "delta_energy",
            binning=variation_energy_binning,
        )

    (
        _,
        _,
        _,
        _,
        _,
        sigma_var_theta,
        _,
        _,
    ) = fit_theta(
        surface_df_masked_variations,
        "delta_theta",
    )

    statistics = {
        "z_position": z_position,
        "counts": len(surface_df),

        "max delta energy": surface_df[
            "delta energy"
        ].max(),

        "theta": surface_df[
            "theta"
        ].to_numpy(
            dtype=float
        ),

        "min theta": surface_df[
            "theta"
        ].min(),

        "std_xp": surface_df[
            "x_prime"
        ].std(),

        "std_yp": surface_df[
            "y_prime"
        ].std(),

        "emittance_x": emittance_x,
        "alpha_x": alpha_x,
        "beta_x": beta_x,
        "gamma_x": gamma_x,

        "emittance_y": emittance_y,
        "alpha_y": alpha_y,
        "beta_y": beta_y,
        "gamma_y": gamma_y,

        "cov_x": cov_x_stat,
        "cov_y": cov_y_stat,

        "A_x": A_x,
        "mu_x": mu_x,
        "sigma_x": sigma_x,

        "A_y": A_y,
        "mu_y": mu_y,
        "sigma_y": sigma_y,

        "A_xp": A_xp,
        "mu_xp": mu_xp,
        "sigma_xp": sigma_xp,

        "A_yp": A_yp,
        "mu_yp": mu_yp,
        "sigma_yp": sigma_yp,

        "mu_delta_energy": mu_delta_energy,
        "sigma_delta_energy": sigma_delta_energy,

        "theta_peak": theta_peak,
        "Atheta": A_theta,
        "Btheta": B_theta,
        "sigma_theta": sigma_theta,

        "mu_var_xp": mu_var_xp,
        "sigma_var_xp": sigma_var_xp,

        "mu_var_yp": mu_var_yp,
        "sigma_var_yp": sigma_var_yp,

        "mpv": mpv,
        "sigma_var_delta_energy": (
            sigma_var_delta_energy
        ),

        "sigma_var_theta": sigma_var_theta,
    }

    return (
        statistics,
        surface_df,
        surface_df_masked_variations,
    )


def analyze_surface_orig(df_original, df_filtered, z_position, label, ripple_filters, positions_scoring, particle_type):

    """
    Analyze one scoring surface from the original data (statistics and variations).

    Args:
        df_original: Original (unfiltered) dataset.
        df_filtered: Dataset after sequential-particle filtering.
        z_position: Scoring-surface position (same units as `scoring_surface`).
        label: Text label of the dataset (logs and plot titles).
        ripple_filters: True if the ripple filters are in the beam line.
        positions_scoring: Scoring-surface positions [cm], in beam order.
        particle_type: Particle species, 'proton' or 'carbon ion'.

    Returns:
        (statistics, surface_df, surface_df_var).
    """
    surface_df = df_original[df_original['scoring_surface'] == z_position].copy()

    _, _, A_x, mu_x, sigma_x, _ = gaussian_curve(surface_df, 'x - coordinate')
    _, _, A_y,mu_y, sigma_y, _= gaussian_curve(surface_df, 'y - coordinate')
    _, _, A_xp, mu_xp, sigma_xp, _  = gaussian_curve(surface_df, 'x_prime')
    _, _, A_yp, mu_yp, sigma_yp, _= gaussian_curve(surface_df, 'y_prime')
    fit_func = energy_fit_function_for_surface(z_position, positions_scoring, ripple_filters)

    if fit_func is langau_curve:
        x_scale_factor = 1.0 if particle_type == "proton" else 0.1
        _, _, _, mu_energy, _, sigma_delta_energy = fit_func(
            surface_df,
            'delta energy',
            binning=make_auto_binning_from_dataframe(surface_df, column='delta energy'),
            x_scale_factor=x_scale_factor
        )
    else:
        _, _, _, mu_energy, _, sigma_delta_energy = fit_func(
            surface_df,
            'delta energy',
            binning=make_auto_binning_from_dataframe(surface_df, column='delta energy')
        )
    _, _,_, _, _, sigma_theta, _,_ = fit_theta (surface_df, 'theta')
    

    df_filtered_variations, _, _, _, _ = calculate_variations(df_filtered, z_position, label)
    surface_df_filtered_variations = df_filtered_variations[df_filtered_variations['scoring_surface'] == z_position].copy()
    
    value_ranges_orig = {
        'delta_xp': (1, 99),
        'delta_yp': (1, 99),
        'delta_energy': (0, 99),
        'delta_theta': (5, 100)}
    selected_cols_orig = ['delta_xp', 'delta_yp', 'delta_energy', 'delta_theta']
    surface_df_var = percentile_cut(value_ranges_orig, surface_df_filtered_variations, selected_cols_orig)

    _,_, _, mu_var_xp, sigma_var_xp,_= gaussian_curve(surface_df_var,'delta_xp')
    _,_, _, mu_var_yp, sigma_var_yp,_= gaussian_curve(surface_df_var, 'delta_yp')
    fit_func = energy_fit_function_for_surface_diff(z_position, positions_scoring, ripple_filters)

    if fit_func is langau_curve:
        x_scale_factor = 1.0 if particle_type == "proton" else 0.1
        _, _, _, mpv, _, sigma_var_delta_energy = fit_func(
            surface_df_var,
            'delta_energy',
            binning=make_auto_binning_from_dataframe(surface_df_var, column='delta_energy'),
            x_scale_factor=x_scale_factor
        )
    else:
        _, _, _, mpv, _, sigma_var_delta_energy = fit_func(
            surface_df_var,
            'delta_energy',
            binning=make_auto_binning_from_dataframe(surface_df_var, column='delta_energy')
        )
    _, _,_, _, _, sigma_var_theta, _,_ = fit_theta (surface_df_var,'delta_theta')


    statistics = {
        'z_position': z_position,
        'counts': len(surface_df),
        'max delta energy': surface_df ['delta energy'].max(),
        'theta': surface_df['theta'].values,
        'min theta': surface_df['theta'].min(),
        'sigma_theta': sigma_theta,
        #'std_xp':surface_df['x_prime'].std(),
        #'std_yp':surface_df['y_prime'].std(),

        'A_x': A_x,
        'mu_x': mu_x,
        'sigma_x': sigma_x,
        'A_y': A_y,
        'mu_y': mu_y,
        'sigma_y': sigma_y,
        'A_xp': A_xp,
        'mu_xp': mu_xp,
        'sigma_xp': sigma_xp,
        'A_yp': A_yp,
        'mu_yp': mu_yp,
        'sigma_yp': sigma_yp,

        'sigma_delta_energy': sigma_delta_energy,
        
        'sigma_var_xp': sigma_var_xp,
        'sigma_var_yp': sigma_var_yp,
        'sigma_var_delta_energy': sigma_var_delta_energy,
        'mu_var_xp': mu_var_xp,
        'mu_var_yp': mu_var_yp,
        'mpv': mpv,
        'sigma_var_theta': sigma_var_theta
    }

    return statistics, surface_df, surface_df_var


def analyze_surface_filt(df, surface_data_original_cut,  z_position, label, ripple_filters, positions_scoring, particle_type):
    
    """
    Analyze one scoring surface from the filtered data, with respect to the original cut.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        surface_data_original_cut: See the function body; the default is shown below.
        z_position: Scoring-surface position (same units as `scoring_surface`).
        label: Text label of the dataset (logs and plot titles).
        ripple_filters: True if the ripple filters are in the beam line.
        positions_scoring: Scoring-surface positions [cm], in beam order.
        particle_type: Particle species, 'proton' or 'carbon ion'.

    Returns:
        (statistics, surface_df, surface_df_variations).
    """
    surface_df = df[df['scoring_surface'] == z_position].copy()


    print (surface_df.columns)

    
    _, _, A_x, mu_x, sigma_x, _ = gaussian_curve(surface_df, 'x - coordinate')
    _, _, A_y,mu_y, sigma_y, _= gaussian_curve(surface_df, 'y - coordinate')
    _, _, A_xp, mu_xp, sigma_xp, _  = gaussian_curve(surface_df, 'x_prime')
    _, _, A_yp, mu_yp, sigma_yp, _= gaussian_curve(surface_df, 'y_prime')
    fit_func = energy_fit_function_for_surface(z_position, positions_scoring, ripple_filters)
    df_variations, _, _, _, _ = calculate_variations(df, z_position, label)
    surface_df_variations = df_variations[df_variations['scoring_surface'] == z_position].copy()

    if fit_func is langau_curve:
        x_scale_factor = 1.0 if particle_type == "proton" else 0.1
        _, _, _, mu_delta_energy, _, sigma_delta_energy = fit_func(
            surface_df,
            'delta energy',
            binning=make_auto_binning_from_dataframe(surface_df_variations, column='delta energy'),
            x_scale_factor=x_scale_factor
        )
    else:
        _, _, _, mu_delta_energy, _, sigma_delta_energy = fit_func(
            surface_df,
            'delta energy',
            binning=make_auto_binning_from_dataframe(surface_df_variations, column='delta energy')
        )
    _, _, theta_peak, A_theta, B_theta, sigma_theta, _,_ = fit_theta (surface_df, 'theta')

    emittance_x, alpha_x, beta_x, gamma_x = beam_parameters(surface_df, 'x - coordinate', 'x_prime')
    emittance_y, alpha_y, beta_y, gamma_y = beam_parameters(surface_df, 'y - coordinate', 'y_prime')

        # Momenti diretti nel piano x-x'.
    values_x = surface_df[
        ["x - coordinate", "x_prime"]
    ].to_numpy(dtype=float)

    values_x = values_x[
        np.all(np.isfinite(values_x), axis=1)
    ]

    if len(values_x) < 2:
        raise ValueError(
            f"Troppo poche coppie finite x-x' a z={z_position}."
        )

    P_measured_x = np.cov(
        values_x.T,
        ddof=0,
    )

    variance_x = float(P_measured_x[0, 0])
    cov_x_stat = float(P_measured_x[0, 1])
    variance_xp = float(P_measured_x[1, 1])

    # Momenti diretti nel piano y-y'.
    values_y = surface_df[
        ["y - coordinate", "y_prime"]
    ].to_numpy(dtype=float)

    values_y = values_y[
        np.all(np.isfinite(values_y), axis=1)
    ]

    if len(values_y) < 2:
        raise ValueError(
            f"Troppo poche coppie finite y-y' a z={z_position}."
        )

    P_measured_y = np.cov(
        values_y.T,
        ddof=0,
    )

    variance_y = float(P_measured_y[0, 0])
    cov_y_stat = float(P_measured_y[0, 1])
    variance_yp = float(P_measured_y[1, 1])

    #_, _, mut_x, sigmat_x, dft_x = tstudent_fit_on_hist_with_baseline(surface_df, 'x - coordinate')
    #_, _, mut_y, sigmat_y, dft_y = tstudent_fit_on_hist_with_baseline(surface_df, 'y - coordinate')
    #_, _, mut_xp, sigmat_xp, dft_xp  = tstudent_fit_on_hist_with_baseline(surface_df, 'x_prime')
    #_, _, mut_yp, sigmat_yp,dft_yp= tstudent_fit_on_hist_with_baseline(surface_df, 'y_prime')

    
    statistics = {
        'z_position': z_position,
        'counts': len(surface_df),
        'max delta energy': surface_df ['delta energy'].max(),
        'theta': surface_df['theta'].values,
        'min theta': surface_df['theta'].min(),
        'std_xp':surface_df['x_prime'].std(),
        'std_yp':surface_df['y_prime'].std(),

        'emittance_x': emittance_x,
        'alpha_x': alpha_x,
        'beta_x': beta_x,
        'gamma_x': gamma_x,
        'emittance_y': emittance_y,
        'alpha_y': alpha_y,
        'beta_y': beta_y,
        'gamma_y': gamma_y,

        'mu_delta_energy': mu_delta_energy,
        'sigma_delta_energy': sigma_delta_energy,
        'sigma_theta': sigma_theta,
        'theta_peak': theta_peak,
        'Atheta': A_theta,
        'Btheta': B_theta,

        'cov_x': cov_x_stat,
        'cov_y': cov_y_stat,

        'A_x': A_x,
        'mu_x': mu_x,
        'sigma_x': sigma_x,
        'A_y': A_y,
        'mu_y': mu_y,
        'sigma_y': sigma_y,
        'A_xp': A_xp,
        'mu_xp': mu_xp,
        'sigma_xp': sigma_xp,
        'A_yp': A_yp,
        'mu_yp': mu_yp,
        'sigma_yp': sigma_yp,

        #'mut_x': mut_x,
        #'mut_xp': mut_xp,
        #'mut_y': mut_y,
        #'mut_yp': mut_yp, 

        #'dft_x': dft_x,
        #'dft_xp': dft_xp,
        #'dft_y': dft_y,
        #'dft_yp': dft_yp,

        #'sigmat_x': sigmat_x,
        #'sigmat_xp': sigmat_xp,
        #'sigmat_y': sigmat_y,
        #'sigmat_yp': sigmat_yp,

    }
    return statistics, surface_df, surface_df_variations

########################################
# 9. Functions for full dataset analysis
########################################

def analyze_dataset(
    df_original,
    df_filtered,
    label,
    positions_scoring,
    ripple_filters=False,
    particle_type="proton",
    cleaning_cut_mode="ellipse",
    theta_percentile_min=0.0,
    theta_percentile_max=99.0,
    ellipse_peak_fraction=0.1,
    angle_percentile_min=2.0,
    angle_percentile_max=98.0,
    *,
    energy_percentile_min=0.0,
    energy_percentile_max=99.0,
    min_population_size=20,
    store_independent_populations=True,
):
    """
    Analyze all scoring surfaces of a dataset (original, filtered, cleaned/masked) with row-wise or independent marginal cleaning.

    Args:
        df_original: Original (unfiltered) dataset.
        df_filtered: Dataset after sequential-particle filtering.
        label: Text label of the dataset (logs and plot titles).
        positions_scoring: Scoring-surface positions [cm], in beam order.
        ripple_filters: True if the ripple filters are in the beam line. Default: False.
        particle_type: Particle species, 'proton' or 'carbon ion'. Default: 'proton'.
        cleaning_cut_mode: See the function body; the default is shown below. Default: 'ellipse'.
        theta_percentile_min: Percentile bound in [0, 100]. Default: 0.0.
        theta_percentile_max: Percentile bound in [0, 100]. Default: 99.0.
        ellipse_peak_fraction: See the function body; the default is shown below. Default: 0.1.
        angle_percentile_min: Percentile bound in [0, 100]. Default: 2.0.
        angle_percentile_max: Percentile bound in [0, 100]. Default: 98.0.
        energy_percentile_min: Percentile bound in [0, 100]. Default: 0.0.
        energy_percentile_max: Percentile bound in [0, 100]. Default: 99.0.
        min_population_size: See the function body; the default is shown below. Default: 20.
        store_independent_populations: See the function body; the default is shown below. Default: True.

    Returns:
        Tuple of result lists, complete DataFrames, per-surface data and plots.
    """
    if not isinstance(df_original, pd.DataFrame) or not isinstance(df_filtered, pd.DataFrame):
        raise TypeError("df_original and df_filtered must be pandas DataFrames")
    if df_original.empty or df_filtered.empty:
        raise ValueError(f"{label}: original and filtered data must be nonempty")
    for name, frame in (("df_original", df_original), ("df_filtered", df_filtered)):
        if not frame.columns.is_unique or "scoring_surface" not in frame:
            raise ValueError(f"{name}: unique columns and scoring_surface are required")
    positions = np.asarray(list(positions_scoring), dtype=float)
    if positions.size == 0 or not np.all(np.isfinite(positions)):
        raise ValueError("positions_scoring must contain finite positions")
    if len(np.unique(positions)) != len(positions):
        raise ValueError("positions_scoring must not contain duplicates")
    positions_scoring = positions.tolist()
    mode = str(cleaning_cut_mode).strip().lower()
    independent = mode in ("angle_percentile", "independent_percentile")
    if mode not in ("ellipse", "theta", "angle_percentile", "independent_percentile"):
        raise ValueError("Use ellipse, theta, angle_percentile or independent_percentile")
    if isinstance(min_population_size, bool) or int(min_population_size) != min_population_size or min_population_size < 3:
        raise ValueError("min_population_size must be an integer >= 3")
    min_population_size = int(min_population_size)
    ranges = {
        "x_prime": (angle_percentile_min, angle_percentile_max),
        "y_prime": (angle_percentile_min, angle_percentile_max),
        "theta": (theta_percentile_min, theta_percentile_max),
        "delta energy": (energy_percentile_min, energy_percentile_max),
    }
    relevant = list(ranges) if independent else (["theta"] if mode == "theta" else [])
    for column in relevant:
        lo, hi = map(float, ranges[column])
        if not (np.isfinite(lo) and np.isfinite(hi) and 0 <= lo < hi <= 100):
            raise ValueError(f"{column}: require 0 <= lower < upper <= 100")
        ranges[column] = (lo, hi)
    if mode == "ellipse":
        fraction = float(ellipse_peak_fraction)
        if not np.isfinite(fraction) or not 0 < fraction < 1:
            raise ValueError("ellipse_peak_fraction must be in (0,1)")

    original = df_original.copy()
    filtered = df_filtered.copy()
    for frame in (original, filtered):
        frame["scoring_surface"] = pd.to_numeric(frame["scoring_surface"], errors="coerce")
        if "theta" not in frame and {"x_prime", "y_prime"}.issubset(frame.columns):
            frame["theta"] = np.hypot(pd.to_numeric(frame["x_prime"], errors="coerce"),
                                       pd.to_numeric(frame["y_prime"], errors="coerce"))
        # Canonical positions let existing equality-based helpers match the same surfaces.
        z = frame["scoring_surface"].to_numpy(float)
        for position in positions:
            frame.loc[np.isclose(z, position, rtol=0, atol=1e-9), "scoring_surface"] = position

    def at_surface(frame, position):
        z = pd.to_numeric(frame["scoring_surface"], errors="coerce").to_numpy(float)
        return frame.iloc[np.flatnonzero(np.isclose(z, position, rtol=0, atol=1e-9))].copy()

    def concat(parts, columns=None):
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)

    original_parts, filtered_parts, rowwise_parts = [], [], []
    print(f"\n========== ANALYZE DATASET: {label} ==========")
    print(f"Cleaning mode: {mode}")
    for position in positions:
        raw = at_surface(original, position)
        base = at_surface(filtered, position)
        if base.empty:
            if independent:
                raise ValueError(f"{label}, z={position:g}: missing base surface; cannot preserve the requested differential intervals")
            print(f"WARNING: {label}, z={position:g}: no filtered rows; skipped")
            continue
        original_parts.append(raw)
        filtered_parts.append(base)
        if not independent:
            cleaned = apply_dataset_cleaning_cut(
                base, cut_mode=mode,
                theta_percentile_min=theta_percentile_min,
                theta_percentile_max=theta_percentile_max,
                ellipse_peak_fraction=ellipse_peak_fraction,
            )
            rowwise_parts.append(cleaned)
    df_filtered_complete = concat(filtered_parts, filtered.columns)
    if df_filtered_complete.empty:
        raise ValueError(f"{label}: no filtered rows at the requested scoring surfaces")

    selection = None
    if independent:
        required = {"x - coordinate", "y - coordinate", "x_prime", "y_prime", "theta", "delta energy"}
        if required - set(df_filtered_complete):
            raise KeyError(f"Missing analysis columns: {sorted(required-set(df_filtered_complete))}")
        selection = apply_dataset_cleaning_cut(
            df_filtered_complete, cut_mode="angle_percentile",
            angle_percentile_min=ranges["x_prime"][0], angle_percentile_max=ranges["x_prime"][1],
            theta_percentile_min=ranges["theta"][0], theta_percentile_max=ranges["theta"][1],
            energy_percentile_min=ranges["delta energy"][0], energy_percentile_max=ranges["delta energy"][1],
            energy_column="delta energy", surface_column="scoring_surface",
            return_populations=True, materialize=False,
        )
        df_filtered_complete = selection["base"]
        masks = selection["masks"]
        families = {
            "x_prime": [ "x - coordinate", "x_prime"],
            "y_prime": ["y - coordinate", "y_prime"],
            "theta": ["theta"], 
            "delta energy": ["delta energy"],
        }

        def masked_view(frame, source_positions, include_variations=False):
            view = frame.copy()
            for observable, columns in families.items():
                columns = list(columns)
                if include_variations:
                    columns.append({"x_prime":"delta_xp", "y_prime":"delta_yp", "theta":"delta_theta",
                                    "delta energy":"delta_energy"}[observable])
                keep = masks[observable][source_positions]
                for column in columns:
                    if column in view:
                        values = pd.to_numeric(view[column], errors="coerce").to_numpy(float).copy()
                        values[~keep] = np.nan
                        view[column] = values
            return view

        df_masked_complete = masked_view(df_filtered_complete, np.arange(len(df_filtered_complete)))
        # Preserve a current-row identity across the history merge.
        marker = "__independent_current_row__"
        while marker in df_filtered_complete:
            marker += "_"
        variation_base = df_filtered_complete.copy()
        variation_base[marker] = np.arange(len(variation_base))
        if len(np.unique(variation_base["scoring_surface"])) > 1:
            if "particle_id" not in variation_base:
                raise KeyError("Differential analysis across surfaces requires particle_id")
            if variation_base["particle_id"].isna().any() or variation_base.duplicated(["scoring_surface", "particle_id"]).any():
                raise ValueError("particle_id must be nonmissing and unique within each surface for history matching")
    else:
        df_masked_complete = concat(rowwise_parts, filtered.columns)

    def finite_values(frame, column):
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(float)
        return values[np.isfinite(values)]

    def require_population(frame, column, position):
        count = len(finite_values(frame, column))
        if count < min_population_size:
            raise ValueError(f"{label}, z={position:g}, {column}: only {count} finite selected values; "
                             f"need at least {min_population_size}")
        return count

    def gaussian_fit(frame, column, position):
        require_population(frame, column, position)
        fit = gaussian_curve(frame, column)
        return float(fit[2]), float(fit[3]), float(fit[4])

    def energy_fit(frame, column, position, differential=False):
        require_population(frame, column, position)
        choose = energy_fit_function_for_surface_diff if differential else energy_fit_function_for_surface
        function = choose(position, positions_scoring, ripple_filters)
        kwargs = {"binning": make_auto_binning_from_dataframe(frame, column=column)}
        if function is langau_curve:
            kwargs["x_scale_factor"] = 1.0 if particle_type == "proton" else 0.05
        fit = function(frame, column, **kwargs)
        return float(fit[3]), float(fit[5])

    def theta_fit(frame, column, position):
        require_population(frame, column, position)
        fit = fit_theta(frame, column)
        return tuple(float(fit[i]) for i in (2, 3, 4, 5))

    def paired_moments(frame, plane, position):
        columns = [f"{plane} - coordinate", f"{plane}_prime"]
        values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        values = values[np.isfinite(values).all(axis=1)]
        if len(values) < min_population_size:
            raise ValueError(f"{label}, z={position:g}: too few finite {plane}/{plane}' pairs")
        covariance = np.cov(values.T, ddof=0)
        determinant = float(np.linalg.det(covariance))
        if not np.all(np.isfinite(covariance)) or determinant <= 0 or np.linalg.eigvalsh(covariance).min() <= 0:
            raise ValueError(f"{label}, z={position:g}: nonpositive selected covariance in plane {plane}")
        emittance = float(np.sqrt(determinant))
        return covariance, emittance, -float(covariance[0,1])/emittance, float(covariance[0,0])/emittance, float(covariance[1,1])/emittance, len(values)

    results_original, results_filtered, results_masked = [], [], []
    stored_surface_plots, stored_distribution_plots = [], []
    all_variations_masked, all_variations_filtered, masked_surface_parts = [], [], []

    for position in positions:
        raw = at_surface(original, position)
        base = at_surface(df_filtered_complete, position)
        if raw.empty or base.empty:
            print(f"WARNING: {label}, z={position:g}: missing original/filtered data; statistics skipped")
            continue
        if not independent and at_surface(df_masked_complete, position).empty:
            print(f"WARNING: {label}, z={position:g}: no rows passed {mode}; statistics skipped")
            continue
        statistics_original, _, original_variations = analyze_surface_orig(
            original, df_filtered_complete, position, label,
            ripple_filters=ripple_filters, positions_scoring=positions_scoring, particle_type=particle_type,
        )
        statistics_filtered, _, filtered_variations = analyze_surface_filt(
            base, original_variations, position, label,
            ripple_filters=ripple_filters, positions_scoring=positions_scoring, particle_type=particle_type,
        )
        populations = None
        local_masks = None
        if independent:
            global_positions = base.index.to_numpy(dtype=int)
            local_masks = {column: masks[column][global_positions].copy() for column in ranges}
            populations = {column: base.iloc[np.flatnonzero(local_masks[column])].copy() for column in ranges}
            px, py, pt, pe = (populations[c] for c in ("x_prime", "y_prime", "theta", "delta energy"))
            stats = {"z_position": float(position), "counts": np.nan, "counts_base_surface": len(base),
                     "counts_meaning": "no common cleaned population; use counts_by_observable",
                     "cleaning_cut_mode": "independent_percentile", "variation_selection": "current_surface_membership"}
            for key, frame, column in (("x",px,"x - coordinate"),("y",py,"y - coordinate"),
                                       ("xp",px,"x_prime"),("yp",py,"y_prime")):
                amplitude, mean, sigma = gaussian_fit(frame, column, position)
                stats.update({f"A_{key}":amplitude, f"mu_{key}":mean, f"sigma_{key}":sigma})
            for plane, frame in (("x",px),("y",py)):
                covariance, eps, alpha, beta, gamma, count = paired_moments(frame, plane, position)
                stats.update({f"cov_{plane}":float(covariance[0,1]), f"emittance_{plane}":eps,
                    f"alpha_{plane}":alpha, f"beta_{plane}":beta, f"gamma_{plane}":gamma,
                    f"covariance_matrix_{plane}":covariance, f"counts_pairs_{plane}":count,
                    f"sigma_{plane}_rms_pairs":float(np.sqrt(covariance[0,0])),
                    f"sigma_{plane}p_rms_pairs":float(np.sqrt(covariance[1,1]))})
            energy_mean, energy_sigma = energy_fit(pe, "delta energy", position)
            peak, amplitude, tail, sigma = theta_fit(pt, "theta", position)
            theta_values = finite_values(pt,"theta")
            stats.update({"mu_delta_energy":energy_mean, "sigma_delta_energy":energy_sigma,
                "max delta energy":float(finite_values(pe,"delta energy").max()),
                "theta":theta_values, "min theta":float(theta_values.min()),
                "theta_peak":peak, "Atheta":amplitude, "Btheta":tail, "sigma_theta":sigma,
                "std_xp":float(np.std(finite_values(px,"x_prime"),ddof=1)),
                "std_yp":float(np.std(finite_values(py,"y_prime"),ddof=1)),
                "counts_by_observable":{column:require_population(frame,column,position) for column,frame in populations.items()},
                "percentile_ranges":dict(selection["percentile_ranges"])})
            variations = calculate_variations(variation_base, position, label)[0]
            if marker not in variations:
                raise ValueError("calculate_variations must preserve current-row columns through the history merge")
            current_positions = variations[marker].to_numpy(dtype=int)
            variations = variations.drop(columns=marker).copy()
            differential_populations = {
                column:variations.iloc[np.flatnonzero(masks[column][current_positions])].copy()
                for column in ranges
            }
            if label == "Air" and np.isclose(
                position, positions_scoring[-1]
            ):
                for observable, column in (
                    ("x_prime", "delta_xp"),
                    ("y_prime", "delta_yp"),
                ):
                    before = finite_values(variations, column)
                    after = finite_values(
                        differential_populations[observable],
                        column,
                    )

                    print(f"\nCHECK CUT — {label}, z={position}, {column}")

                    for name, values in (
                        ("Prima del taglio", before),
                        ("Dopo il taglio", after),
                    ):
                        print(
                            name,
                            "N =", values.size,
                            "STD [mrad] =",
                            np.std(values, ddof=1)
                            if values.size > 1 else np.nan,
                        )
            counts_variations = {}
            for key, observable, column in (("xp","x_prime","delta_xp"),("yp","y_prime","delta_yp")):
                frame = differential_populations[observable]
                _, mean, sigma = gaussian_fit(frame,column,position)
                stats[f"mu_var_{key}"] = mean
                stats[f"sigma_var_{key}"] = sigma
                counts_variations[column] = len(finite_values(frame,column))
            mpv, sigma_energy = energy_fit(differential_populations["delta energy"],"delta_energy",position,True)
            _, _, _, sigma_theta = theta_fit(differential_populations["theta"],"delta_theta",position)
            stats.update(mpv=mpv, sigma_var_delta_energy=sigma_energy, sigma_var_theta=sigma_theta)
            counts_variations["delta_energy"] = len(finite_values(differential_populations["delta energy"],"delta_energy"))
            counts_variations["delta_theta"] = len(finite_values(differential_populations["theta"],"delta_theta"))
            stats["counts_by_variation"] = counts_variations
            for column,count in stats["counts_by_observable"].items():
                print(f"{label} | z={position:g} | {column}: {count}/{len(base)} selected")
            surface_masked = at_surface(df_masked_complete,position)
            masked_variations = masked_view(variations,current_positions,include_variations=True)
            stats["selection_diagnostics"] = selection["diagnostics"].loc[
                selection["diagnostics"]["surface"] == position].to_dict("records")
        else:
            stats, surface_masked, masked_variations = analyze_surface_masked(
                df_masked=df_masked_complete, z_position=position, label=label,
                ripple_filters=ripple_filters, positions_scoring=positions_scoring, particle_type=particle_type,
            )
            stats["cleaning_cut_mode"] = mode
            if mode == "theta":
                stats.update(theta_percentile_min=float(theta_percentile_min),theta_percentile_max=float(theta_percentile_max))
            else:
                stats["ellipse_peak_fraction"] = float(ellipse_peak_fraction)
        statistics_original["cleaning_cut_mode"] = "original"
        statistics_filtered["cleaning_cut_mode"] = "filtered"
        results_original.append(statistics_original.copy())
        results_filtered.append(statistics_filtered.copy())
        results_masked.append(stats.copy())
        all_variations_filtered.append(filtered_variations.copy())
        all_variations_masked.append(masked_variations.copy())
        masked_surface_parts.append(surface_masked.copy())
        extra = {"attribute_masks":local_masks, "independent_populations":independent}
        if independent and store_independent_populations:
            extra["attribute_populations"] = populations
        stored_surface_plots.append({
            "surface_df_original":raw.copy(), "surface_df_filtered":base.copy(),
            "surface_df_masked":surface_masked.copy(), "surface_data_masked":masked_variations.copy(),
            "surface_data_masked_cut":masked_variations.copy(), "z_position":float(position),
            "theta_peak":stats.get("theta_peak"), "A":stats.get("Atheta"), "B":stats.get("Btheta"),
            "sigma":stats.get("sigma_theta"), "label":label,
            "cleaning_cut_mode":"independent_percentile" if independent else mode, **extra,
        })
        stored_distribution_plots.append({
            "surface_df_original":raw.copy(), "surface_df_filtered":base.copy(),
            "surface_df_masked":surface_masked.copy(), "z_position":float(position), "label":label,
            "cleaning_cut_mode":"independent_percentile" if independent else mode, **extra,
        })
    surface_data_original = concat(original_parts, original.columns)
    surface_data_filtered = df_filtered_complete
    surface_data_masked = concat(masked_surface_parts, df_filtered_complete.columns)
    surface_data_masked_variations = concat(all_variations_masked)
    surface_data_filtered_variations = concat(all_variations_filtered)
    if independent:
        for frame in (df_masked_complete,surface_data_masked,surface_data_masked_variations):
            frame.attrs["population_representation"] = "independent column-masked view, not one cleaned population"
        print("Independent observable populations: no common cleaned-row count exists.")
        print(selection["diagnostics"].to_string(index=False))
    print(f"========== END ANALYSIS: {label} | mode={mode} ==========")
    return (
        results_original, results_filtered, results_masked,
        df_filtered_complete, df_masked_complete,
        surface_data_original, surface_data_filtered, surface_data_masked,
        stored_surface_plots, stored_distribution_plots,
        surface_data_masked_variations, surface_data_filtered_variations,
    )


def generate_comparison_dataframe(results_original_vacuum, results_original_air, positions_scoring):
    """
    Build the table of standard deviations (x, y, x', y', theta, energy loss and their variations) along the scoring surfaces for vacuum and air.

    Args:
        results_original_vacuum: See the function body; the default is shown below.
        results_original_air: See the function body; the default is shown below.
        positions_scoring: Scoring-surface positions [cm], in beam order.

    Returns:
        DataFrame with `z [cm]` and `STD(...) Vacuum/Air` columns.
    """
    data = {
        "z [cm]": positions_scoring,
        "STD(xp) Vacuum": [r["sigma_xp"] for r in results_original_vacuum],
        "STD(yp) Vacuum": [r["sigma_yp"] for r in results_original_vacuum],
        "STD(xp) Air":    [r["sigma_xp"] for r in results_original_air],
        "STD(yp) Air":    [r["sigma_yp"] for r in results_original_air],
        "STD(x) Vacuum": [r["sigma_x"] for r in results_original_vacuum],
        "STD(y) Vacuum": [r["sigma_y"] for r in results_original_vacuum],
        "STD(x) Air": [r["sigma_x"] for r in results_original_air],
        "STD(y) Air": [r["sigma_y"] for r in results_original_air],
        "STD(delta energy) Vacuum": [r["sigma_delta_energy"] for r in results_original_vacuum],
        "STD(delta energy) Air": [r["sigma_delta_energy"] for r in results_original_air],
        "STD (theta) Vacuum": [r["sigma_theta"] for r in results_original_vacuum],
        "STD (theta) Air": [r["sigma_theta"] for r in results_original_air],

        "STD(delta xp) Vacuum": [r["sigma_var_xp"] for r in results_original_vacuum],
        "STD(delta yp) Vacuum": [r["sigma_var_yp"] for r in results_original_vacuum],
        "STD(delta xp) Air": [r["sigma_var_xp"] for r in results_original_air],
        "STD(delta yp) Air": [r["sigma_var_yp"] for r in results_original_air],
        "MPV (mode energy) Vacuum": [r["mpv"] for r in results_original_vacuum],
        "MPV (mode energy) Air": [r["mpv"] for r in results_original_air],
        "STD(variation delta energy) Vacuum": [r["sigma_var_delta_energy"] for r in results_original_vacuum],
        "STD(variation delta energy) Air": [r["sigma_var_delta_energy"] for r in results_original_air],
        "STD (variation theta) Vacuum": [r["sigma_var_theta"] for r in results_original_vacuum],
        "STD (variation theta) Air": [r["sigma_var_theta"] for r in results_original_air],

    }
    dataframe_std = pd.DataFrame(data)


    return dataframe_std

def compute_all_stats(dataframe_std, ripple_filters): 

    """
    From the vacuum/air standard-deviation table, compute in quadrature the angular contribution of window, nozzle and air for x' and y' (different treatment with ripple filters) and print the analysis.

    Args:
        dataframe_std: See the function body; the default is shown below.
        ripple_filters: True if the ripple filters are in the beam line.

    Returns:
        Dict `stats_angle` with the per-scatterer contributions.
    """
    stats_angle = {}
    print("\033[1mAnalysis in angle.\033[0m")
    for attr in ['xp', 'yp']:

        vacuum_std = dataframe_std[f"STD({attr}) Vacuum"].values
        air_std = dataframe_std[f"STD({attr}) Air"].values
        vacuum_theta_std = dataframe_std[f"STD (theta) Vacuum"].values
        air_theta_std = dataframe_std[f"STD (theta) Air"].values

        vacuum_delta = dataframe_std[f"STD(delta {attr}) Vacuum"].values
        air_delta = dataframe_std[f"STD(delta {attr}) Air"].values
        vacuum_delta_theta = dataframe_std[f"STD (variation theta) Vacuum"].values

        if ripple_filters is False:

            window_angle_std = vacuum_std[0]
            window_theta_std = vacuum_theta_std[0]
            nozzle_angle_std = np.sqrt(vacuum_std[1]**2 - vacuum_std[0]**2)
            nozzle_theta_std = np.sqrt(vacuum_theta_std[1]**2 - vacuum_theta_std[0]**2)
            

            air_133 = np.sqrt(air_std[0]**2 - window_angle_std**2)
            air_160 = np.sqrt(air_std[1]**2 - air_std[0]**2 -nozzle_angle_std**2)
            air_293 = np.sqrt (air_std[1]**2 - nozzle_angle_std**2 - window_angle_std**2)
            air_600  = np.sqrt(air_std[2]**2 - air_std[1]**2)
            air_760 = np.sqrt(air_std[2]**2-air_std[0]**2-nozzle_angle_std**2)
            air_893 = np.sqrt(air_std[2]**2 - nozzle_angle_std**2 - window_angle_std**2)
            air_1000 = np.sqrt(air_std[3]**2 - air_std[2]**2)
            air_1600 = np.sqrt(air_std[3]**2 - air_std[1]**2)
            air_1760= np.sqrt(air_std[3]**2 - air_std[0]**2 - nozzle_angle_std**2)
            air_1893 = np.sqrt(air_std[3]**2 - nozzle_angle_std**2 - window_angle_std**2)


            check_133 = air_133 /np.sqrt(133)
            check_160 = air_160 / np.sqrt(160)
            check_293 = air_293/np.sqrt(293)
            check_600  = air_600  / np.sqrt(600)
            check_760 = air_760 / np.sqrt(760)
            check_893 = air_893 /np.sqrt(893)
            check_1000 = air_1000 / np.sqrt(1000)
            check_1600 = air_1600 / np.sqrt(1600)
            check_1760 = air_1760 / np.sqrt(1760)
            check_1893 = air_1893 / np.sqrt(1893)

            print()
            print(f"\033[1m--From the standard deviations of the fit--\033[0m")
            print()
            print(f"Standard deviations in {attr[0]}':")
            print(f"Vacuum window [mrad]: {window_angle_std:.15e}")
            print(f"Nozzle [mrad]: {nozzle_angle_std:.15e}")
            print(f"Verify Air [mrad/sqrt(mm)]: check on 13,3 cm of air: {check_133:.15e}, check on 16 cm of air: {check_160:.15e}, check on 29,3 cm of air: {check_293:.15e}")
            print(f"Verify Air [mrad/sqrt(mm)]: check on 60 cm of air: {check_600:.15e}, check on 76 cm of air: {check_760:.15e}, check on 89,3 cm of air: {check_893:.15e}")
            print(f"Verify Air [mrad/sqrt(mm)]: check on 100 cm of air: {check_1000:.15e}, check on 160 cm of air: {check_1600:.15e}, check on 1760 cm of air: {check_1760:.15e}")
            
            window_angle_delta = vacuum_delta[0]
            window_angle_delta_theta = vacuum_delta_theta[0]
            nozzle_angle_delta = vacuum_delta[1]
            nozzle_angle_delta_theta = vacuum_delta_theta[1]
            
            air_133_delta = np.sqrt(air_delta[0]**2 - window_angle_delta**2)
            air_160_delta = np.sqrt(air_delta[1]**2 -nozzle_angle_delta**2)
            air_293_delta = np.sqrt (air_delta[1]** 2 + air_delta[0]**2 - nozzle_angle_delta**2 - window_angle_delta**2)
            air_600_delta  = air_delta[2]
            air_760_delta = np.sqrt(air_delta[2]**2 + air_delta[1]**2-nozzle_angle_delta**2)
            air_893_delta = np.sqrt(air_delta[2]**2  + air_delta[1]** 2 + air_delta[0]**2 - nozzle_angle_delta**2 - window_angle_delta**2)
            air_1000_delta = air_delta[3]
            air_1600_delta = np.sqrt(air_delta[3]**2 + air_delta[2]**2)
            air_1760_delta= np.sqrt(air_delta[3]**2 + air_delta[2]**2  + air_delta[1]** 2 - nozzle_angle_delta**2)
            air_1893_delta = np.sqrt(air_delta[3]**2 + air_delta[2]**2  + air_delta[1]** 2 + air_delta[0]**2 - nozzle_angle_delta**2 - window_angle_delta**2)

            check_133_delta = air_133_delta /np.sqrt(133)
            check_160_delta = air_160_delta / np.sqrt(160)
            check_293_delta = air_293_delta/np.sqrt(293)
            check_600_delta  = air_600_delta  / np.sqrt(600)
            check_760_delta = air_760_delta / np.sqrt(760)
            check_893_delta = air_893_delta/np.sqrt(893)
            check_1000_delta = air_1000_delta / np.sqrt(1000)
            check_1600_delta = air_1600_delta / np.sqrt(1600)
            check_1760_delta = air_1760_delta / np.sqrt(1760)
            check_1893_delta = air_1893_delta / np.sqrt(1893)




            print()
            print(f"\033[1m--From the deltas--\033[0m")
            print()
            print(f"Standard deviations in {attr[0]}':")
            print(f"Vacuum window [mrad]: {window_angle_delta:.15e}")
            print(f"Nozzle [mrad]: {nozzle_angle_delta:.15e}")
            print(f"Verify Air [mrad/sqrt(mm)]: check on 13,3 cm of air: {check_133_delta:.15e}, check on 16 cm of air: {check_160_delta:.15e}, check on 29,3 cm of air: {check_293_delta:.15e}")
            print(f"Verify Air [mrad/sqrt(mm)]: check on 60 cm of air: {check_600_delta:.15e}, check on 76 cm of air: {check_760_delta:.15e}, check on 89,3 cm of air: {check_893_delta:.15e}")
            print(f"Verify Air [mrad/sqrt(mm)]: check on 100 cm of air: {check_1000_delta:.15e}, check on 160 cm of air: {check_1600_delta:.15e}, check on 1760 cm of air: {check_1760_delta:.15e}")
            
            stats_angle[attr] = {
                "window_angle_std": window_angle_std,
                "window_theta_std": window_theta_std,
                "window_angle_variation_std": window_angle_delta,
                "window_theta_variation_std": window_angle_delta_theta,
                "nozzle_angle_std": nozzle_angle_std,
                "nozzle_theta_std": nozzle_theta_std,
                "nozzle_angle_variation_std": nozzle_angle_delta,
                "nozzle_theta_variation_std": nozzle_angle_delta_theta,
                "air_133": air_133,
                "air_160": air_160,
                "air_293": air_293,
                "air_600": air_600,
                "air_760": air_760,
                "air_893": air_893,
                "air_1000": air_1000,
                "air_1600": air_1600,
                "air_1760": air_1760,
                "air_1893": air_1893,
                "check_133": check_133,
                "check_160": check_160,
                "check_293": check_293,
                "check_600": check_600,
                "check_760": check_760,
                "check_893": check_893,
                "check_1000": check_1000,
                "check_1600": check_1600,
                "check_1760": check_1760,
                "check_1893": check_1893,
                "air_133_delta": air_133_delta,
                "air_160_delta": air_160_delta,
                "air_293_delta": air_293_delta,
                "air_600_delta": air_600_delta,
                "air_760_delta": air_760_delta,
                "air_893_delta": air_893_delta,
                "air_1000_delta": air_1000_delta,
                "air_1600_delta": air_1600_delta,
                "air_1760_delta": air_1760_delta,
                "air_1893_delta": air_1893_delta,
                "check_133_delta": check_133_delta,
                "check_160_delta": check_160_delta,
                "check_293_delta": check_293_delta,
                "check_600_delta": check_600_delta,
                "check_760_delta": check_760_delta,
                "check_893_delta": check_893_delta,
                "check_1000_delta": check_1000_delta,
                "check_1600_delta": check_1600_delta,
                "check_1760_delta": check_1760_delta,
                "check_1893_delta": check_1893_delta,
            }

        elif ripple_filters is True:

            window_angle_std = vacuum_std[0]
            window_theta_std = vacuum_theta_std[0]
            nozzle_ripple_angle_std = np.sqrt(vacuum_std[1]**2 - vacuum_std[0]**2)
            nozzle_ripple_theta_std = np.sqrt(vacuum_theta_std[1]**2 - vacuum_theta_std[0]**2)
            

            air_133 = np.sqrt(air_std[0]**2 - window_angle_std**2)
            air_160 = np.sqrt(air_std[1]**2 - air_std[0]**2 -nozzle_ripple_angle_std**2)
            air_293 = np.sqrt (air_std[1]**2 - nozzle_ripple_angle_std**2 - window_angle_std**2)
            air_600  = np.sqrt(air_std[2]**2 - air_std[1]**2)
            air_760 = np.sqrt(air_std[2]**2-air_std[0]**2-nozzle_ripple_angle_std**2)
            air_893 = np.sqrt(air_std[2]**2 - nozzle_ripple_angle_std**2 - window_angle_std**2)
            air_1000 = np.sqrt(air_std[3]**2 - air_std[2]**2)
            air_1600 = np.sqrt(air_std[3]**2 - air_std[1]**2)
            air_1760= np.sqrt(air_std[3]**2 - air_std[0]**2 - nozzle_ripple_angle_std**2)
            air_1893 = np.sqrt(air_std[3]**2 - nozzle_ripple_angle_std**2 - window_angle_std**2)


            check_133 = air_133 /np.sqrt(133)
            check_160 = air_160 / np.sqrt(160)
            check_293 = air_293/np.sqrt(293)
            check_600  = air_600  / np.sqrt(600)
            check_760 = air_760 / np.sqrt(760)
            check_893 = air_893 /np.sqrt(893)
            check_1000 = air_1000 / np.sqrt(1000)
            check_1600 = air_1600 / np.sqrt(1600)
            check_1760 = air_1760 / np.sqrt(1760)
            check_1893 = air_1893 / np.sqrt(1893)

            print()
            print(f"\033[1m--From the standard deviations of the fit--\033[0m")
            print()
            print(f"Standard deviations in {attr[0]}':")
            print(f"Vacuum window [mrad]: {window_angle_std:.15e}")
            print(f"Nozzle and Ripple Filters [mrad]: {nozzle_ripple_angle_std:.15e}")
            print(f"Verify Air [mrad/sqrt(mm)]: check on 13,3 cm of air: {check_133:.15e}, check on 16 cm of air: {check_160:.15e}, check on 29,3 cm of air: {check_293:.15e}")
            print(f"Verify Air [mrad/sqrt(mm)]: check on 60 cm of air: {check_600:.15e}, check on 76 cm of air: {check_760:.15e}, check on 89,3 cm of air: {check_893:.15e}")
            print(f"Verify Air [mrad/sqrt(mm)]: check on 100 cm of air: {check_1000:.15e}, check on 160 cm of air: {check_1600:.15e}, check on 1760 cm of air: {check_1760:.15e}")
            
            window_angle_delta = vacuum_delta[0]
            window_angle_delta_theta = vacuum_delta_theta[0]
            nozzle_ripple_angle_delta = vacuum_delta[1]
            nozzle_ripple_angle_delta_theta = vacuum_delta_theta[1]
            
            air_133_delta = np.sqrt(air_delta[0]**2 - window_angle_delta**2)
            air_160_delta = np.sqrt(air_delta[1]**2 -nozzle_ripple_angle_delta**2)
            air_293_delta = np.sqrt (air_delta[1]** 2 + air_delta[0]**2 - nozzle_ripple_angle_delta**2 - window_angle_delta**2)
            air_600_delta  = air_delta[2]
            air_760_delta = np.sqrt(air_delta[2]**2 + air_delta[1]**2-nozzle_ripple_angle_delta**2)
            air_893_delta = np.sqrt(air_delta[2]**2  + air_delta[1]** 2 + air_delta[0]**2 - nozzle_ripple_angle_delta**2 - window_angle_delta**2)
            air_1000_delta = air_delta[3]
            air_1600_delta = np.sqrt(air_delta[3]**2 + air_delta[2]**2)
            air_1760_delta= np.sqrt(air_delta[3]**2 + air_delta[2]**2  + air_delta[1]** 2 - nozzle_ripple_angle_delta**2)
            air_1893_delta = np.sqrt(air_delta[3]**2 + air_delta[2]**2  + air_delta[1]** 2 + air_delta[0]**2 - nozzle_ripple_angle_delta**2 - window_angle_delta**2)

            check_133_delta = air_133_delta /np.sqrt(133)
            check_160_delta = air_160_delta / np.sqrt(160)
            check_293_delta = air_293_delta/np.sqrt(293)
            check_600_delta  = air_600_delta  / np.sqrt(600)
            check_760_delta = air_760_delta / np.sqrt(760)
            check_893_delta = air_893_delta/np.sqrt(893)
            check_1000_delta = air_1000_delta / np.sqrt(1000)
            check_1600_delta = air_1600_delta / np.sqrt(1600)
            check_1760_delta = air_1760_delta / np.sqrt(1760)
            check_1893_delta = air_1893_delta / np.sqrt(1893)




            print()
            print(f"\033[1m--From the deltas--\033[0m")
            print()
            print(f"Standard deviations in {attr[0]}':")
            print(f"Vacuum window [mrad]: {window_angle_delta:.15e}")
            print(f"Nozzle and Ripple filters [mrad]: {nozzle_ripple_angle_delta:.15e}")
            print(f"Verify Air [mrad/sqrt(mm)]: check on 13,3 cm of air: {check_133_delta:.15e}, check on 16 cm of air: {check_160_delta:.15e}, check on 29,3 cm of air: {check_293_delta:.15e}")
            print(f"Verify Air [mrad/sqrt(mm)]: check on 60 cm of air: {check_600_delta:.15e}, check on 76 cm of air: {check_760_delta:.15e}, check on 89,3 cm of air: {check_893_delta:.15e}")
            print(f"Verify Air [mrad/sqrt(mm)]: check on 100 cm of air: {check_1000_delta:.15e}, check on 160 cm of air: {check_1600_delta:.15e}, check on 1760 cm of air: {check_1760_delta:.15e}")
            
            stats_angle[attr] = {
                "window_angle_std": window_angle_std,
                "window_theta_std": window_theta_std,
                "window_angle_variation_std": window_angle_delta,
                "window_theta_variation_std": window_angle_delta_theta,
                "nozzle_ripple_angle_std": nozzle_ripple_angle_std,
                "nozzle_ripple_theta_std": nozzle_ripple_theta_std,
                "nozzle_ripple_angle_variation_std": nozzle_ripple_angle_delta,
                "nozzle_ripple_theta_variation_std": nozzle_ripple_angle_delta_theta,
                "air_133": air_133,
                "air_160": air_160,
                "air_293": air_293,
                "air_600": air_600,
                "air_760": air_760,
                "air_893": air_893,
                "air_1000": air_1000,
                "air_1600": air_1600,
                "air_1760": air_1760,
                "air_1893": air_1893,
                "check_133": check_133,
                "check_160": check_160,
                "check_293": check_293,
                "check_600": check_600,
                "check_760": check_760,
                "check_893": check_893,
                "check_1000": check_1000,
                "check_1600": check_1600,
                "check_1760": check_1760,
                "check_1893": check_1893,
                "air_133_delta": air_133_delta,
                "air_160_delta": air_160_delta,
                "air_293_delta": air_293_delta,
                "air_600_delta": air_600_delta,
                "air_760_delta": air_760_delta,
                "air_893_delta": air_893_delta,
                "air_1000_delta": air_1000_delta,
                "air_1600_delta": air_1600_delta,
                "air_1760_delta": air_1760_delta,
                "air_1893_delta": air_1893_delta,
                "check_133_delta": check_133_delta,
                "check_160_delta": check_160_delta,
                "check_293_delta": check_293_delta,
                "check_600_delta": check_600_delta,
                "check_760_delta": check_760_delta,
                "check_893_delta": check_893_delta,
                "check_1000_delta": check_1000_delta,
                "check_1600_delta": check_1600_delta,
                "check_1760_delta": check_1760_delta,
                "check_1893_delta": check_1893_delta,
            }


    return stats_angle

########################################
# 10. Helpers for mathematical methods
########################################

def normalize_pdf(pdf, x):
    """
    Normalize a PDF to unit area on `x`.

    Args:
        pdf: PDF sampled on the grid.
        x: 1D array of abscissa values.

    Returns:
        Normalized PDF.
    """
    pdf = np.asarray(pdf, float)
    pdf = np.where(np.isfinite(pdf), pdf, 0.0)
    area = np.trapezoid(pdf, x)
    if area <= 0 or not np.isfinite(area):
        pdf = np.zeros_like(x)
        pdf[len(pdf) // 2] = 1.0
        area = np.trapezoid(pdf, x)
    return pdf / area


def sigma_from_pdf_norm(x, pdf):
    """
    Standard deviation of a normalized PDF (second moment).

    Args:
        x: 1D array of abscissa values.
        pdf: PDF sampled on the grid.

    Returns:
        Sigma (float).
    """
    x = np.asarray(x, float)
    pdf = normalize_pdf(pdf, x)
    mu = np.trapezoid(x * pdf, x)
    var = np.trapezoid((x - mu) ** 2 * pdf, x)
    return float(np.sqrt(max(var, 0.0)))

def measure_sigma(
    x,
    pdf,
    method="fit",
    fit_window=None,
):
    """
    Measure the width of a PDF: Gaussian fit of the core (`method='fit'`) or standard deviation of the whole PDF (`method='moment'`). There is no silent fallback from fit to moment.

    Args:
        x: 1D array of abscissa values.
        pdf: PDF sampled on the grid.
        method: See the function body; the default is shown below. Default: 'fit'.
        fit_window: See the function body; the default is shown below. Default: None.

    Returns:
        Sigma (float).
    """
    x = np.asarray(x, dtype=float)
    pdf = np.asarray(pdf, dtype=float)

    if x.ndim != 1 or pdf.shape != x.shape:
        raise ValueError(
            "x e pdf devono essere array 1D della stessa lunghezza."
        )

    if (
        x.size < 3
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(pdf))
        or np.any(np.diff(x) <= 0.0)
    ):
        raise ValueError(
            "x e pdf devono essere finiti; x deve essere crescente."
        )

    if method == "moment":
        return sigma_from_pdf_norm(x, pdf)

    if method != "fit":
        raise ValueError(
            "method deve essere 'fit' oppure 'moment'."
        )

    x_fit = x
    pdf_fit = pdf

    if fit_window is not None:
        half_width = float(fit_window)

        if not np.isfinite(half_width) or half_width <= 0.0:
            raise ValueError(
                "fit_window deve essere una semilarghezza positiva."
            )

        peak_position = x[np.argmax(pdf)]
        mask = np.abs(x - peak_position) <= half_width

        if np.count_nonzero(mask) < 5:
            raise ValueError(
                "Troppi pochi punti nella finestra del fit."
            )

        x_fit = x[mask]
        pdf_fit = pdf[mask]

    sigma = float(
        fit_sigma_from_sampled_pdf(
            x_fit,
            pdf_fit,
        )
    )

    if not np.isfinite(sigma) or sigma <= 0.0:
        raise RuntimeError(
            "Il fit gaussiano della PDF non ha restituito "
            "una sigma valida. Nessun fallback al momento."
        )

    return sigma

def fit_sigma_from_sampled_pdf(x, pdf):
    """
    Estimate sigma of a sampled PDF by Gaussian fit.

    Args:
        x: 1D array of abscissa values.
        pdf: PDF sampled on the grid.

    Returns:
        Sigma (NaN if the fit fails).
    """
    x = np.asarray(x, dtype=float)
    pdf = np.asarray(pdf, dtype=float)

    if len(x) < 3 or np.all(pdf <= 0):
        return np.nan

    bin_width = float(np.mean(np.diff(x)))

    N0 = np.sum(pdf)
    mu0 = x[np.argmax(pdf)]

    if np.sum(pdf) > 0:
        sigma0 = np.sqrt(np.sum(pdf * (x - mu0)**2) / np.sum(pdf))
    else:
        sigma0 = bin_width

    baseline0 = max(np.min(pdf), 0.0)

    def model(x, N_eff, mu, sigma, baseline):
        return gaussian_model_counts(x, N_eff, mu, sigma, baseline, bin_width)

    try:
        popt, _ = curve_fit(
            model,
            x,
            pdf,
            p0=[N0, mu0, sigma0, baseline0],
            bounds=([0.0, x.min(), 1e-9, 0.0],
                    [np.inf, x.max(), np.inf, np.inf]),
            maxfev=50000
        )
        sigmafit = float(abs(popt[2]))
        return sigmafit
    except Exception:
        return np.nan
    
def build_air_segments(
    sigma_air_permm,
    positions_scoring_mm,
    z_window=-1093.0,
    z_air2_end=-925.5,
    z_air3_start=-705.5,
):

    """
    Build the distributed air segments (z_start, z_end, sigma per sqrt(mm)) from window, nozzle and scoring positions.

    Args:
        sigma_air_permm: Standard deviation (units as in the name/context).
        positions_scoring_mm: Scoring-surface positions [mm], in beam order.
        z_window: Position along the beam line. Default: -1093.0.
        z_air2_end: Position along the beam line. Default: -925.5.
        z_air3_start: Position along the beam line. Default: -705.5.

    Returns:
        List of segments.
    """
    z_scoring = np.asarray(positions_scoring_mm, dtype=float)
    if z_scoring.size != 4:
        raise ValueError("positions_scoring_mm must contain exactly four surfaces.")

    s0, s1, s2, s3 = z_scoring
    segments = [
        (z_window, s0, sigma_air_permm),
        (s0, z_air2_end, sigma_air_permm),
        (z_air3_start, s1, sigma_air_permm),
        (s1, s2, sigma_air_permm),
        (s2, s3, sigma_air_permm),
    ]

    for z_start, z_end, _ in segments:
        if z_end <= z_start:
            raise ValueError(
                f"Invalid air segment: z_end={z_end} must be greater than z_start={z_start}."
            )

    return segments

def gaussian_pdf_or_delta(xbin, sigma):
    """
    Normalized Gaussian PDF on `xbin`, or a delta-like PDF when sigma is zero.

    Args:
        xbin: Uniform spatial grid [mm] used for PDFs, convolution and deconvolution.
        sigma: Standard deviation.

    Returns:
        PDF array.
    """
    sigma = float(sigma)

    return normalize_pdf(
        gaussian_model_counts(
            xbin,
            1.0,
            0.0,
            sigma,
            0.0,
            1.0,
        ),
        xbin,
    )

def distributed_scattering_moments(
    z_current,
    distributed_segments,
):

    """
    Second moments (var x, cov x-theta, var theta) accumulated by distributed scattering up to `z_current`.

    Args:
        z_current: Position along the beam line.
        distributed_segments: See the function body; the default is shown below.

    Returns:
        (var_x, cov_x_theta, var_theta).
    """
    var_x = 0.0
    cov_x_theta = 0.0
    var_theta = 0.0

    if distributed_segments is None:
        return var_x, cov_x_theta, var_theta

    z_current = float(z_current)

    for z_start, z_end, sigma_per_sqrt_mm in distributed_segments:
        z_start = float(z_start)
        z_end = float(z_end)
        sigma_per_sqrt_mm = float(sigma_per_sqrt_mm)

        if z_end <= z_start:
            raise ValueError(
                "Each distributed segment must satisfy "
                "z_end > z_start."
            )

        z_end_eff = min(
            z_end,
            z_current,
        )

        if z_end_eff <= z_start:
            continue

        q = sigma_per_sqrt_mm ** 2

        d_start = z_current - z_start
        d_end = z_current - z_end_eff

        var_theta += q * (
            z_end_eff - z_start
        )

        cov_x_theta += (
            q
            * 1e-3
            * (d_start**2 - d_end**2)
            / 2.0
        )

        var_x += (
            q
            * 1e-6
            * (d_start**3 - d_end**3)
            / 3.0
        )

    return var_x, cov_x_theta, var_theta

def subdivide_air_segments(air_segments, dz=None):

    """
    Split air segments into sub-segments of at most `dz` for finer propagation.

    Args:
        air_segments: Distributed air segments (z_start, z_end, sigma_per_sqrt_mm); None for no distributed air.
        dz: See the function body; the default is shown below. Default: None.

    Returns:
        List of sub-segments.
    """
    if dz is None:
        return [
            (float(z_start), float(z_end), float(sigma_air_permm))
            for z_start, z_end, sigma_air_permm in air_segments
        ]

    dz = float(dz)

    if dz <= 0.0:
        raise ValueError("dz must be positive or None.")

    subsegments = []

    for z_start, z_end, sigma_air_permm in air_segments:
        z_start = float(z_start)
        z_end = float(z_end)
        sigma_air_permm = float(sigma_air_permm)

        length = z_end - z_start

        if length <= 0.0:
            raise ValueError("Each air segment must have positive length.")

        n_parts = max(1, int(np.ceil(length / dz)))
        dz_eff = length / n_parts

        edges = z_start + np.arange(n_parts + 1, dtype=float) * dz_eff

        for z_left, z_right in zip(edges[:-1], edges[1:]):
            subsegments.append((
                float(z_left),
                float(z_right),
                sigma_air_permm,
            ))

    return subsegments

def build_measured_space_pdfs(xbin, sigma_meas_space):
    """
    Normalized Gaussian PDFs from the measured sigmas; the sequence includes the source plus every scoring surface.

    Args:
        xbin: Uniform spatial grid [mm] used for PDFs, convolution and deconvolution.
        sigma_meas_space: Measured spatial sigmas [mm] (source + surfaces).

    Returns:
        List of PDFs.
    """
    xbin = np.asarray(xbin, dtype=float)
    sigmas = np.asarray(sigma_meas_space, dtype=float)

    if (
        xbin.ndim != 1
        or xbin.size < 3
        or not np.all(np.isfinite(xbin))
        or np.any(np.diff(xbin) <= 0.0)
    ):
        raise ValueError("xbin deve essere finita e crescente.")

    if (
        sigmas.ndim != 1
        or not np.all(np.isfinite(sigmas))
        or np.any(sigmas < 0.0)
    ):
        raise ValueError(
            "Le sigma devono essere finite e non negative."
        )

    pdfs = []

    for sigma in sigmas:
        if sigma == 0.0:
            pdf = np.zeros_like(xbin)
            pdf[np.argmin(np.abs(xbin))] = 1.0
        else:
            pdf = np.exp(
                -0.5 * (xbin / sigma) ** 2
            )

        pdfs.append(
            normalize_pdf(pdf, xbin)
        )

    return pdfs


def build_thin_scatterers(
    z_window,
    sigma_window,
):


    """
    Convert window parameters to thin-scatterer kicks.

    Args:
        z_window: Position along the beam line.
        sigma_window: Standard deviation (units as in the name/context).

    Returns:
        (z_kicks, sigma_kicks).
    """
    z_kicks = np.array(
        [z_window],
        dtype=float,
    )

    sigma_kicks = np.array(
        [sigma_window],
        dtype=float,
    )

    return z_kicks, sigma_kicks

def build_distributed_segment_from_total_sigma(
    z_start,
    z_end,
    sigma_total,
):
    """
    Convert a total angular sigma [mrad] over a segment into a uniformly distributed segment.

    Args:
        z_start: Position along the beam line.
        z_end: Position along the beam line.
        sigma_total: Standard deviation (units as in the name/context).

    Returns:
        (z_start, z_end, sigma_per_sqrt_mm).
    """

    z_start = float(z_start)
    z_end = float(z_end)
    sigma_total = float(sigma_total)

    length = z_end - z_start

    if length <= 0.0:
        raise ValueError(
            "z_end must be greater than z_start."
        )

    if sigma_total < 0.0:
        raise ValueError(
            "sigma_total must be non-negative."
        )

    sigma_per_sqrt_mm = sigma_total / np.sqrt(length)

    return (
        z_start,
        z_end,
        sigma_per_sqrt_mm,
    )

########################################
# 11. Helpers specific for deconvolution
########################################

def wiener_deconvolution_fixed_lambda(
    signal,
    kernel,
    xgrid,
    lambd,
    return_raw=False
):
    """
    Wiener deconvolution of `signal` by `kernel` on a centred uniform grid with fixed regularization `lambd`.

    Args:
        signal: Measured PDF to deconvolve.
        kernel: Scattering kernel PDF on the same grid.
        xgrid: Uniform, increasing grid [mm] on which the PDFs are sampled.
        lambd: Wiener regularization parameter.
        return_raw: See the function body; the default is shown below. Default: False.

    Returns:
        Deconvolved PDF (and the raw version if `return_raw`).
    """
    signal, kernel, xgrid, dx = validate_deconvolution_inputs(
        signal,
        kernel,
        xgrid,
    )

    lambd = float(lambd)

    if not np.isfinite(lambd) or lambd <= 0.0:
        raise ValueError(
            "lambd must be finite and positive."
        )

    signal = normalize_pdf(
        signal,
        xgrid,
    )

    kernel = normalize_pdf(
        kernel,
        xgrid,
    )

    # Move physical x=0 from the centre of the arrays to index zero.
    signal_zero_lag = np.fft.ifftshift(
        signal
    )

    kernel_zero_lag = np.fft.ifftshift(
        kernel
    )

    signal_fft = fft(
        signal_zero_lag,
    )

    kernel_fft = fft(
        kernel_zero_lag,
    )

    kernel_power = np.abs(
        kernel_fft
    ) ** 2

    # Discrete Wiener inverse.
    #
    # dx is NOT used here because both input PDFs are represented as
    # sampled normalized arrays and the final result is normalized again.
    #
    # The key requirement is that signal/kernel use the same n-point
    # convention and no padded/cropped array is mixed into this inverse.
    wiener_filter = np.conj(
        kernel_fft
    ) / (
        kernel_power
        + lambd
    )

    recovered_zero_lag = np.real(
        ifft(
            signal_fft * wiener_filter
        )
    )


    recovered = np.fft.fftshift(recovered_zero_lag)
    recovered = np.where(np.isfinite(recovered), recovered, 0.0)

    raw_area = np.trapezoid(recovered, xgrid)

    if not np.isfinite(raw_area) or raw_area <= 0.0:
        raise ValueError(
            "La soluzione Wiener ha area non positiva o non finita."
        )

    raw_pdf = recovered / raw_area

    negative_mass = np.trapezoid(
        np.clip(-raw_pdf, 0.0, None),
        xgrid,
    )

    physical_pdf = normalize_pdf(
        np.clip(raw_pdf, 0.0, None),
        xgrid,
    )

    if return_raw:
        return physical_pdf, {
            "raw_pdf": raw_pdf.copy(),
            "negative_mass": float(negative_mass),
        }

    return physical_pdf

def reconvolve_same_grid(pdf, kernel, xgrid):
    """
    Linear convolution of two PDFs sampled on the same uniform grid, h(x) = integral f(u) k(x-u) du, returned on the same grid.

    Args:
        pdf: PDF sampled on the grid.
        kernel: Scattering kernel PDF on the same grid.
        xgrid: Uniform, increasing grid [mm] on which the PDFs are sampled.

    Returns:
        Normalized PDF on `xgrid` (unit area).
    """
    pdf = np.asarray(pdf, dtype=float)
    kernel = np.asarray(kernel, dtype=float)
    xgrid = np.asarray(xgrid, dtype=float)

    if pdf.ndim != 1:
        raise ValueError("pdf must be one-dimensional.")

    if kernel.ndim != 1:
        raise ValueError("kernel must be one-dimensional.")

    if xgrid.ndim != 1:
        raise ValueError("xgrid must be one-dimensional.")

    if (
        pdf.size != kernel.size
        or pdf.size != xgrid.size
    ):
        raise ValueError(
            "pdf, kernel and xgrid must have the same length."
        )

    if xgrid.size < 3:
        raise ValueError(
            "xgrid must contain at least three points."
        )

    dx_values = np.diff(xgrid)

    if np.any(dx_values <= 0.0):
        raise ValueError(
            "xgrid must be strictly increasing."
        )

    dx = float(np.mean(dx_values))

    if not np.allclose(
        dx_values,
        dx,
        rtol=1.0e-8,
        atol=1.0e-12,
    ):
        raise ValueError(
            "xgrid must be uniformly spaced."
        )

    pdf = np.where(
        np.isfinite(pdf),
        pdf,
        0.0,
    )

    kernel = np.where(
        np.isfinite(kernel),
        kernel,
        0.0,
    )

    pdf = normalize_pdf(
        pdf,
        xgrid,
    )

    kernel = normalize_pdf(
        kernel,
        xgrid,
    )

    result = fftconvolve(
        pdf,
        kernel,
        mode="same",
    )

    result *= dx

    result = np.where(
        np.isfinite(result),
        result,
        0.0,
    )

    result = np.clip(
        result,
        0.0,
        None,
    )

    return normalize_pdf(
        result,
        xgrid,
    )


def run_wiener_synthetic_test(
    xgrid,
    sigma_intrinsic=6.30,
    sigma_kernel=0.63,
    lambd=1.0e-3,
):
    """
    Synthetic validation of the convolution + Wiener-deconvolution pair on the grid used by the main analysis: a Gaussian intrinsic profile is convolved with a Gaussian kernel, deconvolved and reconvolved.

    Args:
        xgrid: Uniform, increasing grid [mm] on which the PDFs are sampled.
        sigma_intrinsic: Standard deviation (units as in the name/context). Default: 6.3.
        sigma_kernel: Standard deviation (units as in the name/context). Default: 0.63.
        lambd: Wiener regularization parameter. Default: 0.001.

    Returns:
        Dict with grid size, true/measured/recovered sigmas and the forward relative error.
    """
    xgrid = np.asarray(
        xgrid,
        dtype=float,
    )

    if xgrid.ndim != 1 or xgrid.size < 3:
        raise ValueError(
            "xgrid must be a one-dimensional grid "
            "with at least three points."
        )

    dx_values = np.diff(xgrid)

    if (
        np.any(dx_values <= 0.0)
        or not np.allclose(
            dx_values,
            dx_values[0],
            rtol=1.0e-8,
            atol=1.0e-12,
        )
    ):
        raise ValueError(
            "xgrid must be uniformly spaced and increasing."
        )

    dx = float(dx_values[0])

    sigma_intrinsic = float(
        sigma_intrinsic
    )

    sigma_kernel = float(
        sigma_kernel
    )

    lambd = float(lambd)

    def gaussian_pdf(x, sigma):
        pdf = np.exp(
            -0.5 * (x / float(sigma)) ** 2
        )

        return normalize_pdf(
            pdf,
            x,
        )

    pdf_intrinsic = gaussian_pdf(
        xgrid,
        sigma_intrinsic,
    )

    pdf_kernel = gaussian_pdf(
        xgrid,
        sigma_kernel,
    )

    pdf_measured = reconvolve_same_grid(
        pdf_intrinsic,
        pdf_kernel,
        xgrid,
    )

    pdf_recovered = wiener_deconvolution_fixed_lambda(
        pdf_measured,
        pdf_kernel,
        xgrid,
        lambd,
    )

    pdf_reconvolved = reconvolve_same_grid(
        pdf_recovered,
        pdf_kernel,
        xgrid,
    )
    dx_check = float(np.mean(np.diff(xgrid)))

    intrinsic_fft = np.fft.fft(
        np.fft.ifftshift(pdf_intrinsic)
    )
    kernel_fft = np.fft.fft(
        np.fft.ifftshift(pdf_kernel)
    )

    measured_circular_raw = np.fft.fftshift(
        np.fft.ifft(
            intrinsic_fft * kernel_fft
        ).real
    ) * dx_check

    measured_circular = normalize_pdf(
        np.maximum(measured_circular_raw, 0.0),
        xgrid,
    )

    measured_linear = normalize_pdf(
        pdf_measured,
        xgrid,
    )

    linear_circular_relative_l2 = np.sqrt(
        np.trapezoid(
            (measured_linear - measured_circular) ** 2,
            xgrid,
        )
        / np.trapezoid(
            measured_linear ** 2,
            xgrid,
        )
    )

    print(
        "Relative difference L2 forward linear/circular = "
        f"{linear_circular_relative_l2:.8e}"
    )

    sigma_intrinsic_actual = measure_sigma(
        xgrid,
        pdf_intrinsic,
        method="fit",
        fit_window=None,
    )

    sigma_kernel_actual = measure_sigma(
        xgrid,
        pdf_kernel,
        method="fit",
        fit_window=None,
    )

    sigma_measured_actual = measure_sigma(
        xgrid,
        pdf_measured,
        method="fit",
        fit_window=None,
    )

    sigma_recovered_actual = measure_sigma(
        xgrid,
        pdf_recovered,
        method="fit",
        fit_window=None,
    )

    sigma_reconvolved_actual = measure_sigma(
        xgrid,
        pdf_reconvolved,
        method="fit",
        fit_window=None,
    )

    sigma_expected = np.sqrt(
        sigma_intrinsic**2
        + sigma_kernel**2
    )

    forward_error = relative_forward_error(
        measured_pdf=pdf_measured,
        reconvolved_pdf=pdf_reconvolved,
        xgrid=xgrid,
    )

    result = {
        "npoints": int(xgrid.size),
        "dx_mm": dx,
        "sigma_intrinsic_true_mm": sigma_intrinsic,
        "sigma_kernel_true_mm": sigma_kernel,
        "sigma_intrinsic_actual_mm": (
            sigma_intrinsic_actual
        ),
        "sigma_kernel_actual_mm": sigma_kernel_actual,
        "sigma_measured_expected_mm": sigma_expected,
        "sigma_measured_actual_mm": sigma_measured_actual,
        "sigma_recovered_mm": sigma_recovered_actual,
        "sigma_reconvolved_mm": sigma_reconvolved_actual,
        "forward_error": forward_error,
        "lambda": lambd,
    }

    print("\n" + "=" * 78)
    print("SYNTHETIC WIENER VALIDATION")
    print("=" * 78)

    print(f"N points                = {result['npoints']}")
    print(f"dx [mm]                 = {result['dx_mm']:.10f}")
    print(
        f"lambda                  = "
        f"{result['lambda']:.8e}"
    )

    print(
        f"Intrinsic sigma true     = "
        f"{result['sigma_intrinsic_true_mm']:.8f} mm"
    )

    print(
        f"Kernel sigma true        = "
        f"{result['sigma_kernel_true_mm']:.8f} mm"
    )

    print(
        f"Measured sigma expected  = "
        f"{result['sigma_measured_expected_mm']:.8f} mm"
    )

    print(
        f"Measured sigma actual    = "
        f"{result['sigma_measured_actual_mm']:.8f} mm"
    )

    print(
        f"Recovered sigma          = "
        f"{result['sigma_recovered_mm']:.8f} mm"
    )

    print(
        f"Reconvolved sigma        = "
        f"{result['sigma_reconvolved_mm']:.8f} mm"
    )

    print(
        f"Forward relative error   = "
        f"{result['forward_error']:.8e}"
    )


    return result

def validate_deconvolution_inputs(
    signal,
    kernel,
    xgrid,
):
    """
    Validate signal, kernel and grid for deconvolution (shapes, finiteness, uniform spacing).

    Args:
        signal: Measured PDF to deconvolve.
        kernel: Scattering kernel PDF on the same grid.
        xgrid: Uniform, increasing grid [mm] on which the PDFs are sampled.

    Returns:
        Validated arrays and grid step.
    """
    signal = np.asarray(
        signal,
        dtype=float,
    )

    kernel = np.asarray(
        kernel,
        dtype=float,
    )

    xgrid = np.asarray(
        xgrid,
        dtype=float,
    )

    if signal.ndim != 1:
        raise ValueError("signal must be one-dimensional.")

    if kernel.ndim != 1:
        raise ValueError("kernel must be one-dimensional.")

    if xgrid.ndim != 1:
        raise ValueError("xgrid must be one-dimensional.")

    if signal.size != kernel.size:
        raise ValueError(
            "signal and kernel must have the same size."
        )

    if signal.size != xgrid.size:
        raise ValueError(
            "signal and xgrid must have the same size."
        )

    if signal.size < 3:
        raise ValueError(
            "At least three grid points are required."
        )

    if not np.all(np.isfinite(signal)):
        raise ValueError(
            "signal contains non-finite values."
        )

    if not np.all(np.isfinite(kernel)):
        raise ValueError(
            "kernel contains non-finite values."
        )

    if not np.all(np.isfinite(xgrid)):
        raise ValueError(
            "xgrid contains non-finite values."
        )

    dx_values = np.diff(xgrid)

    if np.any(dx_values <= 0.0):
        raise ValueError(
            "xgrid must be strictly increasing."
        )

    dx = float(np.mean(dx_values))

    if not np.allclose(
        dx_values,
        dx,
        rtol=1.0e-8,
        atol=1.0e-12,
    ):
        raise ValueError(
            "xgrid must be uniformly spaced."
        )

    return signal, kernel, xgrid, dx


def relative_forward_error(
    measured_pdf,
    reconvolved_pdf,
    xgrid,
):
    """
    Relative L2 error between the measured PDF and the reconvolved PDF.

    Args:
        measured_pdf: See the function body; the default is shown below.
        reconvolved_pdf: See the function body; the default is shown below.
        xgrid: Uniform, increasing grid [mm] on which the PDFs are sampled.

    Returns:
        Float.
    """
    measured_pdf = normalize_pdf(
        measured_pdf,
        xgrid,
    )

    reconvolved_pdf = normalize_pdf(
        reconvolved_pdf,
        xgrid,
    )

    numerator = np.trapezoid(
        (reconvolved_pdf - measured_pdf) ** 2,
        xgrid,
    )

    denominator = np.trapezoid(
        measured_pdf ** 2,
        xgrid,
    )

    return float(
        numerator / max(denominator, 1.0e-30)
    )


def relative_curvature_penalty(
    pdf,
    xgrid,
):
    """
    Roughness penalty: normalized integral of the squared curvature of a PDF.

    Args:
        pdf: PDF sampled on the grid.
        xgrid: Uniform, increasing grid [mm] on which the PDFs are sampled.

    Returns:
        Float.
    """
    pdf = normalize_pdf(
        pdf,
        xgrid,
    )

    dx = float(xgrid[1] - xgrid[0])

    first_derivative = np.gradient(
        pdf,
        dx,
    )

    second_derivative = np.gradient(
        first_derivative,
        dx,
    )

    curvature = np.trapezoid(
        second_derivative ** 2,
        xgrid,
    )

    norm = np.trapezoid(
        pdf ** 2,
        xgrid,
    )

    return float(
        (dx ** 4) * curvature
        / max(norm, 1.0e-30)
    )


def deconvolution_forward_objective(
    lambd,
    signal,
    kernel,
    xgrid,
    roughness_weight=0.0,
    core_weight=1.0,
    cdf_weight=1.0,
    edge_weight=1.0,
    edge_fraction=0.05,
):
    """
    Objective used to choose lambda: forward residual between the measured and reconvolved PDF (legacy weight arguments are kept for compatibility but unused).

    Args:
        lambd: Wiener regularization parameter.
        signal: Measured PDF to deconvolve.
        kernel: Scattering kernel PDF on the same grid.
        xgrid: Uniform, increasing grid [mm] on which the PDFs are sampled.
        roughness_weight: See the function body; the default is shown below. Default: 0.0.
        core_weight: See the function body; the default is shown below. Default: 1.0.
        cdf_weight: See the function body; the default is shown below. Default: 1.0.
        edge_weight: See the function body; the default is shown below. Default: 1.0.
        edge_fraction: See the function body; the default is shown below. Default: 0.05.

    Returns:
        Dict with the objective and diagnostics.
    """
    del (
        roughness_weight,
        core_weight,
        cdf_weight,
        edge_weight,
        edge_fraction,
    )

    signal, kernel, xgrid, _ = validate_deconvolution_inputs(
        signal,
        kernel,
        xgrid,
    )

    lambd = float(lambd)

    if not np.isfinite(lambd) or lambd <= 0.0:
        raise ValueError("lambd deve essere finita e positiva.")

    measured_pdf = normalize_pdf(signal, xgrid)
    kernel_pdf = normalize_pdf(kernel, xgrid)

    candidate_pdf, raw_info = wiener_deconvolution_fixed_lambda(
        signal=measured_pdf,
        kernel=kernel_pdf,
        xgrid=xgrid,
        lambd=lambd,
        return_raw=True,
    )

    reconvolved_pdf = reconvolve_same_grid(
        candidate_pdf,
        kernel_pdf,
        xgrid,
    )

    forward_error = float(
        relative_forward_error(
            measured_pdf=measured_pdf,
            reconvolved_pdf=reconvolved_pdf,
            xgrid=xgrid,
        )
    )

    raw_pdf = raw_info["raw_pdf"]

    negative_area = float(
        np.trapezoid(
            np.maximum(-raw_pdf, 0.0),
            xgrid,
        )
    )

    absolute_area = float(
        np.trapezoid(np.abs(raw_pdf), xgrid)
    )

    negative_fraction = (
        negative_area / max(absolute_area, 1.0e-30)
    )

    return {
        "objective": forward_error,
        "forward_error": forward_error,
        "forward_residual": float(
            np.sqrt(max(forward_error, 0.0))
        ),
        "negative_fraction_raw": float(negative_fraction),
        "roughness": 0.0,
        "candidate": candidate_pdf,
        "reconvolved": reconvolved_pdf,
        "raw_candidate": raw_pdf,
    }


def find_optimal_lambda_forward(
    signal,
    kernel,
    xgrid,
    lambda_min=1.0e-8,
    lambda_max=1.0e8,
    n_grid=41,
    n_iter=6,
    shrink_factor=0.50,
    roughness_weight=0.0,
    verbose=False,
):
    """
    Select the Wiener lambda that minimizes only the forward residual, on a log grid refined iteratively.

    Args:
        signal: Measured PDF to deconvolve.
        kernel: Scattering kernel PDF on the same grid.
        xgrid: Uniform, increasing grid [mm] on which the PDFs are sampled.
        lambda_min: Lower bound of the lambda search. Default: 1e-08.
        lambda_max: Upper bound of the lambda search. Default: 100000000.0.
        n_grid: See the function body; the default is shown below. Default: 41.
        n_iter: See the function body; the default is shown below. Default: 6.
        shrink_factor: See the function body; the default is shown below. Default: 0.5.
        roughness_weight: See the function body; the default is shown below. Default: 0.0.
        verbose: Print diagnostics if True. Default: False.

    Returns:
        Dict with the best lambda and history.
    """
    del roughness_weight

    signal, kernel, xgrid, _ = validate_deconvolution_inputs(
        signal,
        kernel,
        xgrid,
    )

    lambda_min = float(lambda_min)
    lambda_max = float(lambda_max)

    if (
        not np.isfinite(lambda_min)
        or not np.isfinite(lambda_max)
        or not 0.0 < lambda_min < lambda_max
    ):
        raise ValueError(
            "Richiesto: 0 < lambda_min < lambda_max."
        )

    n_grid = int(n_grid)
    n_iter = int(n_iter)
    shrink_factor = float(shrink_factor)

    if n_grid < 3 or n_iter < 1:
        raise ValueError("n_grid >= 3 e n_iter >= 1.")

    if (
        not np.isfinite(shrink_factor)
        or not 0.0 < shrink_factor <= 1.0
    ):
        raise ValueError(
            "shrink_factor deve essere tra 0 e 1."
        )

    measured_pdf = normalize_pdf(signal, xgrid)
    kernel_pdf = normalize_pdf(kernel, xgrid)

    lo = lambda_min
    hi = lambda_max
    best = None
    history = []

    for iteration in range(n_iter):
        points = max(n_grid, 81) if iteration == 0 else n_grid

        lambda_grid = np.logspace(
            np.log10(lo),
            np.log10(hi),
            points,
        )

        errors = np.full(points, np.inf)

        for index, lambd in enumerate(lambda_grid):
            result = deconvolution_forward_objective(
                lambd=float(lambd),
                signal=measured_pdf,
                kernel=kernel_pdf,
                xgrid=xgrid,
            )

            error = float(result["forward_error"])

            if not np.isfinite(error):
                continue

            errors[index] = error

            if best is None or error < best["error_opt"]:
                best = {
                    "lambda_opt": float(lambd),
                    "error_opt": error,
                    "forward_error_opt": error,
                    "forward_residual_opt": float(
                        result["forward_residual"]
                    ),
                    "negative_fraction_raw_opt": float(
                        result["negative_fraction_raw"]
                    ),
                    "roughness_opt": 0.0,
                    "deconvolved_opt": (
                        result["candidate"].copy()
                    ),
                    "reconvolved_opt": (
                        result["reconvolved"].copy()
                    ),
                }

        finite_indices = np.flatnonzero(
            np.isfinite(errors)
        )

        if finite_indices.size == 0:
            if best is None:
                raise RuntimeError(
                    "Nessuna candidata ha prodotto "
                    "un residuo forward finito."
                )
            break

        best_index = int(
            finite_indices[
                np.argmin(errors[finite_indices])
            ]
        )

        history.append({
            "iteration": iteration,
            "lambda_grid": lambda_grid.copy(),
            "objective_values": errors.copy(),
            "best_lambda_iteration": float(
                lambda_grid[best_index]
            ),
            "best_objective_iteration": float(
                errors[best_index]
            ),
        })

        if verbose:
            print(
                f"[forward-only {iteration}] "
                f"lambda={lambda_grid[best_index]:.8e} | "
                f"errore quadratico={errors[best_index]:.8e} | "
                f"residuo L2="
                f"{np.sqrt(max(errors[best_index], 0.0)):.8e}"
            )

        left = max(best_index - 1, 0)
        right = min(best_index + 1, points - 1)

        log_center = np.log10(
            lambda_grid[best_index]
        )

        half_width = max(
            0.5
            * (
                np.log10(lambda_grid[right])
                - np.log10(lambda_grid[left])
            )
            * shrink_factor,
            0.05,
        )

        lo = max(
            10.0 ** (log_center - half_width),
            lambda_min,
        )

        hi = min(
            10.0 ** (log_center + half_width),
            lambda_max,
        )

        if hi <= lo * (1.0 + 1.0e-10):
            break

    best["history"] = history
    best["status"] = "forward_minimum"

    best["at_lower_bound"] = bool(
        np.isclose(
            best["lambda_opt"],
            lambda_min,
            rtol=1.0e-3,
            atol=0.0,
        )
    )

    best["at_upper_bound"] = bool(
        np.isclose(
            best["lambda_opt"],
            lambda_max,
            rtol=1.0e-3,
            atol=0.0,
        )
    )

    if verbose:
        print("\n--- LAMBDA SELEZIONATA: SOLO FORWARD ---")
        print(f"Lambda = {best['lambda_opt']:.8e}")
        print(
            f"Residuo relativo L2 = "
            f"{best['forward_residual_opt']:.8e}"
        )
        print(
            f"Negatività raw, solo diagnostica = "
            f"{best['negative_fraction_raw_opt']:.8e}"
        )

        if best["at_lower_bound"] or best["at_upper_bound"]:
            print(
                "WARNING: lambda è a un limite della ricerca; "
                "il minimo non è necessariamente interno."
            )

    return best

def clean_data(df, col):
    """
    Return the finite numeric values of a DataFrame column.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        col: See the function body; the default is shown below.

    Returns:
        1D array.
    """
    data = df[col].to_numpy()
    return data[np.isfinite(data)]

########################################
# 12. Mathematical methods
########################################

def deconvolve_wiener(
    signal,
    kernel,
    xgrid,
    lambd=None,
    auto_lambda=True,
    lambda_min=1.0e-12,
    lambda_max=1.0e8,
    roughness_weight=0.0,
    return_info=False,
    verbose=False,
):
    """
    Wiener deconvolution with lambda chosen automatically (forward-residual criterion) or fixed (`lambd=value, auto_lambda=False`).

    Args:
        signal: Measured PDF to deconvolve.
        kernel: Scattering kernel PDF on the same grid.
        xgrid: Uniform, increasing grid [mm] on which the PDFs are sampled.
        lambd: Wiener regularization parameter. Default: None.
        auto_lambda: See the function body; the default is shown below. Default: True.
        lambda_min: Lower bound of the lambda search. Default: 1e-12.
        lambda_max: Upper bound of the lambda search. Default: 100000000.0.
        roughness_weight: See the function body; the default is shown below. Default: 0.0.
        return_info: See the function body; the default is shown below. Default: False.
        verbose: Print diagnostics if True. Default: False.

    Returns:
        (output PDF, optimization info).
    """
    del roughness_weight

    if auto_lambda or lambd is None:
        optimization = find_optimal_lambda_forward(
            signal=signal,
            kernel=kernel,
            xgrid=xgrid,
            lambda_min=lambda_min,
            lambda_max=lambda_max,
            verbose=verbose,
        )

        output_pdf = optimization["deconvolved_opt"]

    else:
        result = deconvolution_forward_objective(
            lambd=float(lambd),
            signal=signal,
            kernel=kernel,
            xgrid=xgrid,
        )

        output_pdf = result["candidate"]

        optimization = {
            "lambda_opt": float(lambd),
            "error_opt": float(result["forward_error"]),
            "forward_error_opt": float(
                result["forward_error"]
            ),
            "forward_residual_opt": float(
                result["forward_residual"]
            ),
            "negative_fraction_raw_opt": float(
                result["negative_fraction_raw"]
            ),
            "roughness_opt": 0.0,
            "deconvolved_opt": output_pdf.copy(),
            "reconvolved_opt": result["reconvolved"].copy(),
            "history": [],
            "status": "fixed_lambda",
        }

        if verbose:
            print(
                f"[lambda fissata] lambda={float(lambd):.8e} | "
                f"residuo L2={result['forward_residual']:.8e}"
            )

    if return_info:
        return output_pdf, optimization

    return output_pdf


def deconvolutionFinal_with_air(
    z_scatt,
    sigma_scatt_angle,
    pdf_meas_space,
    sigma_meas_space,
    sigma_meas_angle,
    z0,
    z_scorings,
    xbin,
    air_segments=None,
    lambd=None,
    lambda_method="forward",
    target_relative_residual=1.0e-3,
    lambda_min=1.0e-12,
    lambda_max=1.0e8,
    roughness_weight=1.0e-2,
    sigma_method="fit",
    fit_window=None,
    verbose=False,
):
    """
    Deconvolve the transverse spatial PDF at every scoring plane, accounting for point-like scattering kicks and distributed air segments.

    Args:
        z_scatt: Positions [mm] of the point-like scattering kicks.
        sigma_scatt_angle: RMS angular kicks [mrad] at `z_scatt`.
        pdf_meas_space: See the function body; the default is shown below.
        sigma_meas_space: Measured spatial sigmas [mm] (source + surfaces).
        sigma_meas_angle: Measured angular sigmas [mrad] (source + surfaces).
        z0: Position [mm] of the source/reference plane.
        z_scorings: Scoring positions [mm].
        xbin: Uniform spatial grid [mm] used for PDFs, convolution and deconvolution.
        air_segments: Distributed air segments (z_start, z_end, sigma_per_sqrt_mm); None for no distributed air. Default: None.
        lambd: Wiener regularization parameter. Default: None.
        lambda_method: See the function body; the default is shown below. Default: 'forward'.
        target_relative_residual: See the function body; the default is shown below. Default: 0.001.
        lambda_min: Lower bound of the lambda search. Default: 1e-12.
        lambda_max: Upper bound of the lambda search. Default: 100000000.0.
        roughness_weight: See the function body; the default is shown below. Default: 0.01.
        sigma_method: Standard deviation (units as in the name/context). Default: 'fit'.
        fit_window: See the function body; the default is shown below. Default: None.
        verbose: Print diagnostics if True. Default: False.

    Returns:
        (Zout, sigmas_angle, pdf_space, diagnostics).
    """
    del lambda_method, target_relative_residual

    z_scatt = np.asarray(z_scatt, dtype=float)
    sigma_scatt_angle = np.asarray(
        sigma_scatt_angle,
        dtype=float,
    )
    sigma_meas_space = np.asarray(
        sigma_meas_space,
        dtype=float,
    )
    sigma_meas_angle = np.asarray(
        sigma_meas_angle,
        dtype=float,
    )
    z_scorings = np.asarray(
        z_scorings,
        dtype=float,
    )
    xbin = np.asarray(xbin, dtype=float)

    if z_scatt.ndim != 1:
        raise ValueError("z_scatt must be one-dimensional.")

    if sigma_scatt_angle.ndim != 1:
        raise ValueError(
            "sigma_scatt_angle must be one-dimensional."
        )

    if z_scatt.shape != sigma_scatt_angle.shape:
        raise ValueError(
            "z_scatt and sigma_scatt_angle "
            "must have the same shape."
        )

    if (
        xbin.ndim != 1
        or xbin.size < 3
        or not np.all(np.isfinite(xbin))
        or np.any(np.diff(xbin) <= 0.0)
    ):
        raise ValueError(
            "xbin must be a finite, strictly increasing "
            "one-dimensional grid."
        )

    dx_values = np.diff(xbin)
    dx = float(np.mean(dx_values))

    if not np.allclose(
        dx_values,
        dx,
        rtol=1.0e-8,
        atol=1.0e-12,
    ):
        raise ValueError(
            "xbin must be uniformly spaced for FFT/Wiener "
            "deconvolution."
        )

    if lambda_min <= 0.0 or lambda_max <= lambda_min:
        raise ValueError(
            "Require 0 < lambda_min < lambda_max."
        )

    if lambd is not None:
        lambd = float(lambd)

        if not np.isfinite(lambd) or lambd <= 0.0:
            raise ValueError(
                "lambd must be None or a finite positive number."
            )

    Zout = np.concatenate(
        (
            np.array([float(z0)], dtype=float),
            z_scorings,
        )
    )

    nplanes = Zout.size

    if len(pdf_meas_space) != nplanes:
        raise ValueError(
            "pdf_meas_space must contain one PDF at z0 and "
            "one PDF for each scoring plane. "
            f"Received {len(pdf_meas_space)} PDFs; "
            f"expected {nplanes}."
        )

    if sigma_meas_space.size != nplanes:
        raise ValueError(
            "sigma_meas_space must contain one value at z0 "
            "and one value for each scoring plane."
        )

    if sigma_meas_angle.size != nplanes:
        raise ValueError(
            "sigma_meas_angle must contain one value at z0 "
            "and one value for each scoring plane."
        )

    sigmas_angle = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    pdf_space = np.zeros(
        (nplanes, xbin.size),
        dtype=float,
    )

    pdf_measured_values = np.zeros(
        (nplanes, xbin.size),
        dtype=float,
    )

    pdf_kernel_values = np.zeros(
        (nplanes, xbin.size),
        dtype=float,
    )

    pdf_reconvolved_values = np.zeros(
        (nplanes, xbin.size),
        dtype=float,
    )

    lambda_values = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    objective_errors = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    forward_errors = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    roughness_values = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    sigma_measured_from_pdf = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    sigma_kernel_values = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    sigma_deconvolved = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    sigma_reconvolved = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    variance_measured = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    variance_kernel = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    variance_intrinsic_quadrature = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    var_space_point_values = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    var_space_air_values = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    var_angle_point_values = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    var_angle_air_values = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    negative_fraction_raw = np.full(
        nplanes,
        np.nan,
        dtype=float,
    )

    pdf_measured_values[0] = normalize_pdf(
        pdf_meas_space[0],
        xbin,
    )

    pdf_space[0] = pdf_measured_values[0].copy()

    # At source there is no scattering kernel to remove:
    # use a delta kernel centered at x=0.
    pdf_kernel_values[0] = gaussian_pdf_or_delta(
        xbin,
        0.0,
    )

    pdf_reconvolved_values[0] = pdf_space[0].copy()

    sigmas_angle[0] = float(sigma_meas_angle[0])

    sigma_measured_from_pdf[0] = measure_sigma(
        xbin,
        pdf_measured_values[0],
        method=sigma_method,
        fit_window=fit_window,
    )

    sigma_deconvolved[0] = measure_sigma(
        xbin,
        pdf_space[0],
        method=sigma_method,
        fit_window=fit_window,
    )

    sigma_reconvolved[0] = sigma_deconvolved[0]

    variance_measured[0] = (
        sigma_measured_from_pdf[0] ** 2
    )

    variance_kernel[0] = 0.0
    variance_intrinsic_quadrature[0] = (
        variance_measured[0]
    )

    for i in range(1, nplanes):
        z_current = float(Zout[i])

        # Scatterers located exactly on the current scoring plane do not
        # contribute to spatial broadening because distance = 0 anyway.
        # <= is clearer and physically includes their angular contribution.
        active = z_scatt <= z_current

        z_active = z_scatt[active]
        sigma_active = sigma_scatt_angle[active]

        distances_mm = z_current - z_active

        var_angle_point = float(
            np.sum(sigma_active**2)
        )

        var_space_point = float(
            np.sum(
                (
                    sigma_active
                    * 1.0e-3
                    * distances_mm
                ) ** 2
            )
        )

        (
            var_space_air,
            _cov_space_angle_air,
            var_angle_air,
        ) = distributed_scattering_moments(
            z_current,
            air_segments,
        )

        var_space_air = float(var_space_air)
        var_angle_air = float(var_angle_air)

        var_space_kernel = max(
            var_space_point + var_space_air,
            0.0,
        )
        var_space_point_values[i] = var_space_point
        var_space_air_values[i] = var_space_air
        var_angle_point_values[i] = var_angle_point
        var_angle_air_values[i] = var_angle_air

        sigma_spatial_kernel = float(
            np.sqrt(var_space_kernel)
        )

        var_angle_clean = max(
            sigma_meas_angle[i] ** 2
            - var_angle_point
            - var_angle_air,
            0.0,
        )

        sigmas_angle[i] = float(
            np.sqrt(var_angle_clean)
        )

        pdf_measured = normalize_pdf(
            pdf_meas_space[i],
            xbin,
        )

        pdf_scattering_kernel = gaussian_pdf_or_delta(
            xbin,
            sigma_spatial_kernel,
        )

        # Store every object used in the actual deconvolution.
        pdf_measured_values[i] = pdf_measured
        pdf_kernel_values[i] = pdf_scattering_kernel

        sigma_measured_pdf_i = measure_sigma(
            xbin,
            pdf_measured,
            method=sigma_method,
            fit_window=fit_window,
        )

        # Sigma del modello gaussiano usato per costruire il kernel.
        sigma_kernel_pdf_i = float(sigma_spatial_kernel)

        if (
            not np.isfinite(sigma_kernel_pdf_i)
            or sigma_kernel_pdf_i < 0.0
        ):
            raise ValueError(
                f"Kernel di scattering non valido a z={z_current}: "
                f"sigma={sigma_kernel_pdf_i}."
            )

        sigma_measured_from_pdf[i] = sigma_measured_pdf_i
        sigma_kernel_values[i] = sigma_kernel_pdf_i

        variance_measured[i] = sigma_measured_pdf_i**2
        variance_kernel[i] = sigma_kernel_pdf_i**2

        intrinsic_variance_i = max(
            variance_measured[i] - variance_kernel[i],
            0.0,
        )

        variance_intrinsic_quadrature[i] = (
            intrinsic_variance_i
        )

        # IMPORTANT:
        # If lambd is None, automatic lambda selection is enabled.
        # If lambd is supplied, exactly that lambda is used.
        #
        # Keep the keyword names aligned with YOUR deconvolve_wiener
        # implementation. The expected convention is auto_lambda,
        # lambda_min, lambda_max, roughness_weight, return_info.
        deconv_kwargs = {
            "signal": pdf_measured,
            "kernel": pdf_scattering_kernel,
            "xgrid": xbin,
            "lambd": lambd,
            "auto_lambda": lambd is None,
            "lambda_min": lambda_min,
            "lambda_max": lambda_max,
            "roughness_weight": roughness_weight,
            "return_info": True,
            "verbose": verbose,
        }

        # Only pass roughness_weight if the current implementation accepts it.
        # If your deconvolve_wiener does not expose this parameter, remove this
        # block and keep the rest of the function unchanged.
        pdf_raw, optimization = deconvolve_wiener(
            signal=pdf_measured,
            kernel=pdf_scattering_kernel,
            xgrid=xbin,
            lambd=lambd,
            auto_lambda=(lambd is None),
            lambda_min=lambda_min,
            lambda_max=lambda_max,
            roughness_weight=roughness_weight,
            return_info=True,
            verbose=verbose,
        )

        # pdf_raw restituita da deconvolve_wiener è già clippata.
        pdf_raw = np.asarray(pdf_raw, dtype=float)
        pdf_raw = np.where(np.isfinite(pdf_raw), pdf_raw, 0.0)

        # Ricalcola la soluzione con la lambda selezionata,
        # conservando anche il risultato precedente al clipping.
        selected_lambda = float(optimization["lambda_opt"])

        _, raw_info = wiener_deconvolution_fixed_lambda(
            signal=pdf_measured,
            kernel=pdf_scattering_kernel,
            xgrid=xbin,
            lambd=selected_lambda,
            return_raw=True,
        )

        signed_pdf = raw_info["raw_pdf"]

        negative_area = float(raw_info["negative_mass"])
        absolute_area = float(
            np.trapezoid(np.abs(signed_pdf), xbin)
        )

        negative_fraction_raw[i] = (
            negative_area / max(absolute_area, 1.0e-30)
        )

        if verbose:
            signed_mean = np.trapezoid(
                xbin * signed_pdf,
                xbin,
            )

            signed_second_moment = np.trapezoid(
                (xbin - signed_mean) ** 2 * signed_pdf,
                xbin,
            )

            print(
                f"Massa negativa Wiener prima del clipping = "
                f"{negative_area:.8e}"
            )
            print(
                f"Secondo momento Wiener con segno = "
                f"{signed_second_moment:.8f} mm²"
            )

        # A physical transverse PDF must be non-negative and normalized.
        pdf_physical = normalize_pdf(
            np.clip(pdf_raw, 0.0, None),
            xbin,
        )

        # This is the decisive validation:
        # recovered PDF (*) same kernel must reproduce measured PDF.
        pdf_reconvolved = reconvolve_same_grid(
            pdf_physical,
            pdf_scattering_kernel,
            xbin,
        )

        forward_error_direct = relative_forward_error(
            measured_pdf=pdf_measured,
            reconvolved_pdf=pdf_reconvolved,
            xgrid=xbin,
        )

        if roughness_weight > 0.0:
            roughness_direct = relative_curvature_penalty(
                pdf_physical,
                xbin,
            )
        else:
            roughness_direct = 0.0

        # Accept variants from old/new optimizer dictionaries, but do not rely
        # on them for the actual forward error used in diagnostics.
        if optimization is None:
            optimization = {}

        lambda_opt = float(
            optimization.get(
                "lambda_opt",
                lambd if lambd is not None else np.nan,
            )
        )

        objective_error = float(
            optimization.get(
                "error_opt",
                forward_error_direct
                + roughness_weight * roughness_direct,
            )
        )

        sigma_out = measure_sigma(
            xbin,
            pdf_physical,
            method=sigma_method,
            fit_window=fit_window,
        )

        sigma_moment_check = measure_sigma(
            xbin,
            pdf_physical,
            method="fit",
            fit_window=None,
        )

        sigma_fit_check = fit_sigma_from_sampled_pdf(
            xbin,
            pdf_physical,
        )

        if verbose:
            print("\n--- SIGMA DELLA STESSA PDF DECONVOLUTA ---")
            print(f"z = {z_current:.1f} mm")
            print(
                f"Sigma da momento = "
                f"{sigma_moment_check:.8f} mm"
            )
            print(
                f"Sigma da fit gaussiano = "
                f"{sigma_fit_check:.8f} mm"
            )

        sigma_reconv_out = measure_sigma(
            xbin,
            pdf_reconvolved,
            method=sigma_method,
            fit_window=fit_window,
        )

        pdf_space[i] = pdf_physical
        pdf_reconvolved_values[i] = pdf_reconvolved

        lambda_values[i] = lambda_opt
        objective_errors[i] = objective_error
        forward_errors[i] = forward_error_direct
        roughness_values[i] = roughness_direct
        sigma_deconvolved[i] = sigma_out
        sigma_reconvolved[i] = sigma_reconv_out

        at_lower_bound = (
            np.isfinite(lambda_opt)
            and np.isclose(
                lambda_opt,
                lambda_min,
                rtol=1.0e-3,
                atol=0.0,
            )
        )

        at_upper_bound = (
            np.isfinite(lambda_opt)
            and np.isclose(
                lambda_opt,
                lambda_max,
                rtol=1.0e-3,
                atol=0.0,
            )
        )

        if verbose:
            sigma_quadrature = float(
                np.sqrt(
                    variance_intrinsic_quadrature[i]
                )
            )

            print(
                "\n"
                + "=" * 72
            )

            print(
                f"DECONVOLUTION DIAGNOSTIC: "
                f"z = {z_current:.1f} mm"
            )

            print(
                "=" * 72
            )

            print(
                f"Grid dx = {dx:.8f} mm"
            )

            print(
                f"Active point scatterers = "
                f"{z_active.size}"
            )

            print(
                f"lambda = {lambda_opt:.8e}"
            )

            print(
                f"objective error = "
                f"{objective_error:.8e}"
            )

            print(
                f"forward reconvolution error = "
                f"{forward_error_direct:.8e}"
            )

            print(
                f"roughness penalty = "
                f"{roughness_direct:.8e}"
            )

            print(
                f"negative raw-PDF fraction = "
                f"{negative_fraction_raw[i]:.8e}"
            )

            print(
                f"sigma measured array = "
                f"{sigma_meas_space[i]:.6f} mm"
            )

            print(
                f"sigma measured PDF = "
                f"{sigma_measured_pdf_i:.6f} mm"
            )

            print(
                f"sigma scattering kernel = "
                f"{sigma_kernel_pdf_i:.6f} mm"
            )

            print(
                f"sigma intrinsic "
                f"quadrature expectation = "
                f"{sigma_quadrature:.6f} mm"
            )

            print(
                f"sigma deconvolved = "
                f"{sigma_out:.6f} mm"
            )

            print(
                f"sigma reconvolved = "
                f"{sigma_reconv_out:.6f} mm"
            )

            print(
                f"lambda at lower bound = "
                f"{at_lower_bound}"
            )

            print(
                f"lambda at upper bound = "
                f"{at_upper_bound}"
            )

        if (
            np.isfinite(sigma_out)
            and sigma_out > 1.01 * sigma_measured_pdf_i
        ):
            print(
                "WARNING: deconvolved sigma is larger "
                "than the measured-PDF sigma. Check kernel, "
                "grid, shifts, or regularization."
            )

        if negative_fraction_raw[i] > 1.0e-3:
            print(
                "WARNING: the raw Wiener result contains a "
                "non-negligible negative component before clipping. "
                "The recovered PDF may be unstable."
            )

        if forward_error_direct > 5.0e-2:
            print(
                "WARNING: reconvolved recovered PDF does not "
                "reproduce the measured PDF closely. Inspect "
                "measured/kernel/deconvolved/reconvolved PDFs."
            )

        if at_lower_bound or at_upper_bound:
            print(
                "WARNING: lambda reached a search boundary. "
                "The automatic optimum may not be reliable."
            )

    diagnostics = {
        "zout_mm": Zout.copy(),
        "dx_mm": dx,
        "lambda_values": lambda_values.copy(),
        "objective_errors": objective_errors.copy(),
        "forward_errors": forward_errors.copy(),
        "roughness_values": roughness_values.copy(),
        "sigma_measured_array_mm": sigma_meas_space.copy(),
        "sigma_measured_from_pdf_mm": (
            sigma_measured_from_pdf.copy()
        ),
        "sigma_kernel_mm": sigma_kernel_values.copy(),
        "sigma_intrinsic_quadrature_mm": np.sqrt(
            np.maximum(
                variance_intrinsic_quadrature,
                0.0,
            )
        ),
        "sigma_deconvolved_mm": sigma_deconvolved.copy(),
        "sigma_reconvolved_mm": sigma_reconvolved.copy(),
        "sigmas_angle_clean_mrad": sigmas_angle.copy(),
        "var_space_point_mm2": var_space_point_values.copy(),
        "var_space_air_mm2": var_space_air_values.copy(),
        "var_angle_point_mrad2": var_angle_point_values.copy(),
        "var_angle_air_mrad2": var_angle_air_values.copy(),
        "negative_fraction_raw": negative_fraction_raw.copy(),
        "pdf_measured": pdf_measured_values.copy(),
        "pdf_kernels": pdf_kernel_values.copy(),
        "pdf_deconvolved": pdf_space.copy(),
        "pdf_reconvolved": pdf_reconvolved_values.copy(),
    }

    if verbose:
        print(
            "\nSelected lambdas "
            "(source then scoring surfaces):"
        )
        print(lambda_values)

        print(
            "\nForward reconvolution errors "
            "(source then scoring surfaces):"
        )
        print(forward_errors)

        print(
            "\nKernel sigmas [mm] "
            "(source then scoring surfaces):"
        )
        print(sigma_kernel_values)

        print(
            "\nQuadrature expectations [mm] "
            "(source then scoring surfaces):"
        )
        print(
            diagnostics[
                "sigma_intrinsic_quadrature_mm"
            ]
        )

        print(
            "\nDeconvolved sigmas [mm] "
            "(source then scoring surfaces):"
        )
        print(sigma_deconvolved)

    return (
        Zout,
        sigmas_angle,
        pdf_space,
        diagnostics,
    )

def sumQuadProp_with_air(
    z_scatt,
    sigma_scatt_angle,
    sigma0_space,
    sigma0_angle,
    z0,
    z_scorings,
    air_segments=None,
    covariance0 = 0.0,
):

    """
    Forward propagation of the spatial sigma by sum in quadrature, including distributed air.

    Args:
        z_scatt: Positions [mm] of the point-like scattering kicks.
        sigma_scatt_angle: RMS angular kicks [mrad] at `z_scatt`.
        sigma0_space: Initial spatial sigma [mm].
        sigma0_angle: Initial angular sigma [mrad].
        z0: Position [mm] of the source/reference plane.
        z_scorings: Scoring positions [mm].
        air_segments: Distributed air segments (z_start, z_end, sigma_per_sqrt_mm); None for no distributed air. Default: None.
        covariance0: Initial position-angle covariance [mm*mrad]. Default: 0.0.

    Returns:
        (Zout, sigmas_space, sigmas_angle).
    """
    z_scatt = np.asarray(z_scatt, dtype=float)
    sigma_scatt_angle = np.asarray(
        sigma_scatt_angle,
        dtype=float,
    )

    if z_scatt.shape != sigma_scatt_angle.shape:
        raise ValueError(
            "z_scatt and sigma_scatt_angle must have the same shape."
        )

    Zout = np.concatenate((
        [float(z0)],
        np.asarray(z_scorings, dtype=float),
    ))

    sigmas_space = np.zeros(len(Zout), dtype=float)
    sigmas_angle = np.zeros(len(Zout), dtype=float)

    sigmas_space[0] = float(sigma0_space)
    sigmas_angle[0] = float(sigma0_angle)

    for i in range(1, len(Zout)):
        z_current = Zout[i]

        L = (z_current - z0) * 1e-3

        # Source divergence propagated from z0 to z_current.
        var_space = sigma0_space**2 + L**2*sigma0_angle**2 + 2.0 * L * covariance0

        var_angle = sigma0_angle**2

        # Window and nozzle: point-like scattering contributions.
        for z_kick, sigma_kick in zip(
            z_scatt,
            sigma_scatt_angle,
        ):
            distance = z_current - z_kick

            if distance <= 0.0:
                continue

            var_angle += sigma_kick**2
            var_space += (
                sigma_kick * 1e-3 * distance
            )**2

        # Air: exact distributed-medium integrals.
        var_x_air, _, var_theta_air = distributed_scattering_moments(
            z_current,
            air_segments,
        )

        var_space += var_x_air
        var_angle += var_theta_air

        sigmas_space[i] = np.sqrt(max(var_space, 0.0))
        sigmas_angle[i] = np.sqrt(max(var_angle, 0.0))

    return Zout, sigmas_space, sigmas_angle


def ConvFinal_with_air(
    z_scatt,
    sigma_scatt_angle,
    sigma0_space,
    sigma0_angle,
    z0,
    z_scorings,
    xbin,
    air_segments=None,
    *,
    covariance0,
):
    """
    Forward propagation of the spatial PDF by convolution, with initial position-angle covariance and distributed air.

    Args:
        z_scatt: Positions [mm] of the point-like scattering kicks.
        sigma_scatt_angle: RMS angular kicks [mrad] at `z_scatt`.
        sigma0_space: Initial spatial sigma [mm].
        sigma0_angle: Initial angular sigma [mrad].
        z0: Position [mm] of the source/reference plane.
        z_scorings: Scoring positions [mm].
        xbin: Uniform spatial grid [mm] used for PDFs, convolution and deconvolution.
        air_segments: Distributed air segments (z_start, z_end, sigma_per_sqrt_mm); None for no distributed air. Default: None.
        covariance0: Initial position-angle covariance [mm*mrad].

    Returns:
        (Zout, sigmas_angle, pdf_space).
    """
    z_scatt = np.asarray(z_scatt, dtype=float)
    sigma_scatt_angle = np.asarray(
        sigma_scatt_angle,
        dtype=float,
    )
    z_scorings = np.asarray(z_scorings, dtype=float)
    xbin = np.asarray(xbin, dtype=float)

    sigma0_space = float(sigma0_space)
    sigma0_angle = float(sigma0_angle)
    covariance0 = float(covariance0)
    z0 = float(z0)

    # Controllo degli array degli scatterer.
    if (
        z_scatt.ndim != 1
        or sigma_scatt_angle.ndim != 1
        or z_scatt.shape != sigma_scatt_angle.shape
    ):
        raise ValueError(
            "z_scatt e sigma_scatt_angle devono essere "
            "array monodimensionali della stessa forma."
        )

    if (
        not np.all(np.isfinite(z_scatt))
        or not np.all(np.isfinite(sigma_scatt_angle))
        or np.any(sigma_scatt_angle < 0.0)
    ):
        raise ValueError(
            "Posizioni degli scatterer finite e sigma "
            "angolari finite e non negative richieste."
        )

    # Controllo delle condizioni iniziali.
    if not np.all(np.isfinite([
        sigma0_space,
        sigma0_angle,
        covariance0,
        z0,
    ])):
        raise ValueError(
            "Le condizioni iniziali devono essere finite."
        )

    if sigma0_space < 0.0 or sigma0_angle < 0.0:
        raise ValueError(
            "Le sigma iniziali devono essere non negative."
        )

    # Una matrice di covarianza fisica deve soddisfare:
    # |Cov(x, x')| <= sigma_x * sigma_x'.
    covariance_limit = sigma0_space * sigma0_angle

    if abs(covariance0) > covariance_limit:
        raise ValueError(
            "Covarianza iniziale non fisica: "
            "|covariance0| deve essere <= "
            "sigma0_space * sigma0_angle."
        )

    # Controllo delle superfici di scoring.
    if (
        z_scorings.ndim != 1
        or not np.all(np.isfinite(z_scorings))
        or np.any(z_scorings <= z0)
        or np.any(np.diff(z_scorings) <= 0.0)
    ):
        raise ValueError(
            "z_scorings deve essere un array finito, "
            "strettamente crescente e a valle di z0."
        )

    # Controllo della griglia spaziale.
    if (
        xbin.ndim != 1
        or xbin.size < 3
        or not np.all(np.isfinite(xbin))
        or np.any(np.diff(xbin) <= 0.0)
    ):
        raise ValueError(
            "xbin deve essere una griglia finita "
            "e strettamente crescente."
        )

    if not np.allclose(
        np.diff(xbin),
        xbin[1] - xbin[0],
        rtol=1.0e-8,
        atol=1.0e-12,
    ):
        raise ValueError(
            "xbin deve essere uniformemente spaziata."
        )

    if not (xbin[0] <= 0.0 <= xbin[-1]):
        raise ValueError(
            "xbin deve comprendere lo zero."
        )

    if np.any(z_scatt < z0):
        raise ValueError(
            "Sono presenti scatterer a monte di z0. "
            "I loro effetti devono essere già inclusi "
            "nella matrice iniziale."
        )

    # Materializza e controlla gli eventuali segmenti distribuiti.
    if air_segments is not None:
        air_segments = [
            tuple(float(value) for value in segment)
            for segment in air_segments
        ]

        for z_start, z_end, sigma_per_sqrt_mm in air_segments:
            if (
                not np.all(np.isfinite([
                    z_start,
                    z_end,
                    sigma_per_sqrt_mm,
                ]))
                or z_end <= z_start
                or sigma_per_sqrt_mm < 0.0
            ):
                raise ValueError(
                    "Segmento distribuito non valido."
                )

            if z_start < z0:
                raise ValueError(
                    "Un segmento distribuito inizia a monte "
                    "di z0. Includere soltanto il tratto "
                    "a partire da z0."
                )

    Zout = np.concatenate((
        [z0],
        z_scorings,
    ))

    sigmas_angle = np.zeros(len(Zout), dtype=float)
    sigmas_angle[0] = sigma0_angle

    pdf_space = np.zeros(
        (len(Zout), len(xbin)),
        dtype=float,
    )

    pdf_space[0] = gaussian_pdf_or_delta(
        xbin,
        sigma0_space,
    )

    for i in range(1, len(Zout)):
        z_current = Zout[i]

        # Drift della sorgente, inclusa la covarianza iniziale.
        L = (z_current - z0) * 1.0e-3

        var_space_drift = (
            sigma0_space**2
            + 2.0 * L * covariance0
            + L**2 * sigma0_angle**2
        )

        # Tolleranza soltanto per cancellazioni numeriche.
        variance_scale = max(
            sigma0_space**2,
            abs(2.0 * L * covariance0),
            L**2 * sigma0_angle**2,
            np.finfo(float).tiny,
        )

        if var_space_drift < -1.0e-12 * variance_scale:
            raise ValueError(
                "Varianza spaziale di drift negativa "
                f"a z={z_current}: {var_space_drift}."
            )

        var_space_drift = max(var_space_drift, 0.0)

        pdf_space_drift = gaussian_pdf_or_delta(
            xbin,
            np.sqrt(var_space_drift),
        )

        # Il kernel contiene soltanto lo scattering.
        var_space_scatt = 0.0
        var_angle = sigma0_angle**2

        # Scatterer puntiformi.
        for z_kick, sigma_kick in zip(
            z_scatt,
            sigma_scatt_angle,
        ):
            distance = z_current - z_kick

            if distance < 0.0:
                continue

            # Convenzione: scoring immediatamente dopo
            # un eventuale kick posto esattamente sul piano.
            var_angle += sigma_kick**2

            var_space_scatt += (
                sigma_kick
                * 1.0e-3
                * distance
            )**2

        # Contributi distribuiti: aria ed eventuali altri segmenti.
        var_x_air, _, var_theta_air = (
            distributed_scattering_moments(
                z_current,
                air_segments,
            )
        )

        if (
            not np.all(np.isfinite([
                var_x_air,
                var_theta_air,
            ]))
            or var_x_air < 0.0
            or var_theta_air < 0.0
        ):
            raise ValueError(
                "Momenti dello scattering distribuito "
                f"non validi a z={z_current}."
            )

        var_space_scatt += var_x_air
        var_angle += var_theta_air

        sigmas_angle[i] = np.sqrt(var_angle)

        if var_space_scatt == 0.0:
            # Nessun allargamento spaziale da convolvere.
            pdf_space[i] = pdf_space_drift
        else:
            pdf_scatt_kernel = gaussian_pdf_or_delta(
                xbin,
                np.sqrt(var_space_scatt),
            )

            pdf_space[i] = normalize_pdf(
                reconvolve_same_grid(
                    pdf_space_drift,
                    pdf_scatt_kernel,
                    xbin,
                ),
                xbin,
            )

    return Zout, sigmas_angle, pdf_space


def state_space_propagation_with_air(
    z_scatt,
    sigma_scatt_angle,
    sigma0_space,
    sigma0_angle,
    z0,
    z_scorings,
    air_segments=None,
    covariance0=None,
):
    """
    Forward propagation in state space (position/angle covariance matrix) with point-like kicks and distributed air.

    Args:
        z_scatt: Positions [mm] of the point-like scattering kicks.
        sigma_scatt_angle: RMS angular kicks [mrad] at `z_scatt`.
        sigma0_space: Initial spatial sigma [mm].
        sigma0_angle: Initial angular sigma [mrad].
        z0: Position [mm] of the source/reference plane.
        z_scorings: Scoring positions [mm].
        air_segments: Distributed air segments (z_start, z_end, sigma_per_sqrt_mm); None for no distributed air. Default: None.
        covariance0: Initial position-angle covariance [mm*mrad]. Default: None.

    Returns:
        (Zout, sigmas_space, sigmas_angle, covariance).
    """
    if covariance0 is None:
        raise ValueError(
            "Manca la covarianza iniziale a z0."
        )

    covariance0 = float(covariance0)

    if not np.isfinite(covariance0):
        raise ValueError(
            "La covarianza iniziale deve essere finita."
        )

    z_scatt = np.asarray(z_scatt, dtype=float)
    sigma_scatt_angle = np.asarray(
        sigma_scatt_angle,
        dtype=float,
    )

    if z_scatt.shape != sigma_scatt_angle.shape:
        raise ValueError(
            "z_scatt and sigma_scatt_angle "
            "must have the same shape."
        )

    Zout = np.concatenate((
        [float(z0)],
        np.asarray(z_scorings, dtype=float),
    ))
    nZ = len(Zout)

    sigmas_space = np.zeros(nZ, dtype=float)
    sigmas_angle = np.zeros(nZ, dtype=float)
    covariance = np.zeros(nZ, dtype=float)

    P0 = np.array([
        [sigma0_space**2, covariance0],
        [covariance0, sigma0_angle**2],
    ], dtype=float)

    sigmas_space[0] = float(sigma0_space)
    sigmas_angle[0] = float(sigma0_angle)
    covariance[0] = covariance0


    for i in range(1, nZ):
        z_current = Zout[i]
        dz0 = z_current - z0

        # Propagation from the source to z_current.
        A0 = np.array([
            [1.0, dz0 * 1e-3],
            [0.0, 1.0],
        ], dtype=float)

        P = A0 @ P0 @ A0.T

        # Window/nozzle point-like scatterers.
        for z_kick, sigma_kick in zip(
            z_scatt,
            sigma_scatt_angle,
        ):
            if z_kick >= z_current:
                continue

            distance = z_current - z_kick

            Q_kick = np.array([
                [0.0, 0.0],
                [0.0, sigma_kick**2],
            ], dtype=float)

            A_kick = np.array([
                [1.0, distance * 1e-3],
                [0.0, 1.0],
            ], dtype=float)

            P += A_kick @ Q_kick @ A_kick.T

        # Air: exact distributed covariance contribution.
        var_x_air, cov_air, var_theta_air = (
            distributed_scattering_moments(
                z_current,
                air_segments,
            )
        )

        P_air = np.array([
            [var_x_air, cov_air],
            [cov_air, var_theta_air],
        ], dtype=float)

        P += P_air

        sigmas_space[i] = np.sqrt(max(P[0, 0], 0.0))
        sigmas_angle[i] = np.sqrt(max(P[1, 1], 0.0))
        covariance[i] = P[0, 1]

    return Zout, sigmas_space, sigmas_angle, covariance


def diffQuad_prop_with_air(
    z_scatt,
    sigma_scatt_angle,
    z0,
    z_scorings,
    sigmas_angle_measured,
    sigmas_space_measured,
    air_segments=None,
):

    """
    Inverse reconstruction by difference of squares, with distributed air.

    Args:
        z_scatt: Positions [mm] of the point-like scattering kicks.
        sigma_scatt_angle: RMS angular kicks [mrad] at `z_scatt`.
        z0: Position [mm] of the source/reference plane.
        z_scorings: Scoring positions [mm].
        sigmas_angle_measured: Standard deviation (units as in the name/context).
        sigmas_space_measured: Standard deviation (units as in the name/context).
        air_segments: Distributed air segments (z_start, z_end, sigma_per_sqrt_mm); None for no distributed air. Default: None.

    Returns:
        (Zout, sigmas_space, sigmas_angle).
    """
    z_scatt = np.asarray(z_scatt, dtype=float)
    sigma_scatt_angle = np.asarray(
        sigma_scatt_angle,
        dtype=float,
    )
    sigmas_angle_measured = np.asarray(
        sigmas_angle_measured,
        dtype=float,
    )
    sigmas_space_measured = np.asarray(
        sigmas_space_measured,
        dtype=float,
    )

    if z_scatt.shape != sigma_scatt_angle.shape:
        raise ValueError(
            "z_scatt and sigma_scatt_angle must have the same shape."
        )

    Zout = np.concatenate((
        [float(z0)],
        np.asarray(z_scorings, dtype=float),
    ))

    if (
        sigmas_angle_measured.size != len(Zout)
        or sigmas_space_measured.size != len(Zout)
    ):
        raise ValueError(
            "Measured sigma arrays must contain z0 and every "
            "scoring surface."
        )

    sigmas_space = np.zeros(len(Zout), dtype=float)
    sigmas_angle = np.zeros(len(Zout), dtype=float)

    sigmas_space[0] = sigmas_space_measured[0]
    sigmas_angle[0] = sigmas_angle_measured[0]

    for i in range(1, len(Zout)):
        z_current = Zout[i]

        var_angle_scatt = 0.0
        var_space_scatt = 0.0

        # Window/nozzle point-like contributions to remove.
        for z_kick, sigma_kick in zip(
            z_scatt,
            sigma_scatt_angle,
        ):
            distance = z_current - z_kick

            if distance <= 0.0:
                continue

            var_angle_scatt += sigma_kick**2
            var_space_scatt += (
                sigma_kick * 1e-3 * distance
            )**2

        # Air contributions to remove.
        var_x_air, _, var_theta_air = distributed_scattering_moments(
            z_current,
            air_segments,
        )

        var_angle_scatt += var_theta_air
        var_space_scatt += var_x_air

        var_angle_clean = (
            sigmas_angle_measured[i]**2
            - var_angle_scatt
        )

        var_space_clean = (
            sigmas_space_measured[i]**2
            - var_space_scatt
        )

        sigmas_angle[i] = np.sqrt(
            max(abs(var_angle_clean), 0.0)
        )

        sigmas_space[i] = np.sqrt(
            max(var_space_clean, 0.0)
        )

    return Zout, sigmas_space, sigmas_angle


def state_space_diffquad_prop_with_air(
    z_scatt,
    sigma_scatt_angle,
    z0,
    z_scorings,
    sigmas_angle_measured,
    sigmas_space_measured,
    covariance_measured=None,
    air_segments=None,
):

    """
    Inverse state-space reconstruction from measured sigmas/covariances, with distributed air.

    Args:
        z_scatt: Positions [mm] of the point-like scattering kicks.
        sigma_scatt_angle: RMS angular kicks [mrad] at `z_scatt`.
        z0: Position [mm] of the source/reference plane.
        z_scorings: Scoring positions [mm].
        sigmas_angle_measured: Standard deviation (units as in the name/context).
        sigmas_space_measured: Standard deviation (units as in the name/context).
        covariance_measured: See the function body; the default is shown below. Default: None.
        air_segments: Distributed air segments (z_start, z_end, sigma_per_sqrt_mm); None for no distributed air. Default: None.

    Returns:
        (Zout, sigmas_space, sigmas_angle, covariance).
    """
    z_scatt = np.asarray(z_scatt, dtype=float)
    sigma_scatt_angle = np.asarray(
        sigma_scatt_angle,
        dtype=float,
    )
    sigmas_angle_measured = np.asarray(
        sigmas_angle_measured,
        dtype=float,
    )
    sigmas_space_measured = np.asarray(
        sigmas_space_measured,
        dtype=float,
    )

    if z_scatt.shape != sigma_scatt_angle.shape:
        raise ValueError(
            "z_scatt and sigma_scatt_angle must have the same shape."
        )

    Zout = np.concatenate((
        [float(z0)],
        np.asarray(z_scorings, dtype=float),
    ))
    nZ = len(Zout)

    if (
        sigmas_angle_measured.size != nZ
        or sigmas_space_measured.size != nZ
    ):
        raise ValueError(
            "Measured sigma arrays must contain z0 and every "
            "scoring surface."
        )

    if covariance_measured is None:
        covariance_measured = np.zeros(nZ, dtype=float)
    else:
        covariance_measured = np.asarray(
            covariance_measured,
            dtype=float,
        )

        if covariance_measured.size != nZ:
            raise ValueError(
                "covariance_measured must contain z0 and every "
                "scoring surface."
            )

    sigmas_space = np.zeros(nZ, dtype=float)
    sigmas_angle = np.zeros(nZ, dtype=float)
    covariance = np.zeros(nZ, dtype=float)

    sigmas_space[0] = sigmas_space_measured[0]
    sigmas_angle[0] = sigmas_angle_measured[0]
    covariance[0] = covariance_measured[0]

    for i in range(1, nZ):
        z_current = Zout[i]
        dz_source = z_current - z0

        # Measured covariance matrix at the scoring surface.
        P_meas = np.array([
            [
                sigmas_space_measured[i]**2,
                covariance_measured[i],
            ],
            [
                covariance_measured[i],
                sigmas_angle_measured[i]**2,
            ],
        ], dtype=float)

        # Point-like window/nozzle contribution.
        P_scatt = np.zeros((2, 2), dtype=float)

        for z_kick, sigma_kick in zip(
            z_scatt,
            sigma_scatt_angle,
        ):
            if z_kick >= z_current:
                continue

            distance = z_current - z_kick

            Q_kick = np.array([
                [0.0, 0.0],
                [0.0, sigma_kick**2],
            ], dtype=float)

            A_kick = np.array([
                [1.0, distance * 1e-3],
                [0.0, 1.0],
            ], dtype=float)

            P_scatt += A_kick @ Q_kick @ A_kick.T

        # Exact covariance matrix of distributed air.
        var_x_air, cov_air, var_theta_air = (
            distributed_scattering_moments(
                z_current,
                air_segments,
            )
        )

        P_air = np.array([
            [var_x_air, cov_air],
            [cov_air, var_theta_air],
        ], dtype=float)

        # Remove materials and air from the measured covariance.
        P_clean = P_meas - P_scatt - P_air

        # Numerical protection: keep diagonal variances non-negative.
        P_clean[0, 0] = max(P_clean[0, 0], 0.0)
        P_clean[1, 1] = max(P_clean[1, 1], 0.0)

        # Enforce positive semidefinite 2x2 covariance matrix.
        max_covariance = np.sqrt(
            max(P_clean[0, 0] * P_clean[1, 1], 0.0)
        )

        P_clean[0, 1] = np.clip(
            P_clean[0, 1],
            -max_covariance,
            max_covariance,
        )
        P_clean[1, 0] = P_clean[0, 1]

        # This is retained for diagnostics and consistency with your
        # original inverse-state-space method.
        A0_inv = np.array([
            [1.0, -dz_source * 1e-3],
            [0.0, 1.0],
        ], dtype=float)

        P0_est = A0_inv @ P_clean @ A0_inv.T

        # Avoid an unused-variable warning and preserve diagnostic
        # information if you inspect this function interactively.
        _ = P0_est

        sigmas_space[i] = np.sqrt(
            max(P_clean[0, 0], 0.0)
        )
        sigmas_angle[i] = np.sqrt(
            max(P_clean[1, 1], 0.0)
        )
        covariance[i] = P_clean[0, 1]

    return Zout, sigmas_space, sigmas_angle, covariance

########################################
# 13. Functions for WET analysis
########################################

def mean_energy_loss(df, column):
    """
    Arithmetic mean of the finite values of a column (equal weight per row).

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.

    Returns:
        Float (NaN if there are no finite values).
    """
    if column not in df.columns:
        raise KeyError(
            f"Column {column!r} is missing."
        )

    values = pd.to_numeric(
        df[column],
        errors="coerce",
    ).to_numpy(dtype=float)

    finite_mask = np.isfinite(values)

    if not np.any(finite_mask):
        return float("nan")

    return float(
        np.mean(
            values,
            where=finite_mask,
            dtype=np.float64,
        )
    )


def mean_energy_loss_at_surface(
    df_variations,
    z_position,
    column="delta_energy",
):
    """
    Mean differential energy loss (default column `delta_energy`) at one scoring surface; raises if the surface or finite values are missing.

    Args:
        df_variations: See the function body; the default is shown below.
        z_position: Scoring-surface position (same units as `scoring_surface`).
        column: Name of the DataFrame column to use. Default: 'delta_energy'.

    Returns:
        Mean value (float), same units as the column.
    """
    required_columns = ("scoring_surface", column)

    missing_columns = [
        name
        for name in required_columns
        if name not in df_variations.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Missing columns: {missing_columns}."
        )

    scoring_values = pd.to_numeric(
        df_variations["scoring_surface"],
        errors="coerce",
    ).to_numpy(dtype=float)

    surface_mask = np.isclose(
        scoring_values,
        float(z_position),
        rtol=0.0,
        atol=1.0e-9,
    )

    if not np.any(surface_mask):
        raise ValueError(
            "No differential energy-loss data found at "
            f"scoring_surface={z_position}."
        )

    # Select only the column needed, not the entire dataframe.
    mean_loss = mean_energy_loss(
        df_variations.loc[surface_mask, [column]],
        column,
    )

    if not np.isfinite(mean_loss):
        raise ValueError(
            "No finite differential energy-loss values at "
            f"scoring_surface={z_position}."
        )

    return mean_loss


def calc_equivalent_x(
    angle_xp_mrad,
    angle_yp_mrad,
    angle_theta_mrad,
    pc,
    beta,
    z,
    X0,
    delta_energy,
    K,
    Z_A_water,
    rest_energy_electron,
    I,
    j,
    gamma,
    n_iter=8,
    return_history=False,
    landau_output_unit="mm",
    *,
    mean_delta_energy,
    rho_water=1.0,
    density_effect_delta=0.0,
):
    """
    Equivalent water thickness from (1) multiple Coulomb scattering in x', y' and theta, (2) Landau most-probable energy loss and (3) Bethe-Bloch mean energy loss at fixed energy.

    Args:
        angle_xp_mrad: See the function body; the default is shown below.
        angle_yp_mrad: See the function body; the default is shown below.
        angle_theta_mrad: See the function body; the default is shown below.
        pc: See the function body; the default is shown below.
        beta: Twiss beta (mm/mrad).
        z: See the function body; the default is shown below.
        X0: See the function body; the default is shown below.
        delta_energy: See the function body; the default is shown below.
        K: See the function body; the default is shown below.
        Z_A_water: See the function body; the default is shown below.
        rest_energy_electron: See the function body; the default is shown below.
        I: See the function body; the default is shown below.
        j: See the function body; the default is shown below.
        gamma: See the function body; the default is shown below.
        n_iter: See the function body; the default is shown below. Default: 8.
        return_history: See the function body; the default is shown below. Default: False.
        landau_output_unit: See the function body; the default is shown below. Default: 'mm'.
        mean_delta_energy: See the function body; the default is shown below.
        rho_water: See the function body; the default is shown below. Default: 1.0.
        density_effect_delta: See the function body; the default is shown below. Default: 0.0.

    Returns:
        Equivalent thicknesses (in mm), plus the iteration history if `return_history`.
    """
    angle_xp_mrad = float(angle_xp_mrad)
    angle_yp_mrad = float(angle_yp_mrad)
    angle_theta_mrad = float(angle_theta_mrad)

    pc = float(pc)
    beta = float(beta)
    gamma = float(gamma)
    z = float(z)
    X0 = float(X0)

    delta_energy = float(delta_energy)
    mean_delta_energy = float(mean_delta_energy)

    K = float(K)
    Z_A_water = float(Z_A_water)
    rest_energy_electron = float(rest_energy_electron)
    I = float(I)
    j = float(j)

    rho_water = float(rho_water)
    density_effect_delta = float(density_effect_delta)

    input_values = [
        angle_xp_mrad,
        angle_yp_mrad,
        angle_theta_mrad,
        pc,
        beta,
        gamma,
        z,
        X0,
        delta_energy,
        mean_delta_energy,
        K,
        Z_A_water,
        rest_energy_electron,
        I,
        j,
        rho_water,
        density_effect_delta,
    ]

    if not np.all(np.isfinite(input_values)):
        raise ValueError(
            "All input parameters must be finite."
        )

    if not 0.0 < beta < 1.0 or gamma <= 1.0:
        raise ValueError(
            "Require 0 < beta < 1 and gamma > 1."
        )

    gamma_expected = 1.0 / np.sqrt(1.0 - beta**2)

    if not np.isclose(
        gamma,
        gamma_expected,
        rtol=1.0e-4,
        atol=0.0,
    ):
        raise ValueError(
            "beta and gamma must refer to the same energy."
        )

    if (
        pc <= 0.0
        or z == 0.0
        or X0 <= 0.0
        or K <= 0.0
        or Z_A_water <= 0.0
        or rest_energy_electron <= 0.0
        or I <= 0.0
        or rho_water <= 0.0
        or density_effect_delta < 0.0
    ):
        raise ValueError(
            "Invalid physical parameters: require positive "
            "pc, X0, K, Z_A_water, electron rest energy, I "
            "and rho_water; nonzero z; non-negative "
            "density_effect_delta."
        )

    if delta_energy < 0.0 or mean_delta_energy < 0.0:
        raise ValueError(
            "Energy losses must be non-negative."
        )

    n_iter_int = int(n_iter)

    if n_iter_int < 0 or n_iter_int != n_iter:
        raise ValueError(
            "n_iter must be a non-negative integer."
        )

    output_unit = str(landau_output_unit).strip().lower()

    if output_unit not in ("mm", "cm"):
        raise ValueError(
            "landau_output_unit must be 'mm' or 'cm'."
        )

    energy_length_factor = (
        10.0 if output_unit == "mm" else 1.0
    )

    # ------------------------------------------------------------
    # MCS: same iterative model as the existing function.
    # ------------------------------------------------------------
    def solve_equivalent_x_mcs(theta_rad):
        theta_rad = abs(float(theta_rad))

        if theta_rad == 0.0:
            return 0.0, [0.0]

        x_eq = (
            (
                theta_rad * beta * pc
                / (13.6 * abs(z))
            ) ** 2
            * X0
        )

        history = [x_eq]

        for _ in range(n_iter_int):
            arg = max(
                x_eq * z**2 / (X0 * beta**2),
                1.0e-30,
            )

            corr = 1.0 + 0.038 * np.log(arg)

            if corr <= 1.0e-12:
                raise ValueError(
                    "MCS logarithmic correction is non-positive "
                    "or too small: check model validity."
                )

            x_eq = (
                (
                    theta_rad * beta * pc
                    / (13.6 * abs(z) * corr)
                ) ** 2
                * X0
            )

            history.append(x_eq)

        return x_eq, history

    equivalent_x_MCS_xp, history_MCS_xp = (
        solve_equivalent_x_mcs(angle_xp_mrad * 1.0e-3)
    )

    equivalent_x_MCS_yp, history_MCS_yp = (
        solve_equivalent_x_mcs(angle_yp_mrad * 1.0e-3)
    )

    equivalent_x_MCS_theta, history_MCS_theta = (
        solve_equivalent_x_mcs(angle_theta_mrad * 1.0e-3)
    )

    # ------------------------------------------------------------
    # Landau MPV inversion.
    # csi is energy-loss scale per cm: MeV/cm.
    # ------------------------------------------------------------
    csi = (
        (K / 2.0)
        * Z_A_water
        * rho_water
        * z**2
        / beta**2
    )

    term_const = (
        np.log(
            2.0
            * rest_energy_electron
            * beta**2
            * gamma**2
            / I
        )
        + j
        - beta**2
        - density_effect_delta
    )

    if delta_energy == 0.0:
        x_landau_cm = 0.0
        history_Landau = [0.0]

    else:
        if term_const <= 0.0:
            raise ValueError(
                "Non-positive initial Landau denominator."
            )

        x_landau_cm = delta_energy / (csi * term_const)
        history_Landau = [x_landau_cm]

        for _ in range(n_iter_int):
            xi = csi * x_landau_cm

            denom = csi * (
                term_const + np.log(xi / I)
            )

            if not np.isfinite(denom) or denom <= 0.0:
                raise ValueError(
                    "Invalid Landau inversion denominator: "
                    "check inputs and model validity."
                )

            x_landau_cm = delta_energy / denom
            history_Landau.append(x_landau_cm)

    # ------------------------------------------------------------
    # Bethe-Bloch: fixed-energy mean stopping power.
    # Projectile rest energy follows from pc = beta*gamma*M*c^2.
    # ------------------------------------------------------------
    projectile_rest_energy = pc / (beta * gamma)

    mass_ratio = (
        rest_energy_electron / projectile_rest_energy
    )

    t_max = (
        2.0
        * rest_energy_electron
        * beta**2
        * gamma**2
        / (
            1.0
            + 2.0 * gamma * mass_ratio
            + mass_ratio**2
        )
    )

    bethe_log_argument = (
        2.0
        * rest_energy_electron
        * beta**2
        * gamma**2
        * t_max
        / I**2
    )

    bethe_bracket = (
        0.5 * np.log(bethe_log_argument)
        - beta**2
        - density_effect_delta / 2.0
    )

    stopping_power_water = (
        K
        * Z_A_water
        * rho_water
        * z**2
        / beta**2
        * bethe_bracket
    )

    if (
        not np.isfinite(stopping_power_water)
        or stopping_power_water <= 0.0
    ):
        raise ValueError(
            "Bethe-Bloch returned non-positive or non-finite "
            "stopping power. Check units and validity range."
        )

    x_bethe_cm = (
        mean_delta_energy / stopping_power_water
    )

    x_equivalent_landau = (
        x_landau_cm * energy_length_factor
    )

    x_equivalent_bethe = (
        x_bethe_cm * energy_length_factor
    )

    if return_history:
        return {
            "equivalent_x_MCS_xp": equivalent_x_MCS_xp,
            "equivalent_x_MCS_yp": equivalent_x_MCS_yp,
            "equivalent_x_MCS_theta": equivalent_x_MCS_theta,

            "x_equivalent_landau": x_equivalent_landau,
            "x_equivalent_bethe": x_equivalent_bethe,

            "history_MCS_xp": history_MCS_xp,
            "history_MCS_yp": history_MCS_yp,
            "history_MCS_theta": history_MCS_theta,
            "history_Landau": history_Landau,

            "x_landau_cm": x_landau_cm,
            "x_bethe_cm": x_bethe_cm,

            "delta_energy_mpv_MeV": delta_energy,
            "mean_delta_energy_MeV": mean_delta_energy,

            "stopping_power_water_MeV_per_cm": (
                stopping_power_water
            ),

            "projectile_rest_energy_MeV": (
                projectile_rest_energy
            ),

            "T_max_MeV": t_max,
            "energy_thickness_unit": output_unit,
            "bethe_method": "constant_stopping_power",
        }

    return (
        equivalent_x_MCS_xp,
        equivalent_x_MCS_yp,
        equivalent_x_MCS_theta,
        x_equivalent_landau,
        x_equivalent_bethe,
    )

########################################
# 14. Helpers for the final runs
########################################

def run_analysis(
    results_masked_vacuum,
    results_masked_air,
    df_original_vacuum,
    stats_angle,
    xbin,
    xpbin,
    z0,
    sigma_0_angle,
    sigma_0_space,
    sigma_0_theta,
    z_nozzle_start,
    z_nozzle_end,
    ripple_filters=False,
    covariance0_x=None,
    covariance0_y=None,
    profile_pdf_store=None,
):
    """
    Vacuum-versus-air analysis at the scoring positions: prepends the source to the measured sigmas and runs direct and inverse methods (propagation, difference of squares, state space, deconvolution), with and without air, plus profile figures.

    Args:
        results_masked_vacuum: See the function body; the default is shown below.
        results_masked_air: See the function body; the default is shown below.
        df_original_vacuum: See the function body; the default is shown below.
        stats_angle: Dict of angular contributions from `compute_all_stats`.
        xbin: Uniform spatial grid [mm] used for PDFs, convolution and deconvolution.
        xpbin: Uniform angular grid [mrad].
        z0: Position [mm] of the source/reference plane.
        sigma_0_angle: Initial angular sigma [mrad].
        sigma_0_space: Initial spatial sigma [mm].
        sigma_0_theta: Standard deviation (units as in the name/context).
        z_nozzle_start: Position along the beam line.
        z_nozzle_end: Position along the beam line.
        ripple_filters: True if the ripple filters are in the beam line. Default: False.
        covariance0_x: Initial position-angle covariance in x [mm*mrad]; None for none. Default: None.
        covariance0_y: Initial position-angle covariance in y [mm*mrad]; None for none. Default: None.
        profile_pdf_store: Optional store for the profile PDFs. Default: None.

    Returns:
        Tuple of comparison tables, per-method results and figures consumed by `run_whole`.
    """
    positions_scoring_mm = np.array([-960.0, -600.0, 0.0, 1000.0])

    def _prepend_source(results):
        sigma_xp = np.asarray([r["sigma_xp"] for r in results], dtype=float)
        sigma_yp = np.asarray([r["sigma_yp"] for r in results], dtype=float)
        sigma_x = np.asarray([r["sigma_x"] for r in results], dtype=float)
        sigma_y = np.asarray([r["sigma_y"] for r in results], dtype=float)
        sigma_theta = np.asarray([r["sigma_theta"] for r in results], dtype=float)
        return (
            np.insert(sigma_xp, 0, sigma_0_angle),
            np.insert(sigma_yp, 0, sigma_0_angle),
            np.insert(sigma_x, 0, sigma_0_space),
            np.insert(sigma_y, 0, sigma_0_space),
            np.insert(sigma_theta, 0, sigma_0_theta),
        )

    (
        sigma_meas_xp_vacuum,
        sigma_meas_yp_vacuum,
        sigma_meas_x_vacuum,
        sigma_meas_y_vacuum,
        sigma_meas_theta_vacuum,
    ) = _prepend_source(results_masked_vacuum)

    (
        sigma_meas_xp_air,
        sigma_meas_yp_air,
        sigma_meas_x_air,
        sigma_meas_y_air,
        sigma_meas_theta_air,
    ) = _prepend_source(results_masked_air)
    
    if covariance0_x is None or covariance0_y is None:
        raise ValueError(
            "run_analysis richiede covariance0_x e "
            "covariance0_y al piano z0."
        )

    covariance0_by_plane = {
        "xp": float(covariance0_x),
        "yp": float(covariance0_y),
    }

    if not all(
        np.isfinite(value)
        for value in covariance0_by_plane.values()
    ):
        raise ValueError(
            "Le covarianze iniziali devono essere finite."
        )

    covariance_measured_by_plane = {
        "xp": np.concatenate((
            [covariance0_by_plane["xp"]],
            np.asarray(
                [r["cov_x"] for r in results_masked_vacuum],
                dtype=float,
            ),
        )),
        "yp": np.concatenate((
            [covariance0_by_plane["yp"]],
            np.asarray(
                [r["cov_y"] for r in results_masked_vacuum],
                dtype=float,
            ),
        )),
    }

    expected_shape = (positions_scoring_mm.size + 1,)

    for plane, values in covariance_measured_by_plane.items():
        if values.shape != expected_shape:
            raise ValueError(
                f"{plane}: attese {expected_shape[0]} "
                f"covarianze, ricevuta shape {values.shape}."
            )

        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"{plane}: covarianze non finite."
            )

    sigma_window_attr = {
        "xp": float(stats_angle["xp"]["window_angle_variation_std"]),
        "yp": float(stats_angle["yp"]["window_angle_variation_std"]),
    }
    nozzle_key = (
        "nozzle_ripple_angle_variation_std"
        if ripple_filters
        else "nozzle_angle_variation_std"
    )

    sigma_nozzle_attr = {
        "xp": float(stats_angle["xp"][nozzle_key]),
        "yp": float(stats_angle["yp"][nozzle_key]),
    }

    z_scatt = np.array([-1093.0], dtype=float)
    sigma_scatt_attr = {
        "xp": np.array([sigma_window_attr["xp"]], dtype=float),
        "yp": np.array([sigma_window_attr["yp"]], dtype=float),
    }
    distributed_segments = {
        "xp": [
            build_distributed_segment_from_total_sigma(
                z_start=z_nozzle_start,
                z_end=z_nozzle_end,
                sigma_total=sigma_nozzle_attr["xp"],
            )
        ],
        "yp": [
            build_distributed_segment_from_total_sigma(
                z_start=z_nozzle_start,
                z_end=z_nozzle_end,
                sigma_total=sigma_nozzle_attr["yp"],
            )
        ],
    }

    Zout_prop, sigmas_space_prop, sigmas_angle_prop = {}, {}, {}
    Zout_conv_final, sigmas_angle_conv_final, pdf_space_conv_final = {}, {}, {}
    Z_ss, sigmas_space_ss, sigmas_theta_ss, cov_ss = {}, {}, {}, {}

    for attr in ("xp", "yp"):
        sigma_scatt_angle = sigma_scatt_attr[attr]
        (
            Zout_prop[attr],
            sigmas_space_prop[attr],
            sigmas_angle_prop[attr],
        ) = sumQuadProp_with_air(
            z_scatt=z_scatt,
            sigma_scatt_angle=sigma_scatt_angle,
            sigma0_space=sigma_0_space,
            sigma0_angle=sigma_0_angle,
            z0=z0,
            z_scorings=positions_scoring_mm,
            air_segments=distributed_segments[attr],
            covariance0=covariance0_x if attr == "xp" else covariance0_y
        )
        (
            Zout_conv_final[attr],
            sigmas_angle_conv_final[attr],
            pdf_space_conv_final[attr],
        ) = ConvFinal_with_air(
            z_scatt=z_scatt,
            sigma_scatt_angle=sigma_scatt_angle,
            sigma0_space=sigma_0_space,
            sigma0_angle=sigma_0_angle,
            z0=z0,
            z_scorings=positions_scoring_mm,
            xbin=xbin,
            air_segments=distributed_segments[attr],
            covariance0=covariance0_x if attr == "xp" else covariance0_y
        )
        (
            Z_ss[attr],
            sigmas_space_ss[attr],
            sigmas_theta_ss[attr],
            cov_ss[attr],
        ) = state_space_propagation_with_air(
            z_scatt=z_scatt,
            sigma_scatt_angle=sigma_scatt_angle,
            sigma0_space=sigma_0_space,
            sigma0_angle=sigma_0_angle,
            z0=z0,
            z_scorings=positions_scoring_mm,
            air_segments = distributed_segments[attr],
            covariance0=covariance0_by_plane[attr]
        )

    Zout_dq_prop, sigmas_space_dq_prop, sigmas_angle_dq_prop = {}, {}, {}
    Zout_deconvolution, sigmas_angle_deconvolution, pdf_space_deconvolution, deconvolution_diagnostics = {}, {}, {}, {}
    Zout_ss_inv, sigmas_space_ss_inv, sigmas_angle_ss_inv, covariance_inverse = {}, {}, {}, {}

    for attr in ("xp", "yp"):
        sigma_scatt_angle = sigma_scatt_attr[attr]
        sigma_angle_measured = (
            sigma_meas_xp_vacuum if attr == "xp" else sigma_meas_yp_vacuum
        )
        sigma_space_measured = (
            sigma_meas_x_vacuum if attr == "xp" else sigma_meas_y_vacuum
        )
        covariance_measured = covariance_measured_by_plane[attr]

        space_column = "x - coordinate" if attr == "xp" else "y - coordinate"

        (
            Zout_ss_inv[attr],
            sigmas_space_ss_inv[attr],
            sigmas_angle_ss_inv[attr],
            covariance_inverse[attr],
        ) = state_space_diffquad_prop_with_air(
            z_scatt=z_scatt,
            sigma_scatt_angle=sigma_scatt_angle,
            z0=z0,
            z_scorings=positions_scoring_mm,
            sigmas_angle_measured=sigma_angle_measured,
            sigmas_space_measured=sigma_space_measured,
            covariance_measured=covariance_measured,
            air_segments=distributed_segments[attr]
        )
        (
            Zout_dq_prop[attr],
            sigmas_space_dq_prop[attr],
            sigmas_angle_dq_prop[attr],
        ) = diffQuad_prop_with_air(
            z_scatt=z_scatt,
            sigma_scatt_angle=sigma_scatt_angle,
            z0=z0,
            z_scorings=positions_scoring_mm,
            sigmas_angle_measured=sigma_angle_measured,
            sigmas_space_measured=sigma_space_measured,
            air_segments= distributed_segments[attr],

        )

        pdf_meas_space = build_measured_space_pdfs(
            xbin,
            sigma_space_measured,
        )
        expected_npdf = len(positions_scoring_mm) + 1
        if len(pdf_meas_space) != expected_npdf:
            raise RuntimeError(
                f"{attr}: received {len(pdf_meas_space)} PDFs; expected {expected_npdf}."
            )

        print(
            f"\n[{attr}] Deconvoluzione di PDF gaussiane: "
            f"{len(pdf_meas_space)} PDF "
            f"(sorgente + {len(positions_scoring_mm)} superfici)."
        )

        (
            Zout_deconvolution[attr],
            sigmas_angle_deconvolution[attr],
            pdf_space_deconvolution[attr],
            deconvolution_diagnostics[attr]
        ) = deconvolutionFinal_with_air(
            z_scatt=z_scatt,
            sigma_scatt_angle=sigma_scatt_angle,
            pdf_meas_space=pdf_meas_space,
            sigma_meas_space=sigma_space_measured,
            sigma_meas_angle=sigma_angle_measured,
            z0=z0,
            z_scorings=positions_scoring_mm,
            xbin=xbin,
            air_segments=distributed_segments[attr],
            lambd=None,
            verbose=True,
        )


    import inspect

    print("\n" + "=" * 80)
    print("ACTIVE WIENER FUNCTIONS")
    print("=" * 80)

    print("\n--- wiener_deconvolution_fixed_lambda ---")
    print(inspect.getsource(wiener_deconvolution_fixed_lambda))

    print("\n--- deconvolve_wiener ---")
    print(inspect.getsource(deconvolve_wiener))

    print("\n--- find_optimal_lambda_forward ---")
    print(inspect.getsource(find_optimal_lambda_forward))

    print("\n--- reconvolve_same_grid ---")
    print(inspect.getsource(reconvolve_same_grid))

    print("\n--- deconvolutionFinal_with_air ---")
    print(inspect.getsource(deconvolutionFinal_with_air))

    labels_surfaces = [
        f"{z0 / 10.0:.1f} cm",
        *[f"{z / 10.0:.1f} cm" for z in positions_scoring_mm],
    ]

    Zout_deconvolution_xp = Zout_deconvolution["xp"]
    Zout_deconvolution_yp = Zout_deconvolution["yp"]
    prop_xp_angle = sigmas_angle_prop["xp"]
    prop_yp_angle = sigmas_angle_prop["yp"]
    prop_x_space = sigmas_space_prop["xp"]
    prop_y_space = sigmas_space_prop["yp"]
    ss_x = sigmas_space_ss["xp"]
    ss_y = sigmas_space_ss["yp"]
    ss_xp = sigmas_theta_ss["xp"]
    ss_yp = sigmas_theta_ss["yp"]

    conv_final_x = np.array([
        fit_sigma_from_sampled_pdf(xbin, pdf)
        for pdf in pdf_space_conv_final["xp"]
    ])
    conv_final_y = np.array([
        fit_sigma_from_sampled_pdf(xbin, pdf)
        for pdf in pdf_space_conv_final["yp"]
    ])
    conv_final_xp = sigmas_angle_conv_final["xp"]
    conv_final_yp = sigmas_angle_conv_final["yp"]

    dq_prop_xp_angle = sigmas_angle_dq_prop["xp"]
    dq_prop_yp_angle = sigmas_angle_dq_prop["yp"]
    dq_prop_x_space = sigmas_space_dq_prop["xp"]
    dq_prop_y_space = sigmas_space_dq_prop["yp"]

    deconvolution_diagnostics_x = deconvolution_diagnostics["xp"]
    deconvolution_diagnostics_y = deconvolution_diagnostics["yp"]

    deconvolution_final_x = np.asarray(
        deconvolution_diagnostics_x["sigma_deconvolved_mm"],
        dtype=float,
    )

    deconvolution_final_y = np.asarray(
        deconvolution_diagnostics_y["sigma_deconvolved_mm"],
        dtype=float,
    )

    print("\n[DECONVOLUTION SIGMAS ACTUALLY USED FOR PLOT — X]")
    for z_value, sigma_value in zip(
        Zout_deconvolution_xp,
        deconvolution_final_x
    ):
        print(f"z = {z_value:9.3f} mm | sigma_plot = {sigma_value:12.6f} mm")

    print("\n[DECONVOLUTION SIGMAS ACTUALLY USED FOR PLOT — Y]")
    for z_value, sigma_value in zip(
        Zout_deconvolution_yp,
        deconvolution_final_y
    ):
        print(f"z = {z_value:9.3f} mm | sigma_plot = {sigma_value:12.6f} mm")


    deconvolution_final_xp = sigmas_angle_deconvolution["xp"]
    deconvolution_final_yp = sigmas_angle_deconvolution["yp"]
    ss_inverse_x = sigmas_space_ss_inv["xp"]
    ss_inverse_y = sigmas_space_ss_inv["yp"]

    for i, z_surf in enumerate(positions_scoring_mm):
        print(f"\n=== Surface loop i={i}, z_surf={z_surf} mm ===")
        z_surf_cm = z_surf / 10.0
        surface_df = df_original_vacuum.loc[
            np.isclose(
                df_original_vacuum["scoring_surface"].to_numpy(dtype=float),
                z_surf_cm,
                rtol=0.0,
                atol=1e-9,
            )
        ].copy()
        data_dict = {
            "xp": clean_data(surface_df, "x_prime"),
            "yp": clean_data(surface_df, "y_prime"),
            "x": clean_data(surface_df, "x - coordinate"),
            "y": clean_data(surface_df, "y - coordinate"),
        }
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        axes = axes.ravel()
        idx = i + 1
        configs = [
            ("xp", "x' [mrad]", xpbin, prop_xp_angle, ss_xp, conv_final_xp),
            ("yp", "y' [mrad]", xpbin, prop_yp_angle, ss_yp, conv_final_yp),
            ("x", "x [mm]", xbin, prop_x_space, ss_x, conv_final_x),
            ("y", "y [mm]", xbin, prop_y_space, ss_y, conv_final_y),
        ]
        for ax_idx, (key, unit, grid_coord, prop_list, ss_list, conv_list) in enumerate(configs):
            ax = axes[ax_idx]
            current_data = data_dict[key]
            hist_vals, bin_edges = np.histogram(current_data, bins=grid_coord, density=False)
            bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            bin_width = float(bin_edges[1] - bin_edges[0])
            n_total = len(current_data)
            mu_plot = 0.0 if key in ("xp", "yp") else float(np.mean(current_data))
            sigma_prop = float(prop_list[idx])
            sigma_ss = float(ss_list[idx])
            sigma_conv = float(conv_list[idx])
            ax.bar(bin_centers, hist_vals, width=bin_width, alpha=0.25, color="grey", edgecolor="none", label=f"Data (original) {key}")
            ax.step(bin_centers, gaussian_model_counts(bin_centers, n_total, mu_plot, sigma_prop, 0.0, bin_width), where="mid", color="g", lw=1.6, linestyle="--", label=f"Sigma Prop: {sigma_prop:.3f}")
            ax.step(bin_centers, gaussian_model_counts(bin_centers, n_total, mu_plot, sigma_ss, 0.0, bin_width), where="mid", color="orange", lw=1.8, linestyle="--", label=f"State Space sigma: {sigma_ss:.3f}")
            ax.step(bin_centers, gaussian_model_counts(bin_centers, n_total, mu_plot, sigma_conv, 0.0, bin_width), where="mid", color="purple", lw=1.8, linestyle="--", label=f"ConvFinal sigma: {sigma_conv:.3f}")
            ax.set_title(f"{key} at {z_surf_cm:.1f} cm", fontsize=22, fontweight="bold")
            ax.set_xlabel(unit, fontsize=16, fontweight="bold")
            ax.set_ylabel("Counts", fontsize=16, fontweight="bold")
            ax.legend(fontsize="x-small", loc="upper right")
            ax.grid(alpha=0.2)
        plt.suptitle(f"Surface z = {z_surf:.1f} mm (Original data)", fontsize=22, fontweight="bold")
        plt.tight_layout(rect=[0, 0.03, 1, 0.96])
        plt.show()

    window_angle_std_xp = stats_angle["xp"]["window_angle_std"]
    window_angle_std_yp = stats_angle["yp"]["window_angle_std"]
    window_theta_std_xp = stats_angle["xp"]["window_theta_std"]
    window_theta_std_yp = stats_angle["yp"]["window_theta_std"]
    window_angle_variation_std_xp = stats_angle["xp"]["window_angle_variation_std"]
    window_angle_variation_std_yp = stats_angle["yp"]["window_angle_variation_std"]

    if not ripple_filters:
        nozzle_label = "Nozzle"
        nozzle_theta_std_xp = stats_angle["xp"]["nozzle_theta_std"]
        nozzle_theta_std_yp = stats_angle["yp"]["nozzle_theta_std"]
        nozzle_angle_variation_std_xp = stats_angle["xp"]["nozzle_angle_variation_std"]
        nozzle_angle_variation_std_yp = stats_angle["yp"]["nozzle_angle_variation_std"]
    else:
        nozzle_label = "Nozzle and Ripple filters"
        nozzle_theta_std_xp = stats_angle["xp"]["nozzle_ripple_theta_std"]
        nozzle_theta_std_yp = stats_angle["yp"]["nozzle_ripple_theta_std"]
        nozzle_angle_variation_std_xp = stats_angle["xp"]["nozzle_ripple_angle_variation_std"]
        nozzle_angle_variation_std_yp = stats_angle["yp"]["nozzle_ripple_angle_variation_std"]

    scatterers_comparison = pd.DataFrame({
        ("", "Scatterers"): ["Vacuum Window", nozzle_label],
        ("FROM INTEGRAL DATASET (variation of STDs)", "In x' (mrad)"): [window_angle_std_xp, sigma_nozzle_attr["xp"]],
        ("FROM INTEGRAL DATASET (variation of STDs)", "In y' (mrad)"): [window_angle_std_yp, sigma_nozzle_attr["yp"]],
        ("FROM INTEGRAL DATASET (variation of STDs)", "In theta (mrad)"): [window_theta_std_xp, nozzle_theta_std_xp],
        ("FROM DIFFERENTIAL DATASET (STD of variations)", "In x' (mrad)"): [window_angle_variation_std_xp, nozzle_angle_variation_std_xp],
        ("FROM DIFFERENTIAL DATASET (STD of variations)", "In y' (mrad)"): [window_angle_variation_std_yp, nozzle_angle_variation_std_yp],
    })
    scatterers_comparison.columns = pd.MultiIndex.from_tuples(scatterers_comparison.columns)

    direct_methods_comparison = pd.DataFrame({
        ("", "Scoring surfaces"): labels_surfaces,
        ("FROM INTEGRAL DATASET", "STD in x (mm)"): sigma_meas_x_vacuum,
        ("FROM INTEGRAL DATASET", "STD in y (mm)"): sigma_meas_y_vacuum,
        ("FROM SUM OF SQUARES", "STD in x (mm)"): prop_x_space,
        ("FROM SUM OF SQUARES", "STD in y (mm)"): prop_y_space,
        ("FROM CONVOLUTION", "STD in x (mm)"): conv_final_x,
        ("FROM CONVOLUTION", "STD in y (mm)"): conv_final_y,
        ("FROM STATE SPACE", "STD in x (mm)"): ss_x,
        ("FROM STATE SPACE", "STD in y (mm)"): ss_y,
    })
    direct_methods_comparison.columns = pd.MultiIndex.from_tuples(direct_methods_comparison.columns)

    inverse_methods_comparison = pd.DataFrame({
        ("", "Scoring surfaces"): labels_surfaces,
        ("FROM DIFFERENCE OF SQUARES", "STD in x (mm)"): dq_prop_x_space,
        ("FROM DIFFERENCE OF SQUARES", "STD in y (mm)"): dq_prop_y_space,
        ("FROM DECONVOLUTION", "STD in x (mm)"): deconvolution_final_x,
        ("FROM DECONVOLUTION", "STD in y (mm)"): deconvolution_final_y,
        ("FROM STATE SPACE", "STD in x (mm)"): ss_inverse_x,
        ("FROM STATE SPACE", "STD in y (mm)"): ss_inverse_y,
    })
    inverse_methods_comparison.columns = pd.MultiIndex.from_tuples(inverse_methods_comparison.columns)

    if profile_pdf_store is not None:
        profile_pdf_store.update({
            "xgrid_mm": np.array(
                xbin,
                dtype=float,
                copy=True,
            ),
            "z_cm": (
                np.asarray(
                    Zout_deconvolution["xp"],
                    dtype=float,
                ) / 10.0
            ),
            "pdf_deconvolved": {
                "x": np.array(
                    pdf_space_deconvolution["xp"],
                    dtype=float,
                    copy=True,
                ),
                "y": np.array(
                    pdf_space_deconvolution["yp"],
                    dtype=float,
                    copy=True,
                ),
            },
        })

    return (
        scatterers_comparison,
        direct_methods_comparison,
        inverse_methods_comparison,
        sigma_meas_xp_vacuum,
        sigma_meas_yp_vacuum,
        sigma_meas_x_vacuum,
        sigma_meas_y_vacuum,
        sigma_meas_theta_vacuum,
        sigma_meas_xp_air,
        sigma_meas_yp_air,
        sigma_meas_x_air,
        sigma_meas_y_air,
        sigma_meas_theta_air,
    )

def run_air_methods(
    z_kicks,
    sigma_kicks_angle,
    air_segments,
    sigma_0_space,
    sigma_0_angle,
    sigma_meas_angle,
    sigma_meas_space,
    xbin,
    z0,
    positions_scoring_mm,
    deconvolution_verbose=False,
    covariance0=None,
):

    """
    Run all air-aware methods (propagation, convolution, difference of squares, state space, deconvolution) for one scatterer configuration.

    Args:
        z_kicks: Position along the beam line.
        sigma_kicks_angle: Standard deviation (units as in the name/context).
        air_segments: Distributed air segments (z_start, z_end, sigma_per_sqrt_mm); None for no distributed air.
        sigma_0_space: Initial spatial sigma [mm].
        sigma_0_angle: Initial angular sigma [mrad].
        sigma_meas_angle: Measured angular sigmas [mrad] (source + surfaces).
        sigma_meas_space: Measured spatial sigmas [mm] (source + surfaces).
        xbin: Uniform spatial grid [mm] used for PDFs, convolution and deconvolution.
        z0: Position [mm] of the source/reference plane.
        positions_scoring_mm: Scoring-surface positions [mm], in beam order.
        deconvolution_verbose: Print deconvolution diagnostics if True. Default: False.
        covariance0: Initial position-angle covariance [mm*mrad]. Default: None.

    Returns:
        Dict of results.
    """
    result = {}

    (
        result["Zout_prop"],
        result["space_prop"],
        result["angle_prop"],
    ) = sumQuadProp_with_air(
        z_scatt=z_kicks,
        sigma_scatt_angle=sigma_kicks_angle,
        sigma0_space=sigma_0_space,
        sigma0_angle=sigma_0_angle,
        z0=z0,
        z_scorings=positions_scoring_mm,
        air_segments=air_segments,
        covariance0=covariance0
    )

    (
        result["Zout_conv"],
        result["angle_conv"],
        result["pdf_conv"],
    ) = ConvFinal_with_air(
        z_scatt=z_kicks,
        sigma_scatt_angle=sigma_kicks_angle,
        sigma0_space=sigma_0_space,
        sigma0_angle=sigma_0_angle,
        z0=z0,
        z_scorings=positions_scoring_mm,
        xbin=xbin,
        air_segments=air_segments,
        covariance0=covariance0
    )

    (
        result["Zout_ss"],
        result["space_ss"],
        result["angle_ss"],
        result["cov_ss"],
    ) = state_space_propagation_with_air(
        z_scatt=z_kicks,
        sigma_scatt_angle=sigma_kicks_angle,
        sigma0_space=sigma_0_space,
        sigma0_angle=sigma_0_angle,
        z0=z0,
        z_scorings=positions_scoring_mm,
        air_segments=air_segments,
        covariance0=covariance0,
    )

    (
        result["Zout_dq"],
        result["space_dq"],
        result["angle_dq"],
    ) = diffQuad_prop_with_air(
        z_scatt=z_kicks,
        sigma_scatt_angle=sigma_kicks_angle,
        z0=z0,
        z_scorings=positions_scoring_mm,
        sigmas_angle_measured=sigma_meas_angle,
        sigmas_space_measured=sigma_meas_space,
        air_segments=air_segments,
    )

    (
        result["Zout_deconv"],
        result["angle_deconv"],
        result["pdf_deconv"],
        result["deconvolution_diagnostics"],
    ) = deconvolutionFinal_with_air(
        z_scatt=z_kicks,
        sigma_scatt_angle=sigma_kicks_angle,
        pdf_meas_space=build_measured_space_pdfs(
                xbin,
                sigma_meas_space,
            ),
        sigma_meas_space=sigma_meas_space,
        sigma_meas_angle=sigma_meas_angle,
        z0=z0,
        z_scorings=positions_scoring_mm,
        xbin=xbin,
        air_segments=air_segments,
        lambd=None,
        sigma_method="fit",
        verbose=deconvolution_verbose,
    )

    (
        result["Zout_ss_inv"],
        result["space_ss_inv"],
        result["angle_ss_inv"],
        result["cov_ss_inv"],
    ) = state_space_diffquad_prop_with_air(
        z_scatt=z_kicks,
        sigma_scatt_angle=sigma_kicks_angle,
        z0=z0,
        z_scorings=positions_scoring_mm,
        sigmas_angle_measured=sigma_meas_angle,
        sigmas_space_measured=sigma_meas_space,
        covariance_measured=None,
        air_segments=air_segments,
    )

    result["space_conv"] = np.array([
        measure_sigma(
            xbin,
            pdf,
            method="fit",
            fit_window=None,
        )
        for pdf in result["pdf_conv"]
    ], dtype=float)

    # Sigma del fit: è la quantità inviata al plot inverso.
    result["space_deconv"] = np.asarray(
        [
            measure_sigma(
                xbin,
                pdf,
                method="fit",
                fit_window=None,
            )
            for pdf in result["pdf_deconv"]
        ],
        dtype=float,
    )

    result["space_deconv"][0] = float(
        sigma_meas_space[0]
    )

    # RMS globale: conservato separatamente per diagnostica.
    result["space_deconv_moment"] = np.asarray(
        [
            measure_sigma(
                xbin,
                pdf,
                method="fit",
                fit_window=None,
            )
            for pdf in result["pdf_deconv"]
        ],
        dtype=float,
    )

    if deconvolution_verbose:
        print("\n" + "=" * 78)
        print("CONTROLLO SIGMA DECONVOLUTA IN ARIA")
        print("=" * 78)

        diagnostics = result["deconvolution_diagnostics"]

        print(
            f"{'z [mm]':>10} "
            f"{'RMS [mm]':>14} "
            f"{'Fit [mm]':>14} "
            f"{'Plot [mm]':>14} "
            f"{'Lambda':>14} "
            f"{'Neg. raw':>14}"
        )

        for index, (z_value, pdf) in enumerate(
            zip(
                result["Zout_deconv"],
                result["pdf_deconv"],
            )
        ):
            sigma_fit = fit_sigma_from_sampled_pdf(
                xbin,
                pdf,
            )

            print(
                f"{z_value:10.1f} "
                f"{result['space_deconv_moment'][index]:14.8f} "
                f"{sigma_fit:14.8f} "
                f"{result['space_deconv'][index]:14.8f} "
                f"{diagnostics['lambda_values'][index]:14.6e} "
                f"{diagnostics['negative_fraction_raw'][index]:14.6e}"
            )

    return result

def run_one_distributed_air_model(
    stats_angle,
    physical_air_segments,
    air_dz,
    sigma0_space,
    sigma0_angle,
    sigma_meas_xp,
    sigma_meas_yp,
    sigma_meas_x,
    sigma_meas_y,
    xbin,
    z0,
    z_scoring,
    z_nozzle_start,
    z_nozzle_end,
    ripple_filters=False,
    deconvolution_verbose=False,
    covariance0_x=None,
    covariance0_y=None,
):
    """
    Run the air methods for one distributed-air model.

    Args:
        stats_angle: Dict of angular contributions from `compute_all_stats`.
        physical_air_segments: See the function body; the default is shown below.
        air_dz: See the function body; the default is shown below.
        sigma0_space: Initial spatial sigma [mm].
        sigma0_angle: Initial angular sigma [mrad].
        sigma_meas_xp: Standard deviation (units as in the name/context).
        sigma_meas_yp: Standard deviation (units as in the name/context).
        sigma_meas_x: Standard deviation (units as in the name/context).
        sigma_meas_y: Standard deviation (units as in the name/context).
        xbin: Uniform spatial grid [mm] used for PDFs, convolution and deconvolution.
        z0: Position [mm] of the source/reference plane.
        z_scoring: Position along the beam line.
        z_nozzle_start: Position along the beam line.
        z_nozzle_end: Position along the beam line.
        ripple_filters: True if the ripple filters are in the beam line. Default: False.
        deconvolution_verbose: Print deconvolution diagnostics if True. Default: False.
        covariance0_x: Initial position-angle covariance in x [mm*mrad]; None for none. Default: None.
        covariance0_y: Initial position-angle covariance in y [mm*mrad]; None for none. Default: None.

    Returns:
        Dict of results.
    """
    results = {}

    for attr in ("xp", "yp"):

        sigma_window = float(
            stats_angle[attr]["window_angle_variation_std"]
        )

        nozzle_key = (
            "nozzle_ripple_angle_variation_std"
            if ripple_filters
            else "nozzle_angle_variation_std"
        )

        sigma_nozzle = float(
            stats_angle[attr][nozzle_key]
        )

        sigma_meas_angle = (
            sigma_meas_xp
            if attr == "xp"
            else sigma_meas_yp
        )

        sigma_meas_space = (
            sigma_meas_x
            if attr == "xp"
            else sigma_meas_y
        )

        # Vacuum window: scatterer puntiforme
        z_kicks, sigma_kicks = build_thin_scatterers(
            z_window=-1093.0,
            sigma_window=sigma_window,
        )

        # Nozzle: scatterer distribuito
        nozzle_segment = (
            build_distributed_segment_from_total_sigma(
                z_start=z_nozzle_start,
                z_end=z_nozzle_end,
                sigma_total=sigma_nozzle,
            )
        )

        # Aria + nozzle: tutti gli scatterer distribuiti
        distributed_segments = [
            nozzle_segment,
            *physical_air_segments[attr],
        ]

        # Questo è opzionale:
        # con gli integrali esatti non cambia il risultato fisico
        distributed_segments = subdivide_air_segments(
            distributed_segments,
            dz=air_dz,
        )
        covariance0 = (
            covariance0_x
            if attr == "xp"
            else covariance0_y
        )

        if covariance0 is None:
            raise ValueError(
                f"run_one_distributed_air_model: "
                f"manca la covarianza iniziale per {attr}."
            )

        results[attr] = run_air_methods(
            z_kicks=z_kicks,
            sigma_kicks_angle=sigma_kicks,
            air_segments=distributed_segments,
            sigma_0_space=sigma0_space,
            sigma_0_angle=sigma0_angle,
            sigma_meas_angle=sigma_meas_angle,
            sigma_meas_space=sigma_meas_space,
            xbin=xbin,
            z0=z0,
            positions_scoring_mm=z_scoring,
            deconvolution_verbose=deconvolution_verbose,
            covariance0=covariance0 
        )

    return results


def run_analysis_with_air_unique_block(
    stats_angle,
    sigma_air_permm_xp,
    sigma_air_permm_yp,
    xbin,
    xpbin,
    z0,
    sigma_0_space,
    sigma_0_angle,
    sigma_meas_xp,
    sigma_meas_yp,
    sigma_meas_x,
    sigma_meas_y,
    positions_scoring_mm,
    results_original_air,
    ripple_filters=False,
    covariance0_x=None,
    covariance0_y=None, 
    profile_pdf_store=None
):

    """
    Run the analysis with air treated as one block.

    Args:
        stats_angle: Dict of angular contributions from `compute_all_stats`.
        sigma_air_permm_xp: Standard deviation (units as in the name/context).
        sigma_air_permm_yp: Standard deviation (units as in the name/context).
        xbin: Uniform spatial grid [mm] used for PDFs, convolution and deconvolution.
        xpbin: Uniform angular grid [mrad].
        z0: Position [mm] of the source/reference plane.
        sigma_0_space: Initial spatial sigma [mm].
        sigma_0_angle: Initial angular sigma [mrad].
        sigma_meas_xp: Standard deviation (units as in the name/context).
        sigma_meas_yp: Standard deviation (units as in the name/context).
        sigma_meas_x: Standard deviation (units as in the name/context).
        sigma_meas_y: Standard deviation (units as in the name/context).
        positions_scoring_mm: Scoring-surface positions [mm], in beam order.
        results_original_air: See the function body; the default is shown below.
        ripple_filters: True if the ripple filters are in the beam line. Default: False.
        covariance0_x: Initial position-angle covariance in x [mm*mrad]; None for none. Default: None.
        covariance0_y: Initial position-angle covariance in y [mm*mrad]; None for none. Default: None.
        profile_pdf_store: Optional store for the profile PDFs. Default: None.

    Returns:
        Tuple of direct/inverse comparison tables.
    """
    del xpbin, results_original_air

    z_scoring = np.asarray(positions_scoring_mm, dtype=float)

    physical_air_segments = {
        "xp": build_air_segments(
            sigma_air_permm_xp,
            z_scoring,
        ),
        "yp": build_air_segments(
            sigma_air_permm_yp,
            z_scoring,
        ),
    }
    z_nozzle_start = -925.5 #mm
    z_nozzle_end = -705.5 #mm
    results = run_one_distributed_air_model(
        stats_angle=stats_angle,
        physical_air_segments=physical_air_segments,
        air_dz=None,
        sigma0_space=sigma_0_space,
        sigma0_angle=sigma_0_angle,
        sigma_meas_xp=sigma_meas_xp,
        sigma_meas_yp=sigma_meas_yp,
        sigma_meas_x=sigma_meas_x,
        sigma_meas_y=sigma_meas_y,
        xbin=xbin,
        z0=z0,
        z_scoring=z_scoring,
        z_nozzle_start=z_nozzle_start,
        z_nozzle_end=z_nozzle_end,
        ripple_filters=ripple_filters,
        deconvolution_verbose=True,
        covariance0_x=covariance0_x,
        covariance0_y=covariance0_y
    )

    Zout = results["xp"]["Zout_prop"]

    sigma_scatter_attr_withair = {}

    for attr in ("xp", "yp"):
        sigma_window = float(stats_angle[attr]["window_angle_variation_std"])

        sigma_nozzle = float(
            stats_angle[attr]["nozzle_angle_variation_std"]
            if not ripple_filters
            else stats_angle[attr]["nozzle_ripple_angle_variation_std"]
        )

        _, sigma_kicks = build_thin_scatterers(
            z_window=-1093.0,
            sigma_window=sigma_window,
        )

        sigma_scatter_attr_withair[attr] = sigma_kicks

    direct_methods_comparison_withair = pd.DataFrame({
        ("IN SPACE", "", "Scoring surfaces"): Zout,
        ("IN SPACE", "FROM INTEGRAL DATASET", "STD in x (mm)"): sigma_meas_x,
        ("IN SPACE", "FROM INTEGRAL DATASET", "STD in y (mm)"): sigma_meas_y,
        ("IN SPACE", "FROM SUM OF SQUARES", "STD in x (mm)"): results["xp"]["space_prop"],
        ("IN SPACE", "FROM SUM OF SQUARES", "STD in y (mm)"): results["yp"]["space_prop"],
        ("IN SPACE", "FROM CONVOLUTION", "STD in x (mm)"): results["xp"]["space_conv"],
        ("IN SPACE", "FROM CONVOLUTION", "STD in y (mm)"): results["yp"]["space_conv"],
        ("IN SPACE", "FROM STATE SPACE", "STD in x (mm)"): results["xp"]["space_ss"],
        ("IN SPACE", "FROM STATE SPACE", "STD in y (mm)"): results["yp"]["space_ss"],
    })
    direct_methods_comparison_withair.columns = pd.MultiIndex.from_tuples(
        direct_methods_comparison_withair.columns
    )


    inverse_methods_comparison_withair = pd.DataFrame({
        ("IN SPACE", "", "Scoring surfaces"): Zout,
        ("IN SPACE", "FROM DIFFERENCE OF SQUARES", "STD in x (mm)"): results["xp"]["space_dq"],
        ("IN SPACE", "FROM DIFFERENCE OF SQUARES", "STD in y (mm)"): results["yp"]["space_dq"],
        ("IN SPACE", "FROM DECONVOLUTION", "STD in x (mm)"): results["xp"]["space_deconv"],
        ("IN SPACE", "FROM DECONVOLUTION", "STD in y (mm)"): results["yp"]["space_deconv"],
        ("IN SPACE", "FROM INVERSE STATE SPACE", "STD in x (mm)"): results["xp"]["space_ss_inv"],
        ("IN SPACE", "FROM INVERSE STATE SPACE", "STD in y (mm)"): results["yp"]["space_ss_inv"],
    })
    inverse_methods_comparison_withair.columns = pd.MultiIndex.from_tuples(
        inverse_methods_comparison_withair.columns
    )
   
    print("\n" + "=" * 80)
    print("CHECK: VALUES SENT TO THE AIR INVERSE PLOT")
    print("=" * 80)

    print("Zout deconvolution x [mm]:")
    print(results["xp"]["Zout_deconv"])

    print("sigma from deconvolved PDFs, x [mm]:")
    print(results["xp"]["space_deconv"])

    print("sigma from deconvolved PDFs, y [mm]:")
    print(results["yp"]["space_deconv"])

    direct_methods_comparison_withair_angle = pd.DataFrame({
        ("IN ANGLE", "", "Scoring surfaces"): Zout,
        ("IN ANGLE", "FROM INTEGRAL DATASET", "STD in x' (mrad)"): sigma_meas_xp,
        ("IN ANGLE", "FROM INTEGRAL DATASET", "STD in y' (mrad)"): sigma_meas_yp,
        ("IN ANGLE", "FROM SUM OF SQUARES", "STD in x' (mrad)"): results["xp"]["angle_prop"],
        ("IN ANGLE", "FROM SUM OF SQUARES", "STD in y' (mrad)"): results["yp"]["angle_prop"],
        ("IN ANGLE", "FROM CONVOLUTION", "STD in x' (mrad)"): results["xp"]["angle_conv"],
        ("IN ANGLE", "FROM CONVOLUTION", "STD in y' (mrad)"): results["yp"]["angle_conv"],
    })
    direct_methods_comparison_withair_angle.columns = pd.MultiIndex.from_tuples(
        direct_methods_comparison_withair_angle.columns
    )

    if profile_pdf_store is not None:
        profile_pdf_store.update({
            "xgrid_mm": np.array(
                xbin,
                dtype=float,
                copy=True,
            ),
            "z_cm": (
                np.asarray(
                    results["xp"]["Zout_deconv"],
                    dtype=float,
                ) / 10.0
            ),
            "pdf_deconvolved": {
                "x": np.array(
                    results["xp"]["pdf_deconv"],
                    dtype=float,
                    copy=True,
                ),
                "y": np.array(
                    results["yp"]["pdf_deconv"],
                    dtype=float,
                    copy=True,
                ),
            },
        })

    return (
        direct_methods_comparison_withair,
        direct_methods_comparison_withair_angle,
        inverse_methods_comparison_withair,
        sigma_scatter_attr_withair,
    )

def run_analysis_with_air_small_components(
    positions_scoring_mm,
    sigma_air_permm_xp,
    sigma_air_permm_yp,
    stats_angle,
    sigma_scatter_attr_withair,
    sigma_0_space,
    sigma_0_angle,
    sigma_meas_xp,
    sigma_meas_yp,
    sigma_meas_x,
    sigma_meas_y,
    xbin,
    xpbin,
    z0,
    direct_methods_comparison_withair,
    direct_methods_comparison_withair_angle,
    ripple_filters=False,
    covariance0_x=None,
    covariance0_y=None
):

    """
    Run the analysis with air split into small components.

    Args:
        positions_scoring_mm: Scoring-surface positions [mm], in beam order.
        sigma_air_permm_xp: Standard deviation (units as in the name/context).
        sigma_air_permm_yp: Standard deviation (units as in the name/context).
        stats_angle: Dict of angular contributions from `compute_all_stats`.
        sigma_scatter_attr_withair: Standard deviation (units as in the name/context).
        sigma_0_space: Initial spatial sigma [mm].
        sigma_0_angle: Initial angular sigma [mrad].
        sigma_meas_xp: Standard deviation (units as in the name/context).
        sigma_meas_yp: Standard deviation (units as in the name/context).
        sigma_meas_x: Standard deviation (units as in the name/context).
        sigma_meas_y: Standard deviation (units as in the name/context).
        xbin: Uniform spatial grid [mm] used for PDFs, convolution and deconvolution.
        xpbin: Uniform angular grid [mrad].
        z0: Position [mm] of the source/reference plane.
        direct_methods_comparison_withair: See the function body; the default is shown below.
        direct_methods_comparison_withair_angle: See the function body; the default is shown below.
        ripple_filters: True if the ripple filters are in the beam line. Default: False.
        covariance0_x: Initial position-angle covariance in x [mm*mrad]; None for none. Default: None.
        covariance0_y: Initial position-angle covariance in y [mm*mrad]; None for none. Default: None.

    Returns:
        Tuple of direct/inverse comparison tables and totals.
    """
    del sigma_scatter_attr_withair
    del xpbin

    z_scoring = np.asarray(positions_scoring_mm, dtype=float)

    z_nozzle_start = -925.5 #mm
    z_nozzle_end = -705.5 #mm
    
    physical_air_segments = {
        "xp": build_air_segments(
            sigma_air_permm_xp,
            z_scoring,
        ),
        "yp": build_air_segments(
            sigma_air_permm_yp,
            z_scoring,
        ),
    }
    one_mm = run_one_distributed_air_model(
        stats_angle=stats_angle,
        physical_air_segments=physical_air_segments,
        air_dz=1.0,
        sigma0_space=sigma_0_space,
        sigma0_angle=sigma_0_angle,
        sigma_meas_xp=sigma_meas_xp,
        sigma_meas_yp=sigma_meas_yp,
        sigma_meas_x=sigma_meas_x,
        sigma_meas_y=sigma_meas_y,
        xbin=xbin,
        z0=z0,
        z_scoring=z_scoring,
        z_nozzle_start=z_nozzle_start,
        z_nozzle_end=z_nozzle_end,
        ripple_filters=ripple_filters,
        deconvolution_verbose=False,
        covariance0_x=covariance0_x,
        covariance0_y=covariance0_y
    )

    ten_mm = run_one_distributed_air_model(
        stats_angle=stats_angle,
        physical_air_segments=physical_air_segments,
        air_dz=10.0,
        sigma0_space=sigma_0_space,
        sigma0_angle=sigma_0_angle,
        sigma_meas_xp=sigma_meas_xp,
        sigma_meas_yp=sigma_meas_yp,
        sigma_meas_x=sigma_meas_x,
        sigma_meas_y=sigma_meas_y,
        xbin=xbin,
        z0=z0,
        z_scoring=z_scoring,
        z_nozzle_start=z_nozzle_start,
        z_nozzle_end=z_nozzle_end,
        ripple_filters=ripple_filters,
        deconvolution_verbose=False,
        covariance0_x=covariance0_x,
        covariance0_y=covariance0_y
    )

    Zout = one_mm["xp"]["Zout_prop"]

    direct_methods_comparison_withair_total = pd.DataFrame({
        ("IN SPACE", "", "Scoring surfaces"): Zout,
        ("IN SPACE", "FROM INTEGRAL DATASET", "STD in x (mm)"): sigma_meas_x,
        ("IN SPACE", "FROM INTEGRAL DATASET", "STD in y (mm)"): sigma_meas_y,

        ("IN SPACE", "FROM SUM OF SQUARES (1 mm)", "STD in x (mm)"): one_mm["xp"]["space_prop"],
        ("IN SPACE", "FROM SUM OF SQUARES (1 mm)", "STD in y (mm)"): one_mm["yp"]["space_prop"],
        ("IN SPACE", "FROM SUM OF SQUARES (10 mm)", "STD in x (mm)"): ten_mm["xp"]["space_prop"],
        ("IN SPACE", "FROM SUM OF SQUARES (10 mm)", "STD in y (mm)"): ten_mm["yp"]["space_prop"],

        ("IN SPACE", "FROM CONVOLUTION (1 mm)", "STD in x (mm)"): one_mm["xp"]["space_conv"],
        ("IN SPACE", "FROM CONVOLUTION (1 mm)", "STD in y (mm)"): one_mm["yp"]["space_conv"],
        ("IN SPACE", "FROM CONVOLUTION (10 mm)", "STD in x (mm)"): ten_mm["xp"]["space_conv"],
        ("IN SPACE", "FROM CONVOLUTION (10 mm)", "STD in y (mm)"): ten_mm["yp"]["space_conv"],

        ("IN SPACE", "FROM STATE SPACE (1 mm)", "STD in x (mm)"): one_mm["xp"]["space_ss"],
        ("IN SPACE", "FROM STATE SPACE (1 mm)", "STD in y (mm)"): one_mm["yp"]["space_ss"],
        ("IN SPACE", "FROM STATE SPACE (10 mm)", "STD in x (mm)"): ten_mm["xp"]["space_ss"],
        ("IN SPACE", "FROM STATE SPACE (10 mm)", "STD in y (mm)"): ten_mm["yp"]["space_ss"],
    })
    direct_methods_comparison_withair_total.columns = pd.MultiIndex.from_tuples(
        direct_methods_comparison_withair_total.columns
    )

    inverse_methods_comparison_withair_total = pd.DataFrame({
        ("IN SPACE", "", "Scoring surfaces"): Zout,

        ("IN SPACE", "FROM DIFFERENCE OF SQUARES (1 mm)", "STD in x (mm)"): one_mm["xp"]["space_dq"],
        ("IN SPACE", "FROM DIFFERENCE OF SQUARES (1 mm)", "STD in y (mm)"): one_mm["yp"]["space_dq"],
        ("IN SPACE", "FROM DIFFERENCE OF SQUARES (10 mm)", "STD in x (mm)"): ten_mm["xp"]["space_dq"],
        ("IN SPACE", "FROM DIFFERENCE OF SQUARES (10 mm)", "STD in y (mm)"): ten_mm["yp"]["space_dq"],

        ("IN SPACE", "FROM DECONVOLUTION (1 mm)", "STD in x (mm)"): one_mm["xp"]["space_deconv"],
        ("IN SPACE", "FROM DECONVOLUTION (1 mm)", "STD in y (mm)"): one_mm["yp"]["space_deconv"],
        ("IN SPACE", "FROM DECONVOLUTION (10 mm)", "STD in x (mm)"): ten_mm["xp"]["space_deconv"],
        ("IN SPACE", "FROM DECONVOLUTION (10 mm)", "STD in y (mm)"): ten_mm["yp"]["space_deconv"],

        ("IN SPACE", "FROM INVERSE STATE SPACE (1 mm)", "STD in x (mm)"): one_mm["xp"]["space_ss_inv"],
        ("IN SPACE", "FROM INVERSE STATE SPACE (1 mm)", "STD in y (mm)"): one_mm["yp"]["space_ss_inv"],
        ("IN SPACE", "FROM INVERSE STATE SPACE (10 mm)", "STD in x (mm)"): ten_mm["xp"]["space_ss_inv"],
        ("IN SPACE", "FROM INVERSE STATE SPACE (10 mm)", "STD in y (mm)"): ten_mm["yp"]["space_ss_inv"],
    })
    inverse_methods_comparison_withair_total.columns = pd.MultiIndex.from_tuples(
        inverse_methods_comparison_withair_total.columns
    )

    direct_methods_comparison_withair_angle_total = pd.DataFrame({
        ("IN ANGLE", "", "Scoring surfaces"): Zout,
        ("IN ANGLE", "FROM INTEGRAL DATASET", "STD in x' (mrad)"): sigma_meas_xp,
        ("IN ANGLE", "FROM INTEGRAL DATASET", "STD in y' (mrad)"): sigma_meas_yp,

        ("IN ANGLE", "FROM SUM OF SQUARES (1 mm)", "STD in x' (mrad)"): one_mm["xp"]["angle_prop"],
        ("IN ANGLE", "FROM SUM OF SQUARES (1 mm)", "STD in y' (mrad)"): one_mm["yp"]["angle_prop"],
        ("IN ANGLE", "FROM SUM OF SQUARES (10 mm)", "STD in x' (mrad)"): ten_mm["xp"]["angle_prop"],
        ("IN ANGLE", "FROM SUM OF SQUARES (10 mm)", "STD in y' (mrad)"): ten_mm["yp"]["angle_prop"],

        ("IN ANGLE", "FROM CONVOLUTION (1 mm)", "STD in x' (mrad)"): one_mm["xp"]["angle_conv"],
        ("IN ANGLE", "FROM CONVOLUTION (1 mm)", "STD in y' (mrad)"): one_mm["yp"]["angle_conv"],
        ("IN ANGLE", "FROM CONVOLUTION (10 mm)", "STD in x' (mrad)"): ten_mm["xp"]["angle_conv"],
        ("IN ANGLE", "FROM CONVOLUTION (10 mm)", "STD in y' (mrad)"): ten_mm["yp"]["angle_conv"],
    })
    direct_methods_comparison_withair_angle_total.columns = pd.MultiIndex.from_tuples(
        direct_methods_comparison_withair_angle_total.columns
    )

    unique_conv_x = direct_methods_comparison_withair[
        ("IN SPACE", "FROM CONVOLUTION", "STD in x (mm)")
    ]

    unique_conv_y = direct_methods_comparison_withair[
        ("IN SPACE", "FROM CONVOLUTION", "STD in y (mm)")
    ]

    comparison_convolution = pd.DataFrame({
        "Scoring surfaces": Zout,
        "Measured in x": sigma_meas_x,
        "Measured in y": sigma_meas_y,
        "1 mm in x": one_mm["xp"]["space_conv"],
        "1 mm in y": one_mm["yp"]["space_conv"],
        "10 mm in x": ten_mm["xp"]["space_conv"],
        "10 mm in y": ten_mm["yp"]["space_conv"],
        "Unique block in x": unique_conv_x.to_numpy(),
        "Unique block in y": unique_conv_y.to_numpy(),
    })

    return (
        direct_methods_comparison_withair_total,
        direct_methods_comparison_withair_angle_total,
        inverse_methods_comparison_withair_total,
        comparison_convolution,
    )

def make_global_analysis_grid(
    dataframes,
    columns,
    n_points=4097,
    low_percentile=0.05,
    high_percentile=99.95,
    padding_fraction=0.30,
    minimum_half_width=1.0,
    min_points_per_sigma=10,
    verbose=True,
):
    """
    Create a uniform global grid for convolution/deconvolution from robust percentiles of several DataFrames; extreme outliers do not stretch the grid.

    Args:
        dataframes: See the function body; the default is shown below.
        columns: See the function body; the default is shown below.
        n_points: Number of points of the returned fit curve. Default: 4097.
        low_percentile: See the function body; the default is shown below. Default: 0.05.
        high_percentile: See the function body; the default is shown below. Default: 99.95.
        padding_fraction: See the function body; the default is shown below. Default: 0.3.
        minimum_half_width: See the function body; the default is shown below. Default: 1.0.
        min_points_per_sigma: See the function body; the default is shown below. Default: 10.
        verbose: Print diagnostics if True. Default: True.

    Returns:
        1D grid array.
    """
    if isinstance(columns, str):
        columns = [columns]

    columns = list(columns)

    if not columns:
        raise ValueError("columns cannot be empty.")

    if int(n_points) < 3:
        raise ValueError("n_points must be at least 3.")

    values_list = []

    for dataframe in dataframes:
        if dataframe is None:
            continue

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                "All entries in dataframes must be pandas DataFrames or None."
            )

        for column in columns:
            if column not in dataframe.columns:
                print(
                    f"WARNING: column {column!r} is absent; "
                    f"available columns: {list(dataframe.columns)}"
                )
                continue

            values = pd.to_numeric(
                dataframe[column],
                errors="coerce"
            ).to_numpy(dtype=float)

            values = values[np.isfinite(values)]

            if values.size > 0:
                values_list.append(values)

    if not values_list:
        raise ValueError(
            f"No finite values were found for columns {columns!r}."
        )

    all_values = np.concatenate(values_list)

    data_min = float(np.min(all_values))
    data_max = float(np.max(all_values))

    robust_min = float(
        np.percentile(all_values, low_percentile)
    )

    robust_max = float(
        np.percentile(all_values, high_percentile)
    )

    robust_width = robust_max - robust_min

    if not np.isfinite(robust_width) or robust_width <= 0.0:
        center = float(np.median(all_values))

        half_width = max(
            float(minimum_half_width),
            0.05 * abs(center),
            1.0e-6,
        )

        robust_min = center - half_width
        robust_max = center + half_width
        robust_width = robust_max - robust_min

    padding = max(
        float(padding_fraction) * robust_width,
        0.5 * float(minimum_half_width),
        1.0e-6,
    )

    grid_min = robust_min - padding
    grid_max = robust_max + padding

    if grid_max <= grid_min:
        center = 0.5 * (robust_min + robust_max)

        half_width = max(
            float(minimum_half_width),
            0.5 * robust_width,
            1.0e-6,
        )

        grid_min = center - half_width
        grid_max = center + half_width

    grid = np.linspace(
        grid_min,
        grid_max,
        int(n_points),
        dtype=float,
    )

    dx = float(grid[1] - grid[0])

    n_outside = int(
        np.count_nonzero(
            (all_values < grid_min) |
            (all_values > grid_max)
        )
    )

    fraction_outside = n_outside / all_values.size

    robust_sigma = float(
        np.std(
            all_values[
                (all_values >= robust_min) &
                (all_values <= robust_max)
            ]
        )
    )

    if verbose:
        print("\n--- Global convolution/deconvolution grid ---")
        print(f"Columns:                   {columns}")
        print(f"Absolute data range:       [{data_min:.6f}, {data_max:.6f}]")
        print(
            f"Robust percentile range:   "
            f"[{robust_min:.6f}, {robust_max:.6f}]"
        )
        print(f"Final numerical range:     [{grid_min:.6f}, {grid_max:.6f}]")
        print(f"Full width:                {grid_max - grid_min:.6f}")
        print(f"N points:                  {grid.size}")
        print(f"dx:                        {dx:.8f}")
        print(f"Values outside grid:       {n_outside}/{all_values.size}")
        print(f"Outside fraction:          {100.0 * fraction_outside:.6f}%")
        print(f"Approx. robust sigma:      {robust_sigma:.6f}")
        print(
            f"Approx. sigma/dx:          "
            f"{robust_sigma / max(dx, 1.0e-30):.2f}"
        )

    return grid


def refine_uniform_grid(grid, maximum_step):
    """
    Refine a uniform grid keeping its ends until the step is below `maximum_step`; always returns an odd number of points.

    Args:
        grid: See the function body; the default is shown below.
        maximum_step: See the function body; the default is shown below.

    Returns:
        Refined grid.
    """
    grid = np.asarray(grid, dtype=float)
    maximum_step = float(maximum_step)

    if (
        grid.ndim != 1
        or grid.size < 3
        or not np.all(np.isfinite(grid))
        or np.any(np.diff(grid) <= 0.0)
    ):
        raise ValueError(
            "grid deve essere un array finito e crescente."
        )

    if not np.isfinite(maximum_step) or maximum_step <= 0.0:
        raise ValueError("maximum_step deve essere positivo.")

    width = float(grid[-1] - grid[0])

    n_intervals = max(
        grid.size - 1,
        int(np.ceil(width / maximum_step)),
    )

    # Numero pari di intervalli -> numero dispari di punti.
    if n_intervals % 2 != 0:
        n_intervals += 1

    refined_grid = np.linspace(
        grid[0],
        grid[-1],
        n_intervals + 1,
    )

    print("\n--- RAFFINAMENTO GRIGLIA ---")
    print(
        f"Range mantenuto = "
        f"[{refined_grid[0]:.6f}, {refined_grid[-1]:.6f}]"
    )
    print(f"Punti precedenti = {grid.size}")
    print(f"Punti nuovi = {refined_grid.size}")
    print(
        f"Passo precedente = "
        f"{np.mean(np.diff(grid)):.10f}"
    )
    print(
        f"Passo nuovo = "
        f"{np.mean(np.diff(refined_grid)):.10f}"
    )

    return refined_grid

def run_air_methods_simulations(
    z_kicks,
    sigma_kicks_angle,
    distributed_segments,
    sigma0_space,
    sigma0_angle,
    sigma_meas_angle,
    sigma_meas_space,
    xbin,
    z0,
    positions_scoring_mm,
    deconvolution_verbose=False,
    covariance_measured=None,
):
    """
    Run direct and inverse propagation methods for the matched-beam simulations.

    Args:
        z_kicks: Position along the beam line.
        sigma_kicks_angle: Standard deviation (units as in the name/context).
        distributed_segments: See the function body; the default is shown below.
        sigma0_space: Initial spatial sigma [mm].
        sigma0_angle: Initial angular sigma [mrad].
        sigma_meas_angle: Measured angular sigmas [mrad] (source + surfaces).
        sigma_meas_space: Measured spatial sigmas [mm] (source + surfaces).
        xbin: Uniform spatial grid [mm] used for PDFs, convolution and deconvolution.
        z0: Position [mm] of the source/reference plane.
        positions_scoring_mm: Scoring-surface positions [mm], in beam order.
        deconvolution_verbose: Print deconvolution diagnostics if True. Default: False.
        covariance_measured: See the function body; the default is shown below. Default: None.

    Returns:
        Dict of results.
    """
    z_kicks = np.asarray(z_kicks, dtype=float)
    sigma_kicks_angle = np.asarray(sigma_kicks_angle, dtype=float)
    sigma_meas_angle = np.asarray(sigma_meas_angle, dtype=float)
    sigma_meas_space = np.asarray(sigma_meas_space, dtype=float)
    positions_scoring_mm = np.asarray(positions_scoring_mm, dtype=float)

    if z_kicks.shape != sigma_kicks_angle.shape:
        raise ValueError("z_kicks and sigma_kicks_angle must have the same shape.")
    if sigma_meas_space.size != positions_scoring_mm.size + 1:
        raise ValueError("sigma_meas_space must contain source plus scoring surfaces.")
    if sigma_meas_angle.size != positions_scoring_mm.size + 1:
        raise ValueError("sigma_meas_angle must contain source plus scoring surfaces.")
    

    if covariance_measured is None:
        raise ValueError(
            "Manca covariance_measured: deve contenere "
            "la covarianza a z0 e alle superfici di scoring."
        )

    covariance_measured = np.asarray(
        covariance_measured,
        dtype=float,
    )

    expected_shape = (positions_scoring_mm.size + 1,)

    if covariance_measured.shape != expected_shape:
        raise ValueError(
            "covariance_measured ha una dimensione errata."
        )

    if not np.all(np.isfinite(covariance_measured)):
        raise ValueError(
            "covariance_measured contiene valori non finiti."
        )
    

    Zout_prop, space_prop, angle_prop = sumQuadProp_with_air(z_kicks, sigma_kicks_angle, sigma0_space, sigma0_angle, z0, positions_scoring_mm, air_segments=distributed_segments, covariance0= float(covariance_measured[0]))
    Zout_conv, angle_conv, pdf_conv = ConvFinal_with_air(z_kicks, sigma_kicks_angle, sigma0_space, sigma0_angle, z0, positions_scoring_mm, xbin, air_segments=distributed_segments,covariance0= float(covariance_measured[0]) )
    Zout_ss, space_ss, angle_ss, covariance_ss = state_space_propagation_with_air(z_kicks, sigma_kicks_angle, sigma0_space, sigma0_angle, z0, positions_scoring_mm, air_segments=distributed_segments, covariance0=float(covariance_measured[0]))
    Zout_dq, space_dq, angle_dq = diffQuad_prop_with_air(z_kicks, sigma_kicks_angle, z0, positions_scoring_mm, sigma_meas_angle, sigma_meas_space, air_segments=distributed_segments)
    (
        Zout_ss_inv,
        space_ss_inv,
        angle_ss_inv,
        covariance_ss_inv,
    ) = state_space_diffquad_prop_with_air(
        z_scatt=z_kicks,
        sigma_scatt_angle=sigma_kicks_angle,
        z0=z0,
        z_scorings=positions_scoring_mm,
        sigmas_angle_measured=sigma_meas_angle,
        sigmas_space_measured=sigma_meas_space,
        covariance_measured=covariance_measured,
        air_segments=distributed_segments,
    )
    (
        Zout_deconv,
        angle_deconv,
        pdf_deconv,
        deconvolution_diagnostics,
    ) = deconvolutionFinal_with_air(
        z_scatt=z_kicks,
        sigma_scatt_angle=sigma_kicks_angle,
        pdf_meas_space=build_measured_space_pdfs(
            xbin,
            sigma_meas_space,
        ),
        sigma_meas_space=sigma_meas_space,
        sigma_meas_angle=sigma_meas_angle,
        z0=z0,
        z_scorings=positions_scoring_mm,
        xbin=xbin,
        air_segments=distributed_segments,
        lambd=None,
        lambda_min=1.0e-8,
        lambda_max=1.0e8,
        roughness_weight=0.0,
        sigma_method="fit",
        fit_window=None,
        verbose=deconvolution_verbose,
    )

    space_conv = np.asarray([measure_sigma(xbin, pdf, method="fit", fit_window=None) for pdf in pdf_conv], dtype=float)
    space_deconv = np.asarray([measure_sigma(xbin, pdf, method="fit", fit_window=None) for pdf in pdf_deconv], dtype=float)
    space_conv[0] = float(sigma0_space)
    space_deconv[0] = float(sigma_meas_space[0])

    return {
        "Zout": Zout_prop,
        "space_prop": space_prop,
        "angle_prop": angle_prop,
        "space_conv": space_conv,
        "angle_conv": angle_conv,
        "pdf_conv": pdf_conv,
        "space_ss": space_ss,
        "angle_ss": angle_ss,
        "covariance_ss": covariance_ss,
        "space_dq": space_dq,
        "angle_dq": angle_dq,
        "space_deconv": space_deconv,
        "angle_deconv": angle_deconv,
        "pdf_deconv": pdf_deconv,
        "space_ss_inv": space_ss_inv,
        "angle_ss_inv": angle_ss_inv,
        "covariance_ss_inv": covariance_ss_inv,
        "Zout_conv": Zout_conv,
        "Zout_dq": Zout_dq,
        "Zout_deconv": Zout_deconv,
        "Zout_ss": Zout_ss,
        "Zout_ss_inv": Zout_ss_inv,
    }


def run_analysis_simulations(
    results_filtered,
    xbin,
    xpbin,
    z0,
    sigma_0_angle,
    sigma_0_space_x,
    sigma_0_space_y,
    sigma_0_theta,
    positions_scoring_mm,
    scatterer_models,
    deconvolution_verbose=False,
    covariance_measured_x=None,
    covariance_measured_y=None,
    sigma_0_angle_x=None,
    sigma_0_angle_y=None,
):
    """
    Run the scatterer-model analysis for the matched-beam simulations.

    Args:
        results_filtered: List of per-surface result dicts of the filtered data.
        xbin: Uniform spatial grid [mm] used for PDFs, convolution and deconvolution.
        xpbin: Uniform angular grid [mrad].
        z0: Position [mm] of the source/reference plane.
        sigma_0_angle: Initial angular sigma [mrad].
        sigma_0_space_x: Standard deviation (units as in the name/context).
        sigma_0_space_y: Standard deviation (units as in the name/context).
        sigma_0_theta: Standard deviation (units as in the name/context).
        positions_scoring_mm: Scoring-surface positions [mm], in beam order.
        scatterer_models: See the function body; the default is shown below.
        deconvolution_verbose: Print deconvolution diagnostics if True. Default: False.
        covariance_measured_x: See the function body; the default is shown below. Default: None.
        covariance_measured_y: See the function body; the default is shown below. Default: None.
        sigma_0_angle_x: Standard deviation (units as in the name/context). Default: None.
        sigma_0_angle_y: Standard deviation (units as in the name/context). Default: None.

    Returns:
        Tuple of comparison tables and measured sigmas.
    """
    positions_scoring_mm = np.asarray(positions_scoring_mm, dtype=float)
    sigma_0_angle_x = float(
        sigma_0_angle if sigma_0_angle_x is None else sigma_0_angle_x
    )
    sigma_0_angle_y = float(
        sigma_0_angle if sigma_0_angle_y is None else sigma_0_angle_y
    )
    if not np.all(np.isfinite([sigma_0_angle_x, sigma_0_angle_y])):
        raise ValueError("Initial angular sigmas must be finite.")
    if sigma_0_angle_x < 0.0 or sigma_0_angle_y < 0.0:
        raise ValueError("Initial angular sigmas must be non-negative.")
    initial_angle_by_plane = {"xp": sigma_0_angle_x, "yp": sigma_0_angle_y}

    sigma_meas_xp = np.insert(np.asarray([row["sigma_xp"] for row in results_filtered], dtype=float), 0, sigma_0_angle_x)
    sigma_meas_yp = np.insert(np.asarray([row["sigma_yp"] for row in results_filtered], dtype=float), 0, sigma_0_angle_y)
    sigma_meas_x = np.insert(np.asarray([row["sigma_x"] for row in results_filtered], dtype=float), 0, sigma_0_space_x)
    sigma_meas_y = np.insert(np.asarray([row["sigma_y"] for row in results_filtered], dtype=float), 0, sigma_0_space_y)
    sigma_meas_theta = np.insert(np.asarray([row["sigma_theta"] for row in results_filtered], dtype=float), 0, sigma_0_theta)
    expected_n = positions_scoring_mm.size + 1
    if any(values.size != expected_n for values in (sigma_meas_xp, sigma_meas_yp, sigma_meas_x, sigma_meas_y)):
        raise ValueError("Measured sigma arrays and scoring positions have incompatible sizes.")

    methods = {}
    plane_inputs = {
        "xp": (
            sigma_meas_xp,
            sigma_meas_x,
            sigma_0_space_x,
        ),
        "yp": (
            sigma_meas_yp,
            sigma_meas_y,
            sigma_0_space_y,
        ),
    }



    if (
        covariance_measured_x is None
        or covariance_measured_y is None
    ):
        raise ValueError(
            "Mancano gli array delle covarianze misurate "
            "nei piani x-x' e y-y'."
        )

    covariance_measured_x = np.asarray(
        covariance_measured_x,
        dtype=float,
    )

    covariance_measured_y = np.asarray(
        covariance_measured_y,
        dtype=float,
    )

    expected_shape = (len(positions_scoring_mm) + 1,)

    if (
        covariance_measured_x.shape != expected_shape
        or covariance_measured_y.shape != expected_shape
    ):
        raise ValueError(
            "Ogni array di covarianza deve contenere "
            "il valore iniziale a z0 e un valore "
            "per ogni superficie di scoring."
        )

    for plane in ("xp", "yp"):
        model = scatterer_models[plane]

        print(f"\nSCATTERER CONFIGURATION — {plane}")
        print("Selected components:", model["selected_components"])
        print("Point-like z [mm]:", model["z_scatt"])
        print(
            "Point-like sigma [mrad]:",
            model["sigma_scatt_angle"],
        )
        print(
            "Distributed segments:",
            model["distributed_segments"],
        )

        (
            sigma_angle,
            sigma_space,
            sigma_source_space,
        ) = plane_inputs[plane]

        # AGGIUNTA: seleziona la covarianza del piano corrente.
        covariance_measured = (
            covariance_measured_x
            if plane == "xp"
            else covariance_measured_y
        )

        methods[plane] = run_air_methods_simulations(
            z_kicks=model["z_scatt"],
            sigma_kicks_angle=model["sigma_scatt_angle"],
            distributed_segments=model["distributed_segments"],
            sigma0_space=sigma_source_space,
            sigma0_angle=initial_angle_by_plane[plane],
            sigma_meas_angle=sigma_angle,
            sigma_meas_space=sigma_space,
            xbin=xbin,
            z0=z0,
            positions_scoring_mm=positions_scoring_mm,
            deconvolution_verbose=deconvolution_verbose,

            # AGGIUNTA: passa l'array alla funzione successiva.
            covariance_measured=covariance_measured,
        )
    labels = [f"{z0 / 10.0:.1f} cm", *[f"{z / 10.0:.1f} cm" for z in positions_scoring_mm]]
    scatterers_comparison = pd.concat([scatterer_models["xp"]["selected_table"], scatterer_models["yp"]["selected_table"]], ignore_index=True).drop_duplicates()

    direct_methods_comparison = pd.DataFrame({
        ("", "Scoring surfaces"): labels,
        ("FROM INTEGRAL DATASET", "STD in x (mm)"): sigma_meas_x,
        ("FROM INTEGRAL DATASET", "STD in y (mm)"): sigma_meas_y,
        ("FROM SUM OF SQUARES", "STD in x (mm)"): methods["xp"]["space_prop"],
        ("FROM SUM OF SQUARES", "STD in y (mm)"): methods["yp"]["space_prop"],
        ("FROM CONVOLUTION", "STD in x (mm)"): methods["xp"]["space_conv"],
        ("FROM CONVOLUTION", "STD in y (mm)"): methods["yp"]["space_conv"],
        ("FROM STATE SPACE", "STD in x (mm)"): methods["xp"]["space_ss"],
        ("FROM STATE SPACE", "STD in y (mm)"): methods["yp"]["space_ss"],
    })
    direct_methods_comparison.columns = pd.MultiIndex.from_tuples(direct_methods_comparison.columns)

    inverse_methods_comparison = pd.DataFrame({
        ("", "Scoring surfaces"): labels,
        ("FROM INTEGRAL DATASET", "STD in x (mm)"): sigma_meas_x,
        ("FROM INTEGRAL DATASET", "STD in y (mm)"): sigma_meas_y,
        ("FROM DIFFERENCE OF SQUARES", "STD in x (mm)"): methods["xp"]["space_dq"],
        ("FROM DIFFERENCE OF SQUARES", "STD in y (mm)"): methods["yp"]["space_dq"],
        ("FROM DECONVOLUTION", "STD in x (mm)"): methods["xp"]["space_deconv"],
        ("FROM DECONVOLUTION", "STD in y (mm)"): methods["yp"]["space_deconv"],
        ("FROM STATE SPACE", "STD in x (mm)"): methods["xp"]["space_ss_inv"],
        ("FROM STATE SPACE", "STD in y (mm)"): methods["yp"]["space_ss_inv"],
    })
    inverse_methods_comparison.columns = pd.MultiIndex.from_tuples(inverse_methods_comparison.columns)

    return scatterers_comparison, direct_methods_comparison, inverse_methods_comparison, sigma_meas_xp, sigma_meas_yp, sigma_meas_x, sigma_meas_y, sigma_meas_theta

def as_float_vector(name, values):
    """
    Convert to a non-empty 1D finite float array.

    Args:
        name: Name used in error messages.
        values: Input values.

    Returns:
        Array.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} contains non-finite values.")
    return values


def validate_geometry_plot_inputs(z_results_mm, **series):
    """
    Check that all sigma series have the same length as z_results_mm.

    Args:
        z_results_mm: Value in mm.
        **series: See the function body; the default is shown below.

    Returns:
        z_results_mm array.
    """
    z_results_mm = as_float_vector("z_results_mm", z_results_mm)

    for name, values in series.items():
        values = as_float_vector(name, values)
        if values.shape != z_results_mm.shape:
            raise ValueError(
                f"{name} has shape {values.shape}; "
                f"expected {z_results_mm.shape}."
            )

    return z_results_mm


def twiss_drift_sigma(
    z_mm,
    alpha_ref,
    beta_ref,
    emittance,
    z_ref_mm,
):
    """
    Spatial sigma along a drift from reference Twiss parameters.

    Args:
        z_mm: Value in mm.
        alpha_ref: See the function body; the default is shown below.
        beta_ref: See the function body; the default is shown below.
        emittance: See the function body; the default is shown below.
        z_ref_mm: Value in mm.

    Returns:
        Sigma [mm] array.
    """
    z_mm = as_float_vector("z_mm", z_mm)
    alpha_ref = float(alpha_ref)
    beta_ref = float(beta_ref)
    emittance = float(emittance)
    z_ref_mm = float(z_ref_mm)

    if not np.isfinite(alpha_ref):
        raise ValueError("alpha_ref must be finite.")
    if not np.isfinite(beta_ref) or beta_ref <= 0.0:
        raise ValueError("beta_ref must be positive and finite.")
    if not np.isfinite(emittance) or emittance <= 0.0:
        raise ValueError("emittance must be positive and finite.")

    gamma_ref = (1.0 + alpha_ref**2) / beta_ref
    drift_length = (z_mm - z_ref_mm) * 1e-3
    beta_z = beta_ref - 2.0 * alpha_ref * drift_length + gamma_ref * drift_length**2

    if np.any(beta_z <= 0.0):
        raise ValueError("Twiss drift generated non-positive beta values.")

    return np.sqrt(emittance * beta_z)


def scenario_label_for_plot(selected_scatterers=None, ripple_filters=False):
    """
    Readable label from a Streamlit selection list or dict.

    Args:
        selected_scatterers: See the function body; the default is shown below. Default: None.
        ripple_filters: True if the ripple filters are in the beam line. Default: False.

    Returns:
        String.
    """
    if selected_scatterers is None:
        selected = []
    elif isinstance(selected_scatterers, dict):
        selected = [key for key, enabled in selected_scatterers.items() if enabled]
    else:
        selected = list(selected_scatterers)

    labels = {
        "vacuum_window": "vacuum window",
        "nozzle": "nozzle",
        "air": "air",
        "ripple_filters": "ripple filters",
    }

    if ripple_filters and "ripple_filters" not in selected:
        selected.append("ripple_filters")

    readable = [labels.get(str(item), str(item)) for item in selected]
    return " + ".join(readable) if readable else "no scatterers"


def plot_inverse_beam_geometry(
    z_results_mm,
    sigma_sim_x,
    sigma_sim_y,
    sigma_diffquad_x,
    sigma_diffquad_y,
    sigma_statespace_x,
    sigma_statespace_y,
    sigma_deconvolution_x,
    sigma_deconvolution_y,
    alpha_x_ref,
    beta_x_ref,
    emittance_x_ref,
    alpha_y_ref,
    beta_y_ref,
    emittance_y_ref,
    z_ref_mm=-6000.0,
    z_min_mm=-1200.0,
    z_max_mm=1200.0,
    n_theory=241,
    selected_scatterers=None,
    ripple_filters=False,
    simulation_label="Simulation",
    figsize=(16, 6),
):
    """
    Plot simulation, theoretical Twiss drift and three inverse reconstructions of the beam geometry.

    Args:
        z_results_mm: Value in mm.
        sigma_sim_x: Standard deviation (units as in the name/context).
        sigma_sim_y: Standard deviation (units as in the name/context).
        sigma_diffquad_x: Standard deviation (units as in the name/context).
        sigma_diffquad_y: Standard deviation (units as in the name/context).
        sigma_statespace_x: Standard deviation (units as in the name/context).
        sigma_statespace_y: Standard deviation (units as in the name/context).
        sigma_deconvolution_x: Standard deviation (units as in the name/context).
        sigma_deconvolution_y: Standard deviation (units as in the name/context).
        alpha_x_ref: See the function body; the default is shown below.
        beta_x_ref: See the function body; the default is shown below.
        emittance_x_ref: See the function body; the default is shown below.
        alpha_y_ref: See the function body; the default is shown below.
        beta_y_ref: See the function body; the default is shown below.
        emittance_y_ref: See the function body; the default is shown below.
        z_ref_mm: Value in mm. Default: -6000.0.
        z_min_mm: Value in mm. Default: -1200.0.
        z_max_mm: Value in mm. Default: 1200.0.
        n_theory: See the function body; the default is shown below. Default: 241.
        selected_scatterers: See the function body; the default is shown below. Default: None.
        ripple_filters: True if the ripple filters are in the beam line. Default: False.
        simulation_label: See the function body; the default is shown below. Default: 'Simulation'.
        figsize: Figure size (width, height) in inches. Default: (16, 6).

    Returns:
        Matplotlib Figure.
    """
    z_results_mm = validate_geometry_plot_inputs(
        z_results_mm,
        sigma_sim_x=sigma_sim_x,
        sigma_sim_y=sigma_sim_y,
        sigma_diffquad_x=sigma_diffquad_x,
        sigma_diffquad_y=sigma_diffquad_y,
        sigma_statespace_x=sigma_statespace_x,
        sigma_statespace_y=sigma_statespace_y,
        sigma_deconvolution_x=sigma_deconvolution_x,
        sigma_deconvolution_y=sigma_deconvolution_y,
    )

    z_min_mm = float(z_min_mm)
    z_max_mm = float(z_max_mm)
    z_ref_mm = float(z_ref_mm)
    n_theory = int(n_theory)

    if z_max_mm <= z_min_mm:
        raise ValueError("z_max_mm must be greater than z_min_mm.")
    if n_theory < 2:
        raise ValueError("n_theory must be at least 2.")

    sigma_sim_x = np.asarray(sigma_sim_x, dtype=float)
    sigma_sim_y = np.asarray(sigma_sim_y, dtype=float)
    sigma_diffquad_x = np.asarray(sigma_diffquad_x, dtype=float)
    sigma_diffquad_y = np.asarray(sigma_diffquad_y, dtype=float)
    sigma_statespace_x = np.asarray(sigma_statespace_x, dtype=float)
    sigma_statespace_y = np.asarray(sigma_statespace_y, dtype=float)
    sigma_deconvolution_x = np.asarray(sigma_deconvolution_x, dtype=float)
    sigma_deconvolution_y = np.asarray(sigma_deconvolution_y, dtype=float)

    z_theory_mm = np.linspace(z_min_mm, z_max_mm, n_theory)

    sigma_theory_x = twiss_drift_sigma(
        z_theory_mm,
        alpha_ref=alpha_x_ref,
        beta_ref=beta_x_ref,
        emittance=emittance_x_ref,
        z_ref_mm=z_ref_mm,
    )

    sigma_theory_y = twiss_drift_sigma(
        z_theory_mm,
        alpha_ref=alpha_y_ref,
        beta_ref=beta_y_ref,
        emittance=emittance_y_ref,
        z_ref_mm=z_ref_mm,
    )

    order = np.argsort(z_results_mm)
    z_plot = z_results_mm[order]
    scenario = scenario_label_for_plot(
        selected_scatterers=selected_scatterers,
        ripple_filters=ripple_filters,
    )

    fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True)
    fig.suptitle(
        "Beam geometry reconstruction"
        f" — scatterers: {scenario}",
        fontsize=22,
        fontweight="bold"
    )

    plot_data = [
        (
            axes[0],
            "x",
            sigma_sim_x,
            sigma_theory_x,
            sigma_diffquad_x,
            sigma_statespace_x,
            sigma_deconvolution_x,
        ),
        (
            axes[1],
            "y",
            sigma_sim_y,
            sigma_theory_y,
            sigma_diffquad_y,
            sigma_statespace_y,
            sigma_deconvolution_y,
        ),
    ]

    for ax, plane, sigma_sim, sigma_theory, sigma_dq, sigma_ss, sigma_dec in plot_data:
        ax.plot(
            z_theory_mm,
            sigma_theory,
            color="tab:blue",
            lw=2.5,
            ls="--",
            label="Theoretical Twiss drift",
            zorder=1,
        )
        ax.plot(
            z_plot,
            sigma_sim[order],
            color="black",
            marker="o",
            ms=5,
            lw=1.8,
            label=simulation_label,
            zorder=5,
        )
        ax.plot(
            z_plot,
            sigma_dq[order],
            color="tab:red",
            marker="s",
            ms=5,
            lw=1.8,
            label="Inverse difference of squares",
            zorder=4,
        )
        ax.plot(
            z_plot,
            sigma_ss[order],
            color="tab:orange",
            marker="D",
            ms=5,
            lw=1.8,
            label="Inverse state space",
            zorder=3,
        )
        ax.plot(
            z_plot,
            sigma_dec[order],
            color="tab:green",
            marker="^",
            ms=5,
            lw=1.8,
            label="Wiener deconvolution",
            zorder=2,
        )
        ax.axvline(
            z_ref_mm,
            color="0.45",
            lw=1.1,
            ls=":",
            label=f"Twiss reference: {z_ref_mm:.0f} mm",
        )
        ax.set_title(rf"$\sigma_{plane}$ in space", fontsize=22, fontweight="bold")
        ax.set_xlabel("z [mm]", fontsize=16, fontweight="bold")
        ax.set_ylabel(rf"$\sigma_{plane}$ [mm]", fontsize=16, fontweight="bold")
        ax.set_xlim(-1000, 1000)
        ax.grid(alpha=0.30)
        ax.legend(fontsize=16)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    return fig

def get_beam_preset(particle_type, energy_level):
    """
    Return a copy of the calibrated beam preset (kinetic energy and scattering sigmas of window, nozzle and air) for a species and an energy level, after checking that it is complete.

    Args:
        particle_type: 'carbon ion' or 'proton'.
        energy_level: 'minimum' or 'maximum'.

    Returns:
        Dict with `case` (e.g. 'C270'), `kinetic_energy` [MeV, total per particle], and the pairs [sigma_xp, sigma_yp] [mrad] `sigma_window`, `sigma_nozzle`, `sigma_air_before`, `sigma_air_after`. Raises ValueError for an unknown species/level or an incomplete preset.
    """
    try:
        preset = copy.deepcopy(BEAM_PRESETS[particle_type][energy_level])
    except KeyError as exc:
        raise ValueError("Use particle_type='carbon ion'/'proton' and energy_level='minimum'/'maximum'.") from exc
    missing = []
    try:
        value = float(preset["kinetic_energy"])
        if not math.isfinite(value) or value <= 0:
            raise ValueError()
    except (TypeError, ValueError):
        missing.append("kinetic_energy (total MeV per particle)")
    for key in ("sigma_window", "sigma_nozzle", "sigma_air_before", "sigma_air_after"):
        pair = preset.get(key)
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            missing.append(key + " [sigma_xp, sigma_yp]")
            continue
        try:
            if any(not math.isfinite(float(x)) or float(x) < 0 for x in pair):
                raise ValueError()
        except (TypeError, ValueError):
            missing.append(key + " [sigma_xp, sigma_yp]")
    if missing:
        raise ValueError(f"Preset {preset['case']} incomplete: " + "; ".join(missing))
    preset["kinetic_energy"] = float(preset["kinetic_energy"])
    return preset


def default_scatterer_table(
    particle_type, energy_level, *,
    z_window_mm=-1093.0, z_nozzle_start_mm=-925.5,
    z_nozzle_end_mm=-705.5, z_last_mm=1000.0,
):
    """
    Default scatterer table of a beam preset: vacuum window (point), nozzle (distributed total) and the air before and after the nozzle (distributed rate), with the sigmas of the preset.

    Args:
        particle_type: 'carbon ion' or 'proton'.
        energy_level: 'minimum' or 'maximum'.
        z_window_mm: Position of the vacuum window [mm]. Default: -1093.0.
        z_nozzle_start_mm: Start of the nozzle [mm]. Default: -925.5.
        z_nozzle_end_mm: End of the nozzle [mm]. Default: -705.5.
        z_last_mm: Final position of the last air layer [mm]. Default: 1000.0.

    Returns:
        DataFrame with the columns of `SCATTERER_COLUMNS`. Raises ValueError if the geometry is not increasing or not finite.
    """
    preset = get_beam_preset(particle_type, energy_level)
    coordinates = [z_window_mm, z_nozzle_start_mm, z_nozzle_end_mm, z_last_mm]
    if not all(math.isfinite(float(x)) for x in coordinates):
        raise ValueError("Geometry coordinates must be finite.")
    if not z_window_mm < z_nozzle_start_mm < z_nozzle_end_mm < z_last_mm:
        raise ValueError("Default geometry requires window < nozzle start < nozzle end < final position.")
    rows = [
        dict(component="vacuum_window", name="vacuum_window", kind="point",
             z_mm=z_window_mm, z_start_mm=np.nan, z_end_mm=np.nan,
             sigma_xp=preset["sigma_window"][0], sigma_yp=preset["sigma_window"][1]),
        dict(component="nozzle", name="nozzle", kind="distributed_total",
             z_mm=np.nan, z_start_mm=z_nozzle_start_mm, z_end_mm=z_nozzle_end_mm,
             sigma_xp=preset["sigma_nozzle"][0], sigma_yp=preset["sigma_nozzle"][1]),
        dict(component="air", name="air_before_nozzle", kind="distributed_rate",
             z_mm=np.nan, z_start_mm=z_window_mm, z_end_mm=z_nozzle_start_mm,
             sigma_xp=preset["sigma_air_before"][0], sigma_yp=preset["sigma_air_before"][1]),
        dict(component="air", name="air_after_nozzle", kind="distributed_rate",
             z_mm=np.nan, z_start_mm=z_nozzle_end_mm, z_end_mm=z_last_mm,
             sigma_xp=preset["sigma_air_after"][0], sigma_yp=preset["sigma_air_after"][1]),
    ]
    return pd.DataFrame(rows, columns=SCATTERER_COLUMNS)


def scatterer_scenario_label(selected_components):
    """
    Readable label of the selected scatterer components, e.g. 'vacuum window + nozzle + air'.

    Args:
        selected_components: Iterable of component names (vacuum_window, nozzle, air, ripple_filters).

    Returns:
        String, or 'no scatterers' if the selection is empty.
    """
    labels = {
        "vacuum_window": "vacuum window",
        "nozzle": "nozzle",
        "air": "air",
        "ripple_filters": "ripple filters",
    }
    selected_components = list(selected_components)
    return " + ".join(labels.get(name, name) for name in selected_components) if selected_components else "no scatterers"


def _frame(value):
    """
    Copy of a table as a DataFrame (empty DataFrame for None).

    Args:
        value: DataFrame, list of records or None.

    Returns:
        DataFrame.
    """
    if isinstance(value, pd.DataFrame):
        return value.copy()
    return pd.DataFrame(value) if value is not None else pd.DataFrame()


def render_beam_preset_selector(parameters, parse_errors):
    """
    Streamlit sidebar block to choose species and energy preset: loading a preset sets the rest energy, the charge, the kinetic energy and the default scatterer table once; the kinetic energy stays editable and a warning asks to verify the table if it differs from the preset.

    Args:
        parameters: Parameter dict of the page (modified in place).
        parse_errors: List where input errors are appended.

    Returns:
        None. It updates `parameters` in place (particle_type, energy_level, beam_case, rest_energy, z, kinetic_energy, scatterer_table, ...) and appends messages to `parse_errors`.
    """
    import streamlit as st
    import math
    import json

    species_options = ["carbon ion", "proton"]
    level_options = ["minimum", "maximum"]
    particle = parameters.get("particle_type", "carbon ion")
    if particle == "carbon":
        particle = "carbon ion"
    level = parameters.get("energy_level", "maximum")
    st.header("Beam species and energy")
    selected_particle = st.selectbox(
        "Particle species", species_options,
        index=species_options.index(particle) if particle in species_options else 0,
        key="ct_beam_particle_flag",
    )
    selected_level = st.selectbox(
        "Energy preset", level_options,
        index=level_options.index(level) if level in level_options else 1,
        format_func=lambda value: "Minimum energy" if value == "minimum" else "Maximum energy",
        key="ct_beam_energy_flag",
    )
    raw_preset = BEAM_PRESETS[selected_particle][selected_level]
    token = json.dumps([selected_particle, selected_level, raw_preset], sort_keys=True)
    changed = parameters.get("_ct_loaded_beam_preset") != token
    parameters["particle_type"] = selected_particle
    parameters["energy_level"] = selected_level
    parameters["beam_case"] = raw_preset["case"]
    if selected_particle == "proton":
        parameters["rest_energy"], parameters["z"] = 938.272, 1
    else:
        parameters["rest_energy"], parameters["z"] = 11.1748638e3, 6

    error = None
    try:
        preset = get_beam_preset(selected_particle, selected_level)
        default_table = default_scatterer_table(selected_particle, selected_level)
    except ValueError as exc:
        preset, default_table = None, None
        error = str(exc)

    energy_key = "ct_beam_editable_kinetic_energy"
    if changed:
        parameters["_ct_loaded_beam_preset"] = token
        if preset is None:
            parameters["scatterer_table"] = []
            raw_energy = raw_preset.get("kinetic_energy")
            try:
                initial_energy = float(raw_energy)
                if not math.isfinite(initial_energy) or initial_energy <= 0:
                    initial_energy = None
            except (TypeError, ValueError):
                initial_energy = None
        else:
            parameters["scatterer_table"] = default_table.astype(object).where(default_table.notna(), None).to_dict(orient="records")
            initial_energy = float(preset["kinetic_energy"])
        st.session_state[energy_key] = initial_energy
        parameters["kinetic_energy"] = initial_energy
        st.session_state.ct_scatterer_editor_version = st.session_state.get("ct_scatterer_editor_version", 0) + 1
        st.session_state.ct_run_output = None
        st.session_state.pop("ct_download", None)
        st.session_state.pop("ct_used_signature", None)
    if energy_key not in st.session_state:
        st.session_state[energy_key] = parameters.get("kinetic_energy")
    parameters["kinetic_energy"] = st.number_input(
        "Kinetic energy [MeV per particle]", min_value=0.000001,
        step=1.0, format="%.6f", key=energy_key,
    )
    st.caption(f"Selected calibration: {raw_preset['case']}. Carbon energy is total MeV per ion, not MeV/u.")
    parameters["beam_preset_valid"] = preset is not None
    if error:
        parse_errors.append(error)
        st.error(error)
    kinetic = parameters["kinetic_energy"]
    if kinetic is None:
        parse_errors.append("Enter a positive kinetic energy.")
    elif preset is not None:
        same = math.isclose(float(kinetic), float(preset["kinetic_energy"]), rel_tol=1e-12, abs_tol=1e-9)
        parameters["beam_energy_matches_preset"] = same
        if not same:
            st.warning("The entered energy differs from the selected calibration. "
                       "The angular scattering sigmas were NOT recomputed.")
            reviewed = st.checkbox(
                "I have updated or verified the scatterer table for this entered energy",
                value=False,
                key=f"ct_scattering_review_{selected_particle}_{selected_level}_{float(kinetic):.12g}",
            )
            if not reviewed:
                parse_errors.append("Verify the scattering table for the manually entered energy.")
    st.caption("Changing species or energy preset replaces the table with that preset. "
               "Ordinary reruns preserve edits and Clear table. Do not also create another kinetic-energy widget.")


def render_scattering_sigma_comparison(result, key_prefix="ct_sigma"):
    """
    Streamlit block that compares the configured scattering with the fitted Gaussian of the CT: figure, summary table, per-angle table, CSV/PNG downloads and the stored scatterer inputs.

    Args:
        result: Result dict of one CT surface.
        key_prefix: Prefix of the Streamlit widget keys. Default: 'ct_sigma'.

    Returns:
        None. It also stores `scattering_sigma_comparison` and `scattering_sigma_summary` in `result`.
    """
    import streamlit as st
    import matplotlib.pyplot as plt
    st.markdown("## Configured scattering vs fitted Gaussian")
    st.caption("Spatial kernel widths at the CT surface, in mm. Values come from the stored execution, not current sidebar settings.")
    try:
        table, summary, figure = build_scattering_sigma_comparison(result)
    except (KeyError, TypeError, ValueError) as exc:
        st.error(f"Cannot build the sigma comparison: {exc}")
        return
    result["scattering_sigma_comparison"] = table
    result["scattering_sigma_summary"] = summary
    try:
        st.pyplot(figure, clear_figure=False)
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=150)
        st.download_button("Download sigma comparison (PNG)", buffer.getvalue(),
            file_name="CT_scattering_sigma_comparison.png", mime="image/png", key=key_prefix+"_png")
    finally:
        plt.close(figure)
    st.dataframe(summary, use_container_width=True)
    with st.expander("Per-angle sigma comparison", expanded=True):
        st.dataframe(table, use_container_width=True)
    st.download_button("Download per-angle comparison (CSV)", table.to_csv(index=False).encode("utf-8"),
        file_name="CT_scattering_sigma_comparison.csv", mime="text/csv", key=key_prefix+"_csv")
    st.download_button("Download summary (CSV)", summary.to_csv(index=False).encode("utf-8"),
        file_name="CT_scattering_sigma_summary.csv", mime="text/csv", key=key_prefix+"_summary")
    stored = result.get("scatterer_table", result.get("parameters", {}).get("scatterer_table"))
    if stored is not None:
        with st.expander("Original angular inputs from the stored run"):
            st.dataframe(_frame(stored), use_container_width=True)
            st.caption("These angular component inputs have different units from the spatial fitted width; compare the propagated total above.")
    st.caption("Positive difference: fitted Gaussian wider than modeled scattering. "
               "With zero modeled scattering the percentage is undefined. "
               "Spread across angles is descriptive, not the uncertainty of a fit. "
               "The fitted Gaussian is not automatically a pure scattering measurement.")

########################################
# 15. Functions for the comparison of the methods
########################################

def plot_comparison_of_dataframes(
    direct_df,
    inverse_df,
    inverse_df_unique,
    inverse_df_small,
    withair_df_unique,
    withair_df_small,
    figsize=(18, 14)
):
    """
    Plot a comparison of the direct and inverse method tables, including the with-air variants.

    Args:
        direct_df: See the function body; the default is shown below.
        inverse_df: See the function body; the default is shown below.
        inverse_df_unique: See the function body; the default is shown below.
        inverse_df_small: See the function body; the default is shown below.
        withair_df_unique: See the function body; the default is shown below.
        withair_df_small: See the function body; the default is shown below.
        figsize: Figure size (width, height) in inches. Default: (18, 14).

    Returns:
        Matplotlib Figure.
    """
    def lighten_color(color, amount=0.35):
        c = np.array(mcolors.to_rgb(color))
        white = np.array([1.0, 1.0, 1.0])
        return tuple((1 - amount) * c + amount * white)

    fig, axes = plt.subplots(3, 2, figsize=figsize)
    axes = axes.flatten()
    
    # DIRECT
    z_direct = direct_df[("", "Scoring surfaces")].values
    meas_x = direct_df[("FROM INTEGRAL DATASET", "STD in x (mm)")].values
    meas_y = direct_df[("FROM INTEGRAL DATASET", "STD in y (mm)")].values
    quad_x = direct_df[("FROM SUM OF SQUARES", "STD in x (mm)")].values
    quad_y = direct_df[("FROM SUM OF SQUARES", "STD in y (mm)")].values
    conv_x = direct_df[("FROM CONVOLUTION", "STD in x (mm)")].values
    conv_y = direct_df[("FROM CONVOLUTION", "STD in y (mm)")].values
    ss_x = direct_df[("FROM STATE SPACE", "STD in x (mm)")].values
    ss_y = direct_df[("FROM STATE SPACE", "STD in y (mm)")].values

    c_meas = "#1f77b4"
    c_quad = "#d62728"
    c_conv = "#2ca02c"
    c_ss = "#ff7f0e"  

    axes[0].plot(z_direct, meas_x, "-o", color=c_meas, lw=2, ms=5, label="Measured x")
    axes[0].plot(z_direct, meas_y, "-o", color=lighten_color(c_meas, 0.45), lw=2, ms=5, label="Measured y")

    axes[0].plot(z_direct, quad_x, "-s", color=c_quad, lw=2, ms=5, label="Sum of squares x")
    axes[0].plot(z_direct, quad_y, "-s", color=lighten_color(c_quad, 0.45), lw=2, ms=5, label="Sum of squares sum y")

    axes[0].plot(z_direct, conv_x, "-^", color=c_conv, lw=2, ms=5, label="Convolution x")
    axes[0].plot(z_direct, conv_y, "-^", color=lighten_color(c_conv, 0.45), lw=2, ms=5, label="Convolution y")

    axes[0].plot(z_direct, ss_x, "-v", color=c_ss, lw=2, ms=5, label="State space x")
    axes[0].plot(z_direct, ss_y, "-v", color=lighten_color(c_ss, 0.45), lw=2, ms=5, label="State space y")

    axes[0].set_title("Direct methods comparison in vacuum", fontsize=22, fontweight="bold")
    axes[0].set_xlabel("Scoring surfaces", fontsize=16, fontweight="bold")
    axes[0].set_ylabel("STD [mm]", fontsize=16, fontweight="bold")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=16)

    # INVERSE
    "IN SPACE", "", "Scoring surfaces"
    z_inverse = inverse_df[("", "Scoring surfaces")].values

    theoretical_x = direct_df[("FROM INTEGRAL DATASET", "STD in x (mm)")].iloc[0]
    theoretical_y = direct_df[("FROM INTEGRAL DATASET", "STD in y (mm)")].iloc[0]

    theoretical_x_line = np.full(len(z_inverse), theoretical_x)
    theoretical_y_line = np.full(len(z_inverse), theoretical_y)

    diffq_x = inverse_df[("FROM DIFFERENCE OF SQUARES", "STD in x (mm)")].values
    diffq_y = inverse_df[("FROM DIFFERENCE OF SQUARES", "STD in y (mm)")].values

    deconv_x = inverse_df[("FROM DECONVOLUTION", "STD in x (mm)")].values
    deconv_y = inverse_df[("FROM DECONVOLUTION", "STD in y (mm)")].values
    
    inverse_ss_x = inverse_df[("FROM STATE SPACE", "STD in x (mm)")].values
    inverse_ss_y = inverse_df[("FROM STATE SPACE", "STD in y (mm)")].values


    c_diffq = "#9467bd"
    c_deconv = "#ff7f0e"
    c_theory = "#222222"
    c_ss_inverse = "#2ca02c"


    axes[1].plot(z_inverse, diffq_x, "-s", color=c_diffq, lw=2, ms=5, label="Difference of squares x")
    axes[1].plot(z_inverse, diffq_y, "-s", color=lighten_color(c_diffq, 0.45), lw=2, ms=5, label="Difference of squares y")

    axes[1].plot(z_inverse, deconv_x, "-^", color=c_deconv, lw=2, ms=5, label="Deconvolution x")
    axes[1].plot(z_inverse, deconv_y, "-^", color=lighten_color(c_deconv, 0.45), lw=2, ms=5, label="Deconvolution y")

    axes[1].plot(z_inverse, theoretical_x_line, "--", color=c_theory, lw=2.5, label="Theoretical value at s0 (x)")
    axes[1].plot(z_inverse, theoretical_y_line, "--", color=lighten_color(c_theory, 0.45), lw=2.5, label="Theoretical value at s0 (y)")

    axes[1].plot(z_inverse, inverse_ss_x, "-v", color=c_ss_inverse, lw=2, ms=5, label="State space x")
    axes[1].plot(z_inverse, inverse_ss_y, "-v", color=lighten_color(c_ss_inverse, 0.45), lw=2, ms=5, label="State space y")

    axes[1].set_title("Inverse methods comparison in vacuum", fontsize=22, fontweight="bold")
    axes[1].set_xlabel("Scoring surfaces", fontsize=16, fontweight="bold")
    axes[1].set_ylabel("STD [mm]", fontsize=16, fontweight="bold")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=16)

    # AIR X
    z_air = withair_df_small[("IN SPACE", "", "Scoring surfaces")].values
    
    meas_air_1mm_x= withair_df_small[("IN SPACE", "FROM INTEGRAL DATASET", "STD in x (mm)")].values
    quad_air_unique_x = withair_df_unique[("IN SPACE", "FROM SUM OF SQUARES", "STD in x (mm)")].values
    quad_air_1mm_x = withair_df_small[("IN SPACE", "FROM SUM OF SQUARES (1 mm)", "STD in x (mm)")].values
    quad_air_10mm_x = withair_df_small[("IN SPACE", "FROM SUM OF SQUARES (10 mm)", "STD in x (mm)")].values
    conv_air_unique_x = withair_df_unique[("IN SPACE", "FROM CONVOLUTION", "STD in x (mm)")].values
    conv_air_1mm_x = withair_df_small[("IN SPACE", "FROM CONVOLUTION (1 mm)", "STD in x (mm)")].values
    conv_air_10mm_x = withair_df_small[("IN SPACE", "FROM CONVOLUTION (10 mm)", "STD in x (mm)")].values
    ss_air_unique_x = withair_df_unique[("IN SPACE", "FROM STATE SPACE", "STD in x (mm)")].values
    ss_air_1mm_x = withair_df_small[("IN SPACE", "FROM STATE SPACE (1 mm)", "STD in x (mm)")].values
    ss_air_10mm_x = withair_df_small[("IN SPACE", "FROM STATE SPACE (10 mm)", "STD in x (mm)")].values

    c_quad_air = "#d62728"
    c_conv_air = "#2ca02c"
    c_theory_air = "#222222"
    c_ss_air = "#ff7f0e"
    
    axes[2].plot(z_air, meas_air_1mm_x, "-o", color=c_theory_air, lw=2, ms=5, label="Measured x")
    axes[2].plot(z_air, quad_air_unique_x, "-o", color=lighten_color(c_quad_air, 0.20), lw=2, ms=5, label="Sum of squares, air blocks unique")
    axes[2].plot(z_air, quad_air_1mm_x, "-o", color=c_quad_air, lw=2, ms=5, label="Sum of squares, air blocks 1 mm")
    axes[2].plot(z_air, quad_air_10mm_x, "-o", color=lighten_color(c_quad_air, 0.40), lw=2, ms=5, label="Sum of squares, air blocks 10 mm")
    axes[2].plot(z_air, conv_air_unique_x, "-^", color=lighten_color(c_conv_air, 0.20), lw=2, ms=5, label="Convolution, air blocks unique")
    axes[2].plot(z_air, conv_air_1mm_x, "-^", color=c_conv_air, lw=2, ms=5, label="Convolution, air blocks 1 mm")
    axes[2].plot(z_air, conv_air_10mm_x, "-^", color=lighten_color(c_conv_air, 0.40), lw=2, ms=5, label="Convolution, air blocks 10 mm")
    axes[2].plot(z_air, ss_air_unique_x, "-v", color=lighten_color(c_ss_air, 0.20), lw=2, ms=5, label="State space, air blocks unique")
    axes[2].plot(z_air, ss_air_1mm_x, "-v", color=c_ss_air, lw=2, ms=5, label="State space, air blocks 1 mm")
    axes[2].plot(z_air, ss_air_10mm_x, "-v", color=lighten_color(c_ss_air, 0.40), lw=2, ms=5, label="State space, air blocks 10 mm")

    axes[2].set_title("Direct methods comparison in air in x", fontsize=22, fontweight="bold")
    axes[2].set_xlabel("Scoring surfaces", fontsize=16, fontweight="bold")
    axes[2].set_ylabel("STD in x [mm]", fontsize=16, fontweight="bold")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=16)


    # AIR Y
    meas_air_1mm_y= withair_df_small[("IN SPACE", "FROM INTEGRAL DATASET", "STD in y (mm)")].values
    quad_air_unique_y = withair_df_unique[("IN SPACE", "FROM SUM OF SQUARES", "STD in y (mm)")].values
    conv_air_unique_y = withair_df_unique[("IN SPACE", "FROM CONVOLUTION", "STD in y (mm)")].values
    ss_air_unique_y = withair_df_unique[("IN SPACE", "FROM STATE SPACE", "STD in y (mm)")].values
    quad_air_1mm_y = withair_df_small[("IN SPACE", "FROM SUM OF SQUARES (1 mm)", "STD in y (mm)")].values
    quad_air_10mm_y = withair_df_small[("IN SPACE", "FROM SUM OF SQUARES (10 mm)", "STD in y (mm)")].values
    conv_air_1mm_y = withair_df_small[("IN SPACE", "FROM CONVOLUTION (1 mm)", "STD in y (mm)")].values
    conv_air_10mm_y = withair_df_small[("IN SPACE", "FROM CONVOLUTION (10 mm)", "STD in y (mm)")].values
    ss_air_1mm_y = withair_df_small[("IN SPACE", "FROM STATE SPACE (1 mm)", "STD in y (mm)")].values
    ss_air_10mm_y = withair_df_small[("IN SPACE", "FROM STATE SPACE (10 mm)", "STD in y (mm)")].values
    c_quad_air_y = "#1f77b4"
    c_conv_air_y = "#ff7f0e"
    c_ss_air_y = "#2ca02c"

    axes[3].plot(z_air, meas_air_1mm_y, "-o", color=c_theory_air, lw=2, ms=5, label="Measured y")
    axes[3].plot(z_air, quad_air_unique_y, "-o", color=lighten_color(c_quad_air_y, 0.20), lw=2, ms=5, label="Sum of squares, air blocks unique")
    axes[3].plot(z_air, quad_air_1mm_y, "-o", color=c_quad_air_y, lw=2, ms=5, label="Sum of squares, air blocks 1 mm")
    axes[3].plot(z_air, quad_air_10mm_y, "-o", color=lighten_color(c_quad_air_y, 0.40), lw=2, ms=5, label="Sum of squares, air blocks 10 mm")
    axes[3].plot(z_air, conv_air_unique_y, "-^", color=lighten_color(c_conv_air_y, 0.20), lw=2, ms=5, label="Convolution, air blocks unique")
    axes[3].plot(z_air, conv_air_1mm_y, "-^", color=c_conv_air_y, lw=2, ms=5, label="Convolution, air blocks 1 mm")
    axes[3].plot(z_air, conv_air_10mm_y, "-^", color=lighten_color(c_conv_air_y, 0.40), lw=2, ms=5, label="Convolution, air blocks 10 mm")
    axes[3].plot(z_air, ss_air_1mm_y, "-v", color=c_ss_air_y, lw=2, ms=5, label="State space, air blocks 1 mm")
    axes[3].plot(z_air, ss_air_unique_y, "-v", color=lighten_color(c_ss_air_y, 0.20), lw=2, ms=5, label="State space, air blocks unique")
    axes[3].plot(z_air, ss_air_10mm_y, "-v", color=lighten_color(c_ss_air_y, 0.40), lw=2, ms=5, label="State space, air blocks 10 mm")

    axes[3].set_title("Direct methods comparison in air in y", fontsize=22, fontweight="bold")
    axes[3].set_xlabel("Scoring surfaces", fontsize=16, fontweight="bold")
    axes[3].set_ylabel("STD in y [mm]", fontsize=16, fontweight="bold")
    axes[3].grid(alpha=0.3)
    axes[3].legend(fontsize=16)


    #AIR INVERSE IN X
    meas_air_1mm_x= withair_df_small[("IN SPACE", "FROM INTEGRAL DATASET", "STD in x (mm)")].iloc[0]
    theoretical_x_line_air = np.full(len(z_air), meas_air_1mm_x)
    diff_quad_air_unique_x = inverse_df_unique[("IN SPACE", "FROM DIFFERENCE OF SQUARES", "STD in x (mm)")].values
    deconv_air_unique_x = inverse_df_unique[("IN SPACE", "FROM DECONVOLUTION", "STD in x (mm)")].values
    inverse_ss_air_unique_x = inverse_df_unique[("IN SPACE", "FROM INVERSE STATE SPACE", "STD in x (mm)")].values
    diff_quad_air_1mm_x = inverse_df_small[("IN SPACE", "FROM DIFFERENCE OF SQUARES (1 mm)", "STD in x (mm)")].values
    diff_quad_air_10mm_x = inverse_df_small[("IN SPACE", "FROM DIFFERENCE OF SQUARES (10 mm)", "STD in x (mm)")].values
    deconv_air_1mm_x = inverse_df_small[("IN SPACE", "FROM DECONVOLUTION (1 mm)", "STD in x (mm)")].values
    deconv_air_10mm_x = inverse_df_small[("IN SPACE", "FROM DECONVOLUTION (10 mm)", "STD in x (mm)")].values
    inverse_ss_air_1mm_x = inverse_df_small[("IN SPACE", "FROM INVERSE STATE SPACE (1 mm)", "STD in x (mm)")].values
    inverse_ss_air_10mm_x = inverse_df_small[("IN SPACE", "FROM INVERSE STATE SPACE (10 mm)", "STD in x (mm)")].values

    c_diff_quad_air = "#d62728"
    c_deconv_air = "#2ca02c"
    c_theory_air = "#222222"
    c_inverse_ss_air = "#ff7f0e"
    
    axes[4].plot(z_air, theoretical_x_line_air, "-o", color=c_theory_air, lw=2, ms=5, label="Measured x")
    axes[4].plot(z_air, diff_quad_air_unique_x, "-o", color=lighten_color(c_diff_quad_air, 0.20), lw=2, ms=5, label="Difference of squares, air blocks unique")
    axes[4].plot(z_air, diff_quad_air_1mm_x, "-o", color=c_diff_quad_air, lw=2, ms=5, label="Difference of squares, air blocks 1 mm")
    axes[4].plot(z_air, diff_quad_air_10mm_x, "-o", color=lighten_color(c_diff_quad_air, 0.40), lw=2, ms=5, label="Difference of squares, air blocks 10 mm")
    axes[4].plot(z_air, deconv_air_unique_x, "-^", color=lighten_color(c_deconv_air, 0.20), lw=2, ms=5, label="Deconvolution, air blocks unique")
    axes[4].plot(z_air, deconv_air_1mm_x, "-^", color=c_deconv_air, lw=2, ms=5, label="Deconvolution, air blocks 1 mm")
    axes[4].plot(z_air, deconv_air_10mm_x, "-^", color=lighten_color(c_deconv_air, 0.40), lw=2, ms=5, label="Deconvolution, air blocks 10 mm")
    axes[4].plot(z_air, inverse_ss_air_unique_x, "-v", color=lighten_color(c_inverse_ss_air, 0.20), lw=2, ms=5, label="Inverse state space, air blocks unique")
    axes[4].plot(z_air, inverse_ss_air_1mm_x, "-v", color=c_inverse_ss_air, lw=2, ms=5, label="Inverse state space, air blocks 1 mm")
    axes[4].plot(z_air, inverse_ss_air_10mm_x, "-v", color=lighten_color(c_inverse_ss_air, 0.40), lw=2, ms=5, label="Inverse state space, air blocks 10 mm")

    axes[4].set_title("Inverse methods comparison in air in x", fontsize=22, fontweight="bold")
    axes[4].set_xlabel("Scoring surfaces", fontsize=16, fontweight="bold")
    axes[4].set_ylabel("STD in x [mm]", fontsize=16, fontweight="bold")
    axes[4].grid(alpha=0.3)
    axes[4].legend(fontsize=16)


    #AIR INVERSE IN Y
    meas_air_1mm_y= withair_df_small[("IN SPACE", "FROM INTEGRAL DATASET", "STD in y (mm)")].iloc[0]
    theoretical_y_line_air = np.full(len(z_air), meas_air_1mm_y)
    diff_quad_air_unique_y = inverse_df_unique[("IN SPACE", "FROM DIFFERENCE OF SQUARES", "STD in y (mm)")].values
    deconv_air_unique_y = inverse_df_unique[("IN SPACE", "FROM DECONVOLUTION", "STD in y (mm)")].values
    inverse_ss_air_unique_y = inverse_df_unique[("IN SPACE", "FROM INVERSE STATE SPACE", "STD in y (mm)")].values
    diff_quad_air_1mm_y = inverse_df_small[("IN SPACE", "FROM DIFFERENCE OF SQUARES (1 mm)", "STD in y (mm)")].values
    diff_quad_air_10mm_y = inverse_df_small[("IN SPACE", "FROM DIFFERENCE OF SQUARES (10 mm)", "STD in y (mm)")].values
    deconv_air_1mm_y = inverse_df_small[("IN SPACE", "FROM DECONVOLUTION (1 mm)", "STD in y (mm)")].values
    deconv_air_10mm_y = inverse_df_small[("IN SPACE", "FROM DECONVOLUTION (10 mm)", "STD in y (mm)")].values
    inverse_ss_air_1mm_y = inverse_df_small[("IN SPACE", "FROM INVERSE STATE SPACE (1 mm)", "STD in y (mm)")].values
    inverse_ss_air_10mm_y = inverse_df_small[("IN SPACE", "FROM INVERSE STATE SPACE (10 mm)", "STD in y (mm)")].values

    c_diff_quad_air_y = "#d62728"
    c_deconv_air_y = "#2ca02c"
    c_theory_air_y = "#222222"
    c_inverse_ss_air_y = "#ff7f0e"

    axes[5].plot(z_air, theoretical_y_line_air, "-o", color=c_theory_air_y, lw=2, ms=5, label="Measured y")
    axes[5].plot(z_air, diff_quad_air_unique_y, "-o", color=lighten_color(c_diff_quad_air_y, 0.20), lw=2, ms=5, label="Difference of squares, air blocks unique")
    axes[5].plot(z_air, diff_quad_air_1mm_y, "-o", color=c_diff_quad_air_y, lw=2, ms=5, label="Difference of squares, air blocks 1 mm")
    axes[5].plot(z_air, diff_quad_air_10mm_y, "-o", color=lighten_color(c_diff_quad_air_y, 0.40), lw=2, ms=5, label="Difference of squares, air blocks 10 mm")
    axes[5].plot(z_air, deconv_air_unique_y, "-^", color=lighten_color(c_deconv_air_y, 0.20), lw=2, ms=5, label="Deconvolution, air blocks unique")
    axes[5].plot(z_air, deconv_air_1mm_y, "-^", color=c_deconv_air_y, lw=2, ms=5, label="Deconvolution, air blocks 1 mm")
    axes[5].plot(z_air, deconv_air_10mm_y, "-^", color=lighten_color(c_deconv_air_y, 0.40), lw=2, ms=5, label="Deconvolution, air blocks 10 mm")
    axes[5].plot(z_air, inverse_ss_air_unique_y, "-v", color=lighten_color(c_inverse_ss_air_y, 0.20), lw=2, ms=5, label="Inverse state space, air blocks unique")
    axes[5].plot(z_air, inverse_ss_air_1mm_y, "-v", color=c_inverse_ss_air_y, lw=2, ms=5, label="Inverse state space, air blocks 1 mm")
    axes[5].plot(z_air, inverse_ss_air_10mm_y, "-v", color=lighten_color(c_inverse_ss_air_y, 0.40), lw=2, ms=5, label="Inverse state space, air blocks 10 mm")

    axes[5].set_title("Inverse methods comparison in air in y", fontsize=22, fontweight="bold")
    axes[5].set_xlabel("Scoring surfaces", fontsize=16, fontweight="bold")
    axes[5].set_ylabel("STD in y [mm]", fontsize=16, fontweight="bold")
    axes[5].grid(alpha=0.3)
    axes[5].legend(fontsize=16)

    plt.tight_layout()
    return fig


def plot_final_comparison_all_methods(
    direct_df,
    inverse_df,
    inverse_df_unique,
    inverse_df_small,
    withair_df_unique,
    withair_df_small,
    figsize=(12, 10),
):
    
    """
    Final comparison plot of all methods.

    Args:
        direct_df: See the function body; the default is shown below.
        inverse_df: See the function body; the default is shown below.
        inverse_df_unique: See the function body; the default is shown below.
        inverse_df_small: See the function body; the default is shown below.
        withair_df_unique: See the function body; the default is shown below.
        withair_df_small: See the function body; the default is shown below.
        figsize: Figure size (width, height) in inches. Default: (12, 10).

    Returns:
        Matplotlib Figure.
    """
    def lighten_color(color, amount=0.35):
        c = np.array(mcolors.to_rgb(color))
        white = np.array([1.0, 1.0, 1.0])
        return tuple((1 - amount) * c + amount * white)

    # Font settings
    title_size = 22
    label_size = 16
    tick_size = 14
    line_width = 2.5
    marker_size = 6

    fig, axes = plt.subplots(2, 1, figsize=figsize)
    axes = axes.flatten()

    # ============================================================
    # AIR X
    # ============================================================
    z_air = withair_df_small[
        ("IN SPACE", "", "Scoring surfaces")
    ].values

    meas_air_1mm_x_dir = withair_df_small[
        ("IN SPACE", "FROM INTEGRAL DATASET", "STD in x (mm)")
    ].values

    meas_air_1mm_x = withair_df_small[
        ("IN SPACE", "FROM INTEGRAL DATASET", "STD in x (mm)")
    ].iloc[0]

    theoretical_x_line_air = np.full(
        len(z_air),
        meas_air_1mm_x,
    )

    quad_air_unique_x = withair_df_unique[
        ("IN SPACE", "FROM SUM OF SQUARES", "STD in x (mm)")
    ].values

    conv_air_unique_x = withair_df_unique[
        ("IN SPACE", "FROM CONVOLUTION", "STD in x (mm)")
    ].values

    ss_air_unique_x = withair_df_unique[
        ("IN SPACE", "FROM STATE SPACE", "STD in x (mm)")
    ].values

    diff_quad_air_unique_x = inverse_df_unique[
        ("IN SPACE", "FROM DIFFERENCE OF SQUARES", "STD in x (mm)")
    ].values

    deconv_air_unique_x = inverse_df_unique[
        ("IN SPACE", "FROM DECONVOLUTION", "STD in x (mm)")
    ].values

    inverse_ss_air_unique_x = inverse_df_unique[
        ("IN SPACE", "FROM INVERSE STATE SPACE", "STD in x (mm)")
    ].values

    c_quad_air = "#d62728"
    c_conv_air = "#2ca02c"
    c_theory_air = "#222222"
    c_ss_air = "#3d50f7"

    axes[0].plot(
        z_air,
        meas_air_1mm_x_dir,
        "-o",
        color=c_theory_air,
        lw=line_width,
        ms=marker_size,
    )

    axes[0].plot(
        z_air,
        quad_air_unique_x,
        "-o",
        color=c_quad_air,
        lw=line_width,
        ms=marker_size,
    )

    axes[0].plot(
        z_air,
        conv_air_unique_x,
        "-^",
        color=c_conv_air,
        lw=line_width,
        ms=marker_size,
    )

    axes[0].plot(
        z_air,
        ss_air_unique_x,
        "-v",
        color=c_ss_air,
        lw=line_width,
        ms=marker_size,
    )

    axes[0].plot(
        z_air,
        theoretical_x_line_air,
        "--",
        color=lighten_color(c_theory_air, 0.40),
        lw=line_width,
    )

    axes[0].plot(
        z_air,
        diff_quad_air_unique_x,
        "-o",
        color=lighten_color(c_quad_air, 0.40),
        lw=line_width,
        ms=marker_size,
    )

    axes[0].plot(
        z_air,
        deconv_air_unique_x,
        "-^",
        color=lighten_color(c_conv_air, 0.40),
        lw=line_width,
        ms=marker_size,
    )

    axes[0].plot(
        z_air,
        inverse_ss_air_unique_x,
        "-v",
        color=lighten_color(c_ss_air, 0.40),
        lw=line_width,
        ms=marker_size,
    )

    axes[0].set_title(
        "Direct and inverse methods comparison in air — x direction",
        fontsize=title_size,
        fontweight="bold",
        pad=12,
    )

    axes[0].set_xlabel(
        "Scoring surfaces",
        fontsize=label_size,
        fontweight="bold",
        labelpad=10,
    )

    axes[0].set_ylabel(
        "STD in x [mm]",
        fontsize=label_size,
        fontweight="bold",
        labelpad=10,
    )

    axes[0].tick_params(
        axis="both",
        which="major",
        labelsize=tick_size,
        width=1.5,
        length=6,
    )

    for tick in axes[0].get_xticklabels():
        tick.set_fontweight("bold")

    for tick in axes[0].get_yticklabels():
        tick.set_fontweight("bold")

    axes[0].grid(alpha=0.3, linewidth=1.0)

    # No legend:
    # axes[0].legend(...)

    # ============================================================
    # AIR Y
    # ============================================================
    meas_air_1mm_y_dir = withair_df_small[
        ("IN SPACE", "FROM INTEGRAL DATASET", "STD in y (mm)")
    ].values

    meas_air_1mm_y = withair_df_small[
        ("IN SPACE", "FROM INTEGRAL DATASET", "STD in y (mm)")
    ].iloc[0]

    theoretical_y_line_air = np.full(
        len(z_air),
        meas_air_1mm_y,
    )

    quad_air_unique_y = withair_df_unique[
        ("IN SPACE", "FROM SUM OF SQUARES", "STD in y (mm)")
    ].values

    conv_air_unique_y = withair_df_unique[
        ("IN SPACE", "FROM CONVOLUTION", "STD in y (mm)")
    ].values

    ss_air_unique_y = withair_df_unique[
        ("IN SPACE", "FROM STATE SPACE", "STD in y (mm)")
    ].values

    diff_quad_air_unique_y = inverse_df_unique[
        ("IN SPACE", "FROM DIFFERENCE OF SQUARES", "STD in y (mm)")
    ].values

    deconv_air_unique_y = inverse_df_unique[
        ("IN SPACE", "FROM DECONVOLUTION", "STD in y (mm)")
    ].values

    inverse_ss_air_unique_y = inverse_df_unique[
        ("IN SPACE", "FROM INVERSE STATE SPACE", "STD in y (mm)")
    ].values

    axes[1].plot(
        z_air,
        meas_air_1mm_y_dir,
        "-o",
        color=c_theory_air,
        lw=line_width,
        ms=marker_size,
    )

    axes[1].plot(
        z_air,
        quad_air_unique_y,
        "-o",
        color=c_quad_air,
        lw=line_width,
        ms=marker_size,
    )

    axes[1].plot(
        z_air,
        conv_air_unique_y,
        "-^",
        color=c_conv_air,
        lw=line_width,
        ms=marker_size,
    )

    axes[1].plot(
        z_air,
        ss_air_unique_y,
        "-v",
        color=c_ss_air,
        lw=line_width,
        ms=marker_size,
    )

    axes[1].plot(
        z_air,
        theoretical_y_line_air,
        "--",
        color=lighten_color(c_theory_air, 0.40),
        lw=line_width,
    )

    axes[1].plot(
        z_air,
        diff_quad_air_unique_y,
        "-o",
        color=lighten_color(c_quad_air, 0.40),
        lw=line_width,
        ms=marker_size,
    )

    axes[1].plot(
        z_air,
        deconv_air_unique_y,
        "-^",
        color=lighten_color(c_conv_air, 0.40),
        lw=line_width,
        ms=marker_size,
    )

    axes[1].plot(
        z_air,
        inverse_ss_air_unique_y,
        "-v",
        color=lighten_color(c_ss_air, 0.40),
        lw=line_width,
        ms=marker_size,
    )

    axes[1].set_title(
        "Direct and inverse methods comparison in air — y direction",
        fontsize=title_size,
        fontweight="bold",
        pad=12,
    )

    axes[1].set_xlabel(
        "Scoring surfaces",
        fontsize=label_size,
        fontweight="bold",
        labelpad=10,
    )

    axes[1].set_ylabel(
        "STD in y [mm]",
        fontsize=label_size,
        fontweight="bold",
        labelpad=10,
    )

    axes[1].tick_params(
        axis="both",
        which="major",
        labelsize=tick_size,
        width=1.5,
        length=6,
    )

    for tick in axes[1].get_xticklabels():
        tick.set_fontweight("bold")

    for tick in axes[1].get_yticklabels():
        tick.set_fontweight("bold")

    axes[1].grid(alpha=0.3, linewidth=1.0)

    # No legend:
    # axes[1].legend(...)

    fig.tight_layout()

    return fig

def twiss_reconstruct_or_invalid(
    z_positions_mm,
    sigma_x_mm,
    z_origin_mm=0.0,
    sigma_x_errors_mm=None,
    use_weighted_fit=True,
):
    """
    Reconstruct Twiss from spatial sigmas, returning an explicit invalid result instead of raising.

    Args:
        z_positions_mm: Value in mm.
        sigma_x_mm: Standard deviation (units as in the name/context).
        z_origin_mm: Origin plane [mm] for the Twiss reconstruction. Default: 0.0.
        sigma_x_errors_mm: Standard deviation (units as in the name/context). Default: None.
        use_weighted_fit: See the function body; the default is shown below. Default: True.

    Returns:
        Result dict with a `valid` flag.
    """
    import numpy as np

    z = np.asarray(z_positions_mm, dtype=float)
    sigma = np.asarray(sigma_x_mm, dtype=float)
    if z.ndim != 1 or sigma.ndim != 1 or z.shape != sigma.shape:
        raise ValueError("Twiss inputs must be matching one-dimensional arrays.")
    if not np.isfinite(float(z_origin_mm)):
        raise ValueError("The Twiss reference position must be finite.")
    if not np.all(np.isfinite(z)) or np.unique(z).size != z.size:
        raise ValueError("Twiss scoring positions must be finite and distinct.")

    invalid = ~np.isfinite(sigma) | (sigma <= 0.0)
    if np.any(invalid):
        reason = (
            "Non-positive or non-finite reconstructed sigma at z [mm]: "
            f"{z[invalid].tolist()}. No point was silently discarded."
        )
    elif z.size < 3:
        reason = "Fewer than three scoring positions: reconstruction unavailable."
    else:
        try:
            result = reconstruct_twiss_from_spatial_sigmas(
                z_positions_mm=z,
                sigma_x_mm=sigma,
                z_origin_mm=z_origin_mm,
                sigma_x_errors_mm=sigma_x_errors_mm,
                use_weighted_fit=use_weighted_fit,
            )
        except _TwissNonPhysicalError as exc:
            reason = str(exc)
        else:
            result.update(valid=True, status="valid", diagnostic="")
            return result

    return {
        "valid": False,
        "status": "not_reconstructible",
        "diagnostic": reason,
        "covariance_origin": np.full((2, 2), np.nan),
        "emittance": np.nan,
        "alpha": np.nan,
        "beta": np.nan,
        "gamma": np.nan,
        "determinant": np.nan,
        "z_origin_mm": float(z_origin_mm),
        "z_positions_mm": z.copy(),
        "measured_sigma_x_mm": sigma.copy(),
        "chi2": np.nan,
        "reduced_chi2": np.nan,
    }


def reconstruct_twiss_from_spatial_sigmas(
    z_positions_mm,
    sigma_x_mm,
    z_origin_mm=0.0,
    sigma_x_errors_mm=None,
    use_weighted_fit=True,
):
    

    """
    Reconstruct the source covariance and Twiss parameters from sigma_x(z) by fitting the drift law.

    Args:
        z_positions_mm: Value in mm.
        sigma_x_mm: Standard deviation (units as in the name/context).
        z_origin_mm: Origin plane [mm] for the Twiss reconstruction. Default: 0.0.
        sigma_x_errors_mm: Standard deviation (units as in the name/context). Default: None.
        use_weighted_fit: See the function body; the default is shown below. Default: True.

    Returns:
        Dict with covariance, emittance, alpha, beta, gamma and fit diagnostics.
    """
    z_positions_mm = np.asarray(
        z_positions_mm,
        dtype=float,
    )

    sigma_x_mm = np.asarray(
        sigma_x_mm,
        dtype=float,
    )

    if z_positions_mm.ndim != 1:
        raise ValueError(
            "z_positions_mm must be one-dimensional."
        )

    if sigma_x_mm.ndim != 1:
        raise ValueError(
            "sigma_x_mm must be one-dimensional."
        )

    if z_positions_mm.size != sigma_x_mm.size:
        raise ValueError(
            "z_positions_mm and sigma_x_mm must have "
            "the same length."
        )

    if z_positions_mm.size < 3:
        raise ValueError(
            "At least three scoring surfaces are required."
        )

    finite_mask = (
        np.isfinite(z_positions_mm)
        & np.isfinite(sigma_x_mm)
        & (sigma_x_mm > 0.0)
    )

    z_positions_mm = z_positions_mm[
        finite_mask
    ]

    sigma_x_mm = sigma_x_mm[
        finite_mask
    ]

    if z_positions_mm.size < 3:
        raise ValueError(
            "Fewer than three finite positive sigma_x values remain."
        )

    drift_lengths_mm = (
        z_positions_mm - float(z_origin_mm)
    )

    if np.unique(drift_lengths_mm).size < 3:
        raise ValueError(
            "At least three distinct scoring positions are required."
        )
    
    drift_lengths_effective = (
        drift_lengths_mm * 1.0e-3
    )

    design_matrix = np.column_stack(
        [
            np.ones_like(drift_lengths_effective),
            2.0 * drift_lengths_effective,
            drift_lengths_effective ** 2,
        ]
    )

    measured_variance_x_mm2 = sigma_x_mm ** 2


    sigma_x_errors_mm = None
    weights = None

    if sigma_x_errors_mm is not None:

        sigma_x_errors_mm = np.asarray(
            sigma_x_errors_mm,
            dtype=float,
        )

        if sigma_x_errors_mm.ndim != 1:
            raise ValueError(
                "sigma_x_errors_mm must be one-dimensional."
            )

        if sigma_x_errors_mm.size != finite_mask.size:
            raise ValueError(
                "sigma_x_errors_mm must have the same original "
                "length as sigma_x_mm."
            )

        sigma_x_errors_mm = sigma_x_errors_mm[
            finite_mask
        ]

        if (
            not np.all(
                np.isfinite(sigma_x_errors_mm)
            )
            or np.any(
                sigma_x_errors_mm <= 0.0
            )
        ):
            raise ValueError(
                "sigma_x_errors_mm must contain finite positive values."
            )

        # Propagation of uncertainty:
        # var = sigma_x^2
        # delta(var) ≈ 2 sigma_x delta(sigma_x)
        variance_errors_mm2 = (
            2.0
            * sigma_x_mm
            * sigma_x_errors_mm
        )

        weights = 1.0 / (
            variance_errors_mm2 ** 2
        )

    if weights is not None and use_weighted_fit:

        sqrt_weights = np.sqrt(weights)

        weighted_matrix = (
            design_matrix
            * sqrt_weights[:, np.newaxis]
        )

        weighted_data = (
            measured_variance_x_mm2
            * sqrt_weights
        )

        fit_parameters, _, _, _ = np.linalg.lstsq(
            weighted_matrix,
            weighted_data,
            rcond=None,
        )

        normal_matrix = (
            design_matrix.T
            @ (
                weights[:, np.newaxis]
                * design_matrix
            )
        )

        covariance_parameters = np.linalg.pinv(
            normal_matrix
        )

    else:

        fit_parameters, _, _, _ = np.linalg.lstsq(
            design_matrix,
            measured_variance_x_mm2,
            rcond=None,
        )

        normal_matrix = (
            design_matrix.T
            @ design_matrix
        )

        covariance_parameters = np.linalg.pinv(
            normal_matrix
        )

    var_x0 = float(fit_parameters[0])
    cov_x_xp0 = float(fit_parameters[1])
    var_xp0 = float(fit_parameters[2])

    covariance_origin = np.array(
        [
            [var_x0, cov_x_xp0],
            [cov_x_xp0, var_xp0],
        ],
        dtype=float,
    )

    determinant = float(
        np.linalg.det(covariance_origin)
    )

    determinant_tolerance = 1.0e-12 * max(
        abs(var_x0 * var_xp0),
        abs(cov_x_xp0 ** 2),
        1.0,
    )

    fitted_variance_debug = design_matrix @ fit_parameters

    debug_table = pd.DataFrame({
        "z_mm": z_positions_mm,
        "L_effective": drift_lengths_effective,
        "sigma_mm": sigma_x_mm,
        "variance_mm2": measured_variance_x_mm2,
        "fitted_variance_mm2": fitted_variance_debug,
        "residual_mm2": (
            measured_variance_x_mm2
            - fitted_variance_debug
        ),
    })

    print("\n--- TWISS RECONSTRUCTION DIAGNOSTICS ---")
    print(debug_table.to_string(index=False))
    print("Covariance at origin:\n", covariance_origin)
    print(f"var_x0       = {var_x0:.16e}")
    print(f"cov_x_xp0    = {cov_x_xp0:.16e}")
    print(f"var_xp0      = {var_xp0:.16e}")
    print(f"A*C          = {var_x0 * var_xp0:.16e}")
    print(f"B**2         = {cov_x_xp0**2:.16e}")
    print(f"determinant  = {determinant:.16e}")
    print(f"det tolerance= {determinant_tolerance:.16e}")
    print(
        "Design matrix rank:",
        np.linalg.matrix_rank(design_matrix),
    )
    print(
        "Design matrix condition number:",
        np.linalg.cond(design_matrix),
    )

    if not np.all(np.isfinite(covariance_origin)):
        raise _TwissNonPhysicalError(
            "The fitted covariance matrix contains non-finite values."
        )

    if determinant <= 0.0:
        if determinant < -determinant_tolerance:
            reason = "significantly negative"
        elif determinant < 0.0:
            reason = "slightly negative, within diagnostic tolerance"
        else:
            reason = "zero"

        raise _TwissNonPhysicalError(
            f"The fitted covariance determinant is {reason}: "
            f"det={determinant:.16e}; "
            f"A*C={var_x0 * var_xp0:.16e}; "
            f"B**2={cov_x_xp0**2:.16e}."
        )

    if var_x0 <= 0.0 or var_xp0 <= 0.0:
        raise _TwissNonPhysicalError(
            "The fitted covariance matrix is not positive definite: "
            f"var_x0={var_x0:.16e}, "
            f"var_xp0={var_xp0:.16e}."
        )

    emittance = float(np.sqrt(determinant))

    beta = var_x0 / emittance
    alpha = -cov_x_xp0 / emittance
    gamma = var_xp0 / emittance

    fitted_variance_x_mm2 = (
        design_matrix
        @ fit_parameters
    )

    fitted_sigma_x_mm = np.sqrt(
        np.maximum(
            fitted_variance_x_mm2,
            0.0,
        )
    )

    residuals_variance_mm2 = (
        measured_variance_x_mm2
        - fitted_variance_x_mm2
    )

    degrees_of_freedom = (
        measured_variance_x_mm2.size - 3
    )

    if weights is not None and use_weighted_fit:
        chi2 = float(
            np.sum(
                weights
                * residuals_variance_mm2 ** 2
            )
        )
    else:
        chi2 = float(
            np.sum(
                residuals_variance_mm2 ** 2
            )
        )

    if degrees_of_freedom > 0:
        reduced_chi2 = chi2 / degrees_of_freedom
    else:
        reduced_chi2 = np.nan

    print("\n" + "=" * 72)
    print("TWISS RECONSTRUCTION FROM SPATIAL SIGMAS")
    print("=" * 72)
    print(f"Reference origin z0: {float(z_origin_mm):.6g} mm")
    print(
        "Covariance matrix at origin:"
    )
    print(covariance_origin)
    print(f"det(Sigma_0): {determinant:.10g}")
    print(f"Geometric emittance: {emittance:.10g} mm*mrad")
    print(f"alpha: {alpha:.10g}")
    print(f"beta:  {beta:.10g} mm/mrad")
    print(f"gamma: {gamma:.10g} mrad/mm")
    print("=" * 72)

    return {
        "covariance_origin": covariance_origin,
        "emittance": emittance,
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma),
        "determinant": determinant,
        "z_origin_mm": float(z_origin_mm),
        "z_positions_mm": z_positions_mm,
        "drift_lengths_mm": drift_lengths_mm,
        "drift_lengths_effective_mm": drift_lengths_effective,
        "measured_sigma_x_mm": sigma_x_mm,
        "measured_variance_x_mm2": (
            measured_variance_x_mm2
        ),
        "fitted_variance_x_mm2": (
            fitted_variance_x_mm2
        ),
        "fitted_sigma_x_mm": fitted_sigma_x_mm,
        "residuals_variance_mm2": (
            residuals_variance_mm2
        ),
        "design_matrix": design_matrix,
        "fit_parameters": fit_parameters,
        "covariance_parameters": covariance_parameters,
        "chi2": chi2,
        "degrees_of_freedom": degrees_of_freedom,
        "reduced_chi2": reduced_chi2,
    }


def as_1d_finite_array(
    name,
    values,
):
    """
    Validate and convert to a 1D finite array.

    Args:
        name: Name used in error messages.
        values: Input values.

    Returns:
        Array.
    """

    array = np.asarray(
        values,
        dtype=float,
    )

    if array.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional."
        )

    if array.size < 3:
        raise ValueError(
            f"{name} must contain at least three values."
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            f"{name} contains non-finite values."
        )

    return array


def theoretical_twiss_dict(
    alpha,
    beta,
    emittance,
):
    """
    Twiss/covariance dict from theoretical alpha, beta and emittance.

    Args:
        alpha: Twiss alpha.
        beta: Twiss beta (mm/mrad).
        emittance: See the function body; the default is shown below.

    Returns:
        Dict.
    """

    alpha = float(alpha)
    beta = float(beta)
    emittance = float(emittance)

    if beta <= 0.0:
        raise ValueError(
            "Theoretical beta must be positive."
        )

    if emittance <= 0.0:
        raise ValueError(
            "Theoretical emittance must be positive."
        )

    gamma = (
        1.0
        + alpha ** 2
    ) / beta

    covariance_origin = emittance * np.array(
        [
            [beta, -alpha],
            [-alpha, gamma],
        ],
        dtype=float,
    )

    return {
        "covariance_origin": covariance_origin,
        "emittance": emittance,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "determinant": float(
            np.linalg.det(covariance_origin)
        ),
    }


def read_multilevel_column(
    dataframe,
    method_name,
    observable_name,
):
    """
    Extract a column from MultiIndex or flattened column names.

    Args:
        dataframe: See the function body; the default is shown below.
        method_name: See the function body; the default is shown below.
        observable_name: See the function body; the default is shown below.

    Returns:
        NumPy array.
    """

    if not isinstance(
        dataframe,
        pd.DataFrame,
    ):
        raise TypeError(
            "dataframe must be a pandas DataFrame."
        )

    requested_tuple = (
        method_name,
        observable_name,
    )

    if isinstance(
        dataframe.columns,
        pd.MultiIndex,
    ):
        if requested_tuple not in dataframe.columns:
            raise KeyError(
                f"Column {requested_tuple!r} was not found. "
                f"Available columns: {list(dataframe.columns)}"
            )

        return dataframe[
            requested_tuple
        ].to_numpy(dtype=float)

    candidates = [
        requested_tuple,
        f"{method_name} | {observable_name}",
        f"{method_name} - {observable_name}",
        f"{method_name}_{observable_name}",
        f"{method_name} {observable_name}",
    ]

    for candidate in candidates:
        if candidate in dataframe.columns:
            return dataframe[
                candidate
            ].to_numpy(dtype=float)

    raise KeyError(
        f"Could not find a column for method={method_name!r}, "
        f"observable={observable_name!r}. "
        f"Available columns: {list(dataframe.columns)}"
    )


def twiss_result_to_row(scenario, plane, twiss_result):
    """
    Convert a Twiss result to a table row.

    Args:
        scenario: See the function body; the default is shown below.
        plane: Transverse plane ('x' / 'y', or 'xp' / 'yp' for the angular model).
        twiss_result: See the function body; the default is shown below.

    Returns:
        Dict.
    """
    return {
        "Scenario": scenario,
        "Plane": plane,
        "Emittance [mm*mrad]": twiss_result["emittance"],
        "Alpha": twiss_result["alpha"],
        "Beta [mm/mrad]": twiss_result["beta"],
        "Gamma [mrad/mm]": twiss_result["gamma"],
        "Status": twiss_result.get("status", "valid"),
        "Diagnostic": twiss_result.get("diagnostic", ""),
    }


def build_emittance_reconstruction_comparison(
    *,
    z_origin_mm,
    positions_scoring_mm,
    sigma_measured_x_mm,
    sigma_measured_y_mm,
    sigma_difference_squares_x_mm,
    sigma_difference_squares_y_mm,
    sigma_deconvolution_x_mm,
    sigma_deconvolution_y_mm,
    sigma_state_space_x_mm,
    sigma_state_space_y_mm,
    theoretical_alpha_x,
    theoretical_beta_x,
    theoretical_emittance_x,
    theoretical_alpha_y,
    theoretical_beta_y,
    theoretical_emittance_y,
):
    """
    Reconstruct the origin Twiss parameters from several sigma(z) scenarios (theory, measured, difference of squares, deconvolution, state space).

    Args:
        z_origin_mm: Origin plane [mm] for the Twiss reconstruction.
        positions_scoring_mm: Scoring-surface positions [mm], in beam order.
        sigma_measured_x_mm: Standard deviation (units as in the name/context).
        sigma_measured_y_mm: Standard deviation (units as in the name/context).
        sigma_difference_squares_x_mm: Standard deviation (units as in the name/context).
        sigma_difference_squares_y_mm: Standard deviation (units as in the name/context).
        sigma_deconvolution_x_mm: Standard deviation (units as in the name/context).
        sigma_deconvolution_y_mm: Standard deviation (units as in the name/context).
        sigma_state_space_x_mm: Standard deviation (units as in the name/context).
        sigma_state_space_y_mm: Standard deviation (units as in the name/context).
        theoretical_alpha_x: See the function body; the default is shown below.
        theoretical_beta_x: See the function body; the default is shown below.
        theoretical_emittance_x: See the function body; the default is shown below.
        theoretical_alpha_y: See the function body; the default is shown below.
        theoretical_beta_y: See the function body; the default is shown below.
        theoretical_emittance_y: See the function body; the default is shown below.

    Returns:
        Dict with the comparison table and per-scenario results.
    """

    positions_scoring_mm = as_1d_finite_array(
        "positions_scoring_mm",
        positions_scoring_mm,
    )

    sigma_measured_x_mm = as_1d_finite_array(
        "sigma_measured_x_mm",
        sigma_measured_x_mm,
    )

    sigma_measured_y_mm = as_1d_finite_array(
        "sigma_measured_y_mm",
        sigma_measured_y_mm,
    )

    sigma_difference_squares_x_mm = as_1d_finite_array(
        "sigma_difference_squares_x_mm",
        sigma_difference_squares_x_mm,
    )

    sigma_difference_squares_y_mm = as_1d_finite_array(
        "sigma_difference_squares_y_mm",
        sigma_difference_squares_y_mm,
    )

    sigma_deconvolution_x_mm = as_1d_finite_array(
        "sigma_deconvolution_x_mm",
        sigma_deconvolution_x_mm,
    )

    sigma_deconvolution_y_mm = as_1d_finite_array(
        "sigma_deconvolution_y_mm",
        sigma_deconvolution_y_mm,
    )

    sigma_state_space_x_mm = as_1d_finite_array(
        "sigma_state_space_x_mm",
        sigma_state_space_x_mm,
    )

    sigma_state_space_y_mm = as_1d_finite_array(
        "sigma_state_space_y_mm",
        sigma_state_space_y_mm,
    )

    all_series = {
        "measured x": sigma_measured_x_mm,
        "measured y": sigma_measured_y_mm,
        "difference of squares x": (
            sigma_difference_squares_x_mm
        ),
        "difference of squares y": (
            sigma_difference_squares_y_mm
        ),
        "deconvolution x": sigma_deconvolution_x_mm,
        "deconvolution y": sigma_deconvolution_y_mm,
        "state space x": sigma_state_space_x_mm,
        "state space y": sigma_state_space_y_mm,
    }

    for name, sigma_values in all_series.items():
        if sigma_values.size != positions_scoring_mm.size:
            raise ValueError(
                f"{name} has {sigma_values.size} entries, but "
                f"positions_scoring_mm has "
                f"{positions_scoring_mm.size}."
            )

    print("\n--- INPUT SIGMAS BEFORE TWISS RECONSTRUCTION ---")

    sigma_input_diagnostics = pd.DataFrame({
        "z_mm": positions_scoring_mm,
        "measured_x_mm": sigma_measured_x_mm,
        "difference_squares_x_mm": sigma_difference_squares_x_mm,
        "deconvolution_x_mm": sigma_deconvolution_x_mm,
        "state_space_x_mm": sigma_state_space_x_mm,
        "measured_y_mm": sigma_measured_y_mm,
        "difference_squares_y_mm": sigma_difference_squares_y_mm,
        "deconvolution_y_mm": sigma_deconvolution_y_mm,
        "state_space_y_mm": sigma_state_space_y_mm,
    })

    print(
        sigma_input_diagnostics.to_string(
            index=False,
            float_format=lambda value: f"{value:.12e}",
        )
    )

    zero_indices = np.flatnonzero(
        sigma_difference_squares_x_mm == 0.0
    )

    if zero_indices.size:
        print(
            "\nExact zeros in difference-of-squares X at z [mm]:",
            positions_scoring_mm[zero_indices],
        )

    theoretical_x = theoretical_twiss_dict(
        alpha=theoretical_alpha_x,
        beta=theoretical_beta_x,
        emittance=theoretical_emittance_x,
    )

    theoretical_y = theoretical_twiss_dict(
        alpha=theoretical_alpha_y,
        beta=theoretical_beta_y,
        emittance=theoretical_emittance_y,
    )

    # These are the values of the dashed black drift curve
    # sampled exactly at the scoring surfaces.
    sigma_theoretical_drift_x_mm = twiss_drift_sigma(
        z_mm=positions_scoring_mm,
        alpha_ref=theoretical_alpha_x,
        beta_ref=theoretical_beta_x,
        emittance=theoretical_emittance_x,
        z_ref_mm=z_origin_mm,
    )

    sigma_theoretical_drift_y_mm = twiss_drift_sigma(
        z_mm=positions_scoring_mm,
        alpha_ref=theoretical_alpha_y,
        beta_ref=theoretical_beta_y,
        emittance=theoretical_emittance_y,
        z_ref_mm=z_origin_mm,
    )

    scenario_series = {
        "Theoretical linear drift": {
            "x": sigma_theoretical_drift_x_mm,
            "y": sigma_theoretical_drift_y_mm,
        },

        "Measured simulation": {
            "x": sigma_measured_x_mm,
            "y": sigma_measured_y_mm,
        },

        "Inverse difference of squares": {
            "x": sigma_difference_squares_x_mm,
            "y": sigma_difference_squares_y_mm,
        },

        "Inverse deconvolution": {
            "x": sigma_deconvolution_x_mm,
            "y": sigma_deconvolution_y_mm,
        },

        "Inverse state space": {
            "x": sigma_state_space_x_mm,
            "y": sigma_state_space_y_mm,
        },
    }

    scenario_results_x = {
        "Theoretical input": theoretical_x,
    }

    scenario_results_y = {
        "Theoretical input": theoretical_y,
    }

    for scenario_name, series in scenario_series.items():

        for plane, destination in (
            ("x", scenario_results_x),
            ("y", scenario_results_y),
        ):
            try:
                destination[scenario_name] = (
                    twiss_reconstruct_or_invalid(
                        z_positions_mm=positions_scoring_mm,
                        sigma_x_mm=series[plane],
                        z_origin_mm=z_origin_mm,
                    )
                )
                if not destination[scenario_name].get("valid", True):
                    print(
                        f"[TWISS NOT RECONSTRUCTIBLE] "
                        f"scenario={scenario_name}; plane={plane}; "
                        f"{destination[scenario_name]['diagnostic']}"
                    )

            except ValueError as exc:
                diagnostic_data = pd.DataFrame({
                    "z_mm": np.asarray(
                        positions_scoring_mm,
                        dtype=float,
                    ),
                    "sigma_mm": np.asarray(
                        series[plane],
                        dtype=float,
                    ),
                })

                raise ValueError(
                    f"\nScenario: {scenario_name}"
                    f"\nPlane: {plane}"
                    f"\nz_origin_mm: {z_origin_mm}"
                    f"\nInput data:\n"
                    f"{diagnostic_data.to_string(index=False)}"
                    f"\nOriginal error: {exc}"
                ) from exc

    rows = []

    ordered_scenarios = [
        "Theoretical input",
        "Theoretical linear drift",
        "Measured simulation",
        "Inverse difference of squares",
        "Inverse deconvolution",
        "Inverse state space",
    ]

    for scenario_name in ordered_scenarios:
        rows.append(
            twiss_result_to_row(
                scenario=scenario_name,
                plane="x-x'",
                twiss_result=scenario_results_x[
                    scenario_name
                ],
            )
        )

        rows.append(
            twiss_result_to_row(
                scenario=scenario_name,
                plane="y-y'",
                twiss_result=scenario_results_y[
                    scenario_name
                ],
            )
        )

    comparison_table = pd.DataFrame(rows)

    return {
        "comparison_table": comparison_table,
        "scenario_results_x": scenario_results_x,
        "scenario_results_y": scenario_results_y,
        "sigma_series": {
            "z_positions_mm": positions_scoring_mm,
            "Theoretical linear drift": {
                "x": sigma_theoretical_drift_x_mm,
                "y": sigma_theoretical_drift_y_mm,
            },
            "Measured simulation": {
                "x": sigma_measured_x_mm,
                "y": sigma_measured_y_mm,
            },
            "Inverse difference of squares": {
                "x": sigma_difference_squares_x_mm,
                "y": sigma_difference_squares_y_mm,
            },
            "Inverse deconvolution": {
                "x": sigma_deconvolution_x_mm,
                "y": sigma_deconvolution_y_mm,
            },
            "Inverse state space": {
                "x": sigma_state_space_x_mm,
                "y": sigma_state_space_y_mm,
            },
        },
    }

########################################
# 16. Functions for export
########################################

def fig_to_png_bytes(fig):
    """
    Render a Matplotlib figure to PNG bytes (used for Streamlit frames and sliders).

    Args:
        fig: See the function body; the default is shown below.

    Returns:
        PNG bytes.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=90, bbox_inches='tight')
    buf.seek(0)
    png_bytes = buf.getvalue()
    buf.close()
    plt.close(fig)
    return png_bytes

def build_scatterers_csv_export(export_table_scatterers):
    """
    Encode the scatterer table as UTF-8 CSV bytes for download.

    Args:
        export_table_scatterers: See the function body; the default is shown below.

    Returns:
        Bytes.
    """
    if not isinstance(export_table_scatterers, pd.DataFrame):
        raise TypeError(
            "export_table_scatterers deve essere un pandas DataFrame "
            "per l'esportazione CSV."
        )

    return export_table_scatterers.to_csv(
        index=False
    ).encode("utf-8")

def svp_column(table, group, quantity):
    """
    Select a numeric column of a comparison table by group and quantity.

    Args:
        table: DataFrame table.
        group: See the function body; the default is shown below.
        quantity: See the function body; the default is shown below.

    Returns:
        NumPy array.
    """
    matches = [c for c in table.columns
               if isinstance(c, tuple) and c[-2:] == (group, quantity)]
    if len(matches) != 1:
        raise KeyError(f"Expected exactly one column {(group, quantity)!r}; found {matches}")
    return pd.to_numeric(table[matches[0]], errors="coerce").to_numpy(float)


def svp_methods(table, inverse=False):
    """
    Extract the forward-method sigma columns (x, y) from a table.

    Args:
        table: DataFrame table.
        inverse: See the function body; the default is shown below. Default: False.

    Returns:
        Dict {method: {plane: array}}.
    """
    groups = ({"Difference of squares": "FROM DIFFERENCE OF SQUARES",
               "Deconvolution": "FROM DECONVOLUTION"} if inverse else
              {"Sum of squares": "FROM SUM OF SQUARES",
               "Convolution": "FROM CONVOLUTION",
               "State space": "FROM STATE SPACE"})
    if inverse:
        available = {c[-2] for c in table.columns if isinstance(c, tuple)}
        groups["Inverse state space"] = (
            "FROM INVERSE STATE SPACE" if "FROM INVERSE STATE SPACE" in available
            else "FROM STATE SPACE")
    return {name: {p: svp_column(table, group, f"STD in {p} (mm)")
                   for p in ("x", "y")} for name, group in groups.items()}


def svp_build_profile_figures(
    surface_data,
    z_cm,
    direct_table,
    *,
    inverse_table=None,
    label,
    profile_pdf_store=None,
):
    """
    Build forward-only spatial profile figures per scoring surface (histograms, Gaussian fits and forward sigma predictions).

    Args:
        surface_data: See the function body; the default is shown below.
        z_cm: Position along the beam line.
        direct_table: See the function body; the default is shown below.
        inverse_table: See the function body; the default is shown below. Default: None.
        label: Text label of the dataset (logs and plot titles).
        profile_pdf_store: Optional store for the profile PDFs. Default: None.

    Returns:
        List of profile dicts (z_cm, figures).
    """

    # Accepted for compatibility with the existing calls.
    # Inverse profiles and Wiener PDFs are not displayed.
    del inverse_table, profile_pdf_store

    z = np.asarray(
        z_cm,
        dtype=float,
    )

    if (
        z.ndim != 1
        or z.size < 2
        or not np.all(np.isfinite(z))
        or np.unique(z).size != z.size
    ):
        raise ValueError(
            f"{label}: provide unique finite positions "
            "including the baseline row."
        )

    direct_methods = svp_methods(
        direct_table,
    )

    for method_name, result in direct_methods.items():
        for plane in ("x", "y"):
            values = np.asarray(
                result[plane],
                dtype=float,
            )

            if values.shape != z.shape:
                raise ValueError(
                    f"{label}: sigma values for "
                    f"'{method_name}', plane {plane}, "
                    "do not match the scoring positions."
                )

    surfaces = pd.to_numeric(
        surface_data["scoring_surface"],
        errors="coerce",
    ).to_numpy(dtype=float)

    method_styles = (
        ("#d62728", "-"),    # Sum of squares
        ("#2ca02c", "--"),   # Convolution
        ("#3d50f7", ":"),    # State space
    )

    profiles = []

    for index in np.argsort(z):
        position = float(z[index])

        surface_indices = np.flatnonzero(
            np.isclose(
                surfaces,
                position,
                rtol=0.0,
                atol=1.0e-9,
            )
        )

        frame = surface_data.iloc[
            surface_indices
        ].copy()

        if frame.empty:
            # The source row may not have recorded particle data.
            if index == 0:
                continue

            raise ValueError(
                f"{label}: no selected data "
                f"at z={position:g} cm."
            )

        # Same width and nominal height per row as the
        # integral histograms, which use figsize=(17, 24)
        # for three rows.
        figure, axes = plt.subplots(
            1,
            2,
            figsize=(17, 8),
        )

        try:
            configs = (
                (
                    axes[0],
                    "x",
                    "x - coordinate",
                    "Distribution of X",
                    "X [mm]",
                    "blue",
                    "x data",
                ),
                (
                    axes[1],
                    "y",
                    "y - coordinate",
                    "Distribution of Y",
                    "Y [mm]",
                    "green",
                    "y data",
                ),
            )

            for (
                ax,
                plane,
                column,
                title,
                xlabel,
                histogram_color,
                data_label,
            ) in configs:
                values = pd.to_numeric(
                    frame[column],
                    errors="coerce",
                ).to_numpy(dtype=float)

                values = values[
                    np.isfinite(values)
                ]

                if (
                    values.size < 5
                    or np.ptp(values) <= 0.0
                ):
                    raise ValueError(
                        f"{label}: insufficient or constant "
                        f"{plane} data at z={position:g} cm."
                    )

                # Same automatic binning function used by
                # the integral histograms.
                binning = make_auto_binning_from_dataframe(
                    frame,
                    column=column,
                )

                (
                    xfit,
                    yfit,
                    nfit,
                    mu,
                    sigma_fit,
                    _,
                ) = gaussian_model(
                    frame,
                    column=column,
                    binning=binning,
                    withbaseline=False,
                )

                if (
                    not np.all(
                        np.isfinite(
                            [nfit, mu, sigma_fit]
                        )
                    )
                    or nfit <= 0.0
                    or sigma_fit <= 0.0
                ):
                    raise ValueError(
                        f"{label}: invalid Gaussian fit "
                        f"at z={position:g} cm, plane {plane}."
                    )

                counts, _, _ = ax.hist(
                    values,
                    bins=binning["edges"],
                    density=False,
                    color=histogram_color,
                    alpha=0.7,
                    label=data_label,
                )

                ax.plot(
                    xfit,
                    yfit,
                    color="red",
                    linewidth=2,
                    label="Gaussian fit",
                )

                ymax = max(
                    float(np.max(counts)),
                    float(np.max(yfit)),
                    1.0,
                )

                for (
                    (method_name, result),
                    (color, linestyle),
                ) in zip(
                    direct_methods.items(),
                    method_styles,
                ):
                    sigma_prediction = float(
                        result[plane][index]
                    )

                    if (
                        not np.isfinite(sigma_prediction)
                        or sigma_prediction <= 0.0
                    ):
                        warnings.warn(
                            f"{label}, z={position:g} cm, "
                            f"plane {plane}: cannot draw "
                            f"'{method_name}' with "
                            f"sigma={sigma_prediction}."
                        )
                        continue

                    predicted_counts = gaussian_model_counts(
                        xfit,
                        float(nfit),
                        float(mu),
                        sigma_prediction,
                        0.0,
                        float(binning["bin_width"]),
                    )

                    ax.plot(
                        xfit,
                        predicted_counts,
                        color=color,
                        linestyle=linestyle,
                        linewidth=2,
                        label=(
                            f"{method_name}: "
                            f"sigma={sigma_prediction:.4g} mm"
                        ),
                    )

                    ymax = max(
                        ymax,
                        float(np.max(predicted_counts)),
                    )

                # Match the integral histogram styling:
                # default fonts for titles, labels, ticks and legend.
                ax.set_title(title, fontsize=22, fontweight="bold")
                ax.set_xlabel(xlabel, fontsize=16, fontweight="bold")
                ax.set_ylabel("Counts", fontsize=16, fontweight="bold")

                ax.grid(
                    axis="y",
                    alpha=0.5,
                )

                ax.legend()

                ax.set_xlim(
                    float(binning["edges"][0]),
                    float(binning["edges"][-1]),
                )

                # Same 10% upper margin, extended to include
                # all forward prediction curves.
                ax.set_ylim(
                    0.0,
                    1.10 * ymax,
                )

            figure.suptitle(
                "Forward prediction regarding the scoring surface "
                f"at {position:g} cm in {label}",
                fontsize=22,
                fontweight="bold"
            )

            figure.tight_layout(
                rect=[0, 0.03, 1, 0.95],
            )

        except Exception:
            plt.close(figure)
            raise

        # Keep the Figure object for Streamlit without leaving
        # it registered as an open pyplot figure.
        plt.close(figure)

        profiles.append({
            "z_cm": position,
            "figure": figure,
        })

    return profiles


def svp_build_validation(
    surface_data, z_cm, direct_table, *, label,
    inverse_table=None, inverse_reference=None,
    inverse_reference_label=None, absolute_error=False,
    error_plane="x", error_atol=1.0e-12,
    small_change_threshold_mm=0.1,
    comparison_method=None, reconstruction_method=None,
):
    """
    Build the validation figures: relative error, method comparison and signed dimensional error.

    Args:
        surface_data: See the function body; the default is shown below.
        z_cm: Position along the beam line.
        direct_table: See the function body; the default is shown below.
        label: Text label of the dataset (logs and plot titles).
        inverse_table: See the function body; the default is shown below. Default: None.
        inverse_reference: See the function body; the default is shown below. Default: None.
        inverse_reference_label: See the function body; the default is shown below. Default: None.
        absolute_error: See the function body; the default is shown below. Default: False.
        error_plane: See the function body; the default is shown below. Default: 'x'.
        error_atol: See the function body; the default is shown below. Default: 1e-12.
        small_change_threshold_mm: Value in mm. Default: 0.1.
        comparison_method: See the function body; the default is shown below. Default: None.
        reconstruction_method: See the function body; the default is shown below. Default: None.

    Returns:
        Dict of figures and tables.
    """

    del (surface_data, inverse_reference, inverse_reference_label,
         comparison_method, reconstruction_method)
    if absolute_error:
        warnings.warn(
            "absolute_error is ignored in the three-panel figure: "
            "both error panels retain the residual signs.",
            stacklevel=2,
        )

    z = np.asarray(z_cm, dtype=float)
    threshold = float(small_change_threshold_mm)
    if (z.ndim != 1 or z.size < 2 or not np.all(np.isfinite(z))
            or np.unique(z).size != z.size):
        raise ValueError(f"{label}: provide unique finite positions, source first.")
    if error_plane not in ("x", "y"):
        raise ValueError("error_plane must be 'x' or 'y'.")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("small_change_threshold_mm must be positive and finite.")
    if inverse_table is None:
        raise ValueError(f"{label}: inverse_table is required.")
    if len(direct_table) != z.size or len(inverse_table) != z.size:
        raise ValueError(f"{label}: tables and z_cm must have the same row count.")

    def vector(values, name):
        array = np.squeeze(np.asarray(values, dtype=float))
        if array.ndim != 1 or array.size != z.size:
            raise ValueError(f"{label}: incompatible sigma vector for {name}.")
        return array

    measured = vector(
        svp_column(direct_table, "FROM INTEGRAL DATASET",
                    f"STD in {error_plane} (mm)"),
        "measured sigma",
    )
    sigma_0 = float(measured[0])
    if not np.isfinite(sigma_0) or sigma_0 < 0:
        raise ValueError(f"{label}: invalid source/reference sigma.")

    order = np.argsort(z)
    error_order = order[order != 0]
    downstream = np.arange(z.size) != 0
    measured_valid = np.isfinite(measured) & (measured >= 0)
    change = measured - sigma_0
    if not np.isfinite(error_atol) or error_atol < 0:
        raise ValueError("error_atol must be finite and non-negative.")
    at_boundary = np.isclose(change, threshold, rtol=0, atol=error_atol)
    low = downstream & measured_valid & ((change < threshold) | at_boundary)
    high = downstream & measured_valid & (change > threshold) & ~at_boundary

    def lighten(color):
        return tuple(0.6 * np.asarray(to_rgb(color)) + 0.4)

    red, green, blue = "#d62728", "#2ca02c", "#3d50f7"
    specs = (
        (False, "Sum of squares", red, "o", "-"),
        (True, "Difference of squares", lighten(red), "o", "-"),

        (False, "Convolution", green, "^", "--"),
        (True, "Deconvolution", lighten(green), "^", "--"),

        (False, "State space", blue, "v", ":"),
        (True, "Inverse state space", lighten(blue), "v", ":"),
    )
    forward = svp_methods(direct_table)
    backward = svp_methods(inverse_table, inverse=True)
    curves = []
    for inverse, name, color, marker, linestyle in specs:
        methods = backward if inverse else forward
        estimate = vector(methods[name][error_plane], name)
        estimate_valid = np.isfinite(estimate) & (estimate >= 0)
        residual = estimate - sigma_0 if inverse else measured - estimate
        finite_residual = np.isfinite(residual)
        valid = estimate_valid & measured_valid & finite_residual
        dimensional = np.full(z.size, np.nan)
        relative = np.full(z.size, np.nan)
        dimensional[low & valid] = residual[low & valid]
        np.divide(100.0 * residual, change, out=relative, where=high & valid)
        curves.append({
            "name": name,
            "color": color,
            "marker": marker,
            "linestyle": linestyle,
            "sigma": np.where(estimate_valid, estimate, np.nan),
            "absolute": dimensional,
            "relative": relative,
        })

    fig, axes = plt.subplots(
        3, 1, figsize=(13, 12), sharex=True,
        gridspec_kw={"height_ratios": [1, 2.2, 1], "hspace": 0.10},
    )
    if hasattr(fig, "set_layout_engine"):
        fig.set_layout_engine("none")
    else:
        fig.set_tight_layout(False)
    ax_rel, ax_methods, ax_abs = axes
    for curve in curves:
        style = dict(
            color=curve["color"],
            marker=curve["marker"],
            linestyle=curve["linestyle"],
            markersize=6,
        )

        ax_methods.plot(
            z[order],
            curve["sigma"][order],
            linewidth=2.5,
            **style,
        )

        ax_rel.plot(
            z[error_order],
            curve["relative"][error_order],
            linewidth=1.8,
            **style,
        )

        ax_abs.plot(
            z[error_order],
            curve["absolute"][error_order],
            linewidth=1.8,
            **style,
        )
    measured_color, reference_color = "#222222", lighten("#222222")
    ax_methods.plot(
        z[order], np.where(measured_valid, measured, np.nan)[order],
        color=measured_color, marker="o", linewidth=2.5, markersize=6,
        zorder=5,
    )
    ax_methods.plot(z[order], np.full(z.size, sigma_0),
                    color=reference_color, linestyle="--", linewidth=2.5)

    for axis in axes:
        axis.grid(alpha=0.3)
        axis.tick_params(axis="both", labelsize=11)
    for axis, key, text in (
        (ax_rel, "relative", "No eligible finite points for relative error"),
        (ax_abs, "absolute", "No eligible finite points for absolute error"),
    ):
        axis.axhline(0, color="0.55", linestyle=":", linewidth=1)
        if not any(np.any(np.isfinite(c[key])) for c in curves):
            axis.text(0.5, 0.5, text, transform=axis.transAxes,
                      ha="center", va="center", color="0.4")

    ax_rel.set_ylabel("Relative error [%]", fontsize=16, fontweight="bold")
    ax_methods.set_ylabel(r"$\sigma$ [mm]", fontsize=16, fontweight="bold")
    ax_abs.set_ylabel("Absolute error [mm]", fontsize=16, fontweight="bold")
    ax_abs.set_xlabel("Scoring position z [cm]", fontsize=16, fontweight="bold")
    ax_abs.set_xticks(z[order])
    ax_rel.tick_params(axis="x", labelbottom=False)
    ax_methods.tick_params(axis="x", labelbottom=False)

    threshold_label = f"{threshold:g} mm"
    ax_rel.text(0.01, 0.95,
                rf"$\sigma_m-\sigma_0 >$ {threshold_label}",
                transform=ax_rel.transAxes, va="top", fontsize=16, fontweight="bold")
    ax_abs.text(0.01, 0.95,
                rf"$\sigma_m-\sigma_0 \leq$ {threshold_label}",
                transform=ax_abs.transAxes, va="top", fontsize=16, fontweight="bold")
    fig.suptitle(f"{label} - prediction and reconstruction - "
                 f"{error_plane.upper()} plane", fontsize=22, y=0.985, fontweight="bold")
    handles = [
        Line2D(
            [],
            [],
            color=c["color"],
            marker=c["marker"],
            linestyle=c["linestyle"],
            linewidth=2,
            label=c["name"],
        )
        for c in curves
    ]
    handles.extend([
        Line2D([], [], color=measured_color, marker="o", linewidth=2,
               label=r"Measured $\sigma_m$"),
        Line2D([], [], color=reference_color, linestyle="--", linewidth=2,
               label=r"Reference $\sigma_0$"),
    ])
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955),
               ncol=4, fontsize=16, frameon=False)
    fig.subplots_adjust(top=0.875, bottom=0.07, left=0.105, right=0.98)
    return fig

########################################
# 17. Functions for intermediate energies analysis
########################################

def validate_scatterer_table(scatterer_table):
    """
    Validate the scatterer table. An empty table is valid and means no scatterers.

    Args:
        scatterer_table: Table of scatterers (component, kind, positions, sigmas).

    Returns:
        Validated DataFrame.
    """

    if scatterer_table is None:
        table = pd.DataFrame(
            columns=SCATTERER_COLUMNS
        )
    else:
        table = pd.DataFrame(
            scatterer_table
        ).copy()

    # An empty table is a valid "no scatterers" configuration.
    if table.empty:
        empty_table = pd.DataFrame(
            {
                "component": pd.Series(
                    dtype=str,
                ),
                "name": pd.Series(
                    dtype=str,
                ),
                "kind": pd.Series(
                    dtype=str,
                ),
                "z_mm": pd.Series(
                    dtype=float,
                ),
                "z_start_mm": pd.Series(
                    dtype=float,
                ),
                "z_end_mm": pd.Series(
                    dtype=float,
                ),
                "sigma_xp": pd.Series(
                    dtype=float,
                ),
                "sigma_yp": pd.Series(
                    dtype=float,
                ),
            }
        )

        return empty_table[
            SCATTERER_COLUMNS
        ]

    missing = [
        name
        for name in SCATTERER_COLUMNS
        if name not in table.columns
    ]

    if missing:
        raise ValueError(
            "Scatterer table is missing columns: "
            f"{missing}"
        )

    table = table[
        SCATTERER_COLUMNS
    ].copy()

    table["component"] = (
        table["component"]
        .astype(str)
        .str.strip()
    )

    table["name"] = (
        table["name"]
        .astype(str)
        .str.strip()
    )

    table["kind"] = (
        table["kind"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    allowed = {
        "point",
        "distributed_total",
        "distributed_rate",
    }

    bad = sorted(
        set(
            table.loc[
                ~table["kind"].isin(allowed),
                "kind",
            ]
        )
    )

    if bad:
        raise ValueError(
            f"Unsupported scatterer kind(s): {bad}"
        )

    numeric_columns = (
        "z_mm",
        "z_start_mm",
        "z_end_mm",
        "sigma_xp",
        "sigma_yp",
    )

    for column in numeric_columns:
        table[column] = pd.to_numeric(
            table[column],
            errors="coerce",
        )

    for _, row in table.iterrows():
        if not row["component"] or not row["name"]:
            raise ValueError(
                "Every scatterer requires "
                "component and name."
            )

        if row["kind"] == "point":
            if not np.isfinite(row["z_mm"]):
                raise ValueError(
                    f"Point scatterer "
                    f"'{row['name']}' requires z_mm."
                )

        else:
            if (
                not np.isfinite(
                    row["z_start_mm"]
                )
                or not np.isfinite(
                    row["z_end_mm"]
                )
            ):
                raise ValueError(
                    f"Distributed scatterer "
                    f"'{row['name']}' requires "
                    "z_start_mm and z_end_mm."
                )

            if (
                row["z_end_mm"]
                <= row["z_start_mm"]
            ):
                raise ValueError(
                    f"Distributed scatterer "
                    f"'{row['name']}' requires "
                    "z_end_mm > z_start_mm."
                )

        if (
            not np.isfinite(
                row["sigma_xp"]
            )
            or not np.isfinite(
                row["sigma_yp"]
            )
        ):
            raise ValueError(
                f"Scatterer '{row['name']}' requires "
                "finite sigma_xp and sigma_yp."
            )

        if (
            row["sigma_xp"] < 0.0
            or row["sigma_yp"] < 0.0
        ):
            raise ValueError(
                f"Scatterer '{row['name']}' "
                "cannot have negative sigma."
            )

    return table


def build_selected_scatterer_model(scatterer_table, selected_components, plane):
    """
    Build the scatterer model (point-like and distributed contributions) for a selection of components and one plane.

    Args:
        scatterer_table: Table of scatterers (component, kind, positions, sigmas).
        selected_components: Selected scatterer component names.
        plane: Transverse plane ('x' / 'y', or 'xp' / 'yp' for the angular model).

    Returns:
        Model dict.
    """
    if plane not in {"xp", "yp"}:
        raise ValueError("plane must be 'xp' or 'yp'.")

    table = validate_scatterer_table(scatterer_table)
    selected_components = set(selected_components)
    selected = table.loc[table["component"].isin(selected_components)].copy()
    sigma_column = "sigma_xp" if plane == "xp" else "sigma_yp"

    point_rows = selected.loc[selected["kind"] == "point"].sort_values("z_mm")
    z_scatt = point_rows["z_mm"].to_numpy(dtype=float)
    sigma_scatt_angle = point_rows[sigma_column].to_numpy(dtype=float)

    distributed_segments = []
    distributed_rows = selected.loc[selected["kind"] != "point"].sort_values("z_start_mm")
    for _, row in distributed_rows.iterrows():
        z_start = float(row["z_start_mm"])
        z_end = float(row["z_end_mm"])
        sigma = float(row[sigma_column])
        if row["kind"] == "distributed_total":
            distributed_segments.append(
                build_distributed_segment_from_total_sigma(
                    z_start=z_start,
                    z_end=z_end,
                    sigma_total=sigma,
                )
            )
        else:
            distributed_segments.append((z_start, z_end, sigma))

    return {
        "plane": plane,
        "selected_components": sorted(selected_components),
        "selected_table": selected.reset_index(drop=True),
        "z_scatt": z_scatt,
        "sigma_scatt_angle": sigma_scatt_angle,
        "distributed_segments": distributed_segments,
    }


def build_models_for_both_planes(scatterer_table, selected_components):
    """
    Build scatterer models for both planes (x' and y').

    Args:
        scatterer_table: Table of scatterers (component, kind, positions, sigmas).
        selected_components: Selected scatterer component names.

    Returns:
        Dict {'xp': model, 'yp': model}.
    """
    return {
        "xp": build_selected_scatterer_model(scatterer_table, selected_components, "xp"),
        "yp": build_selected_scatterer_model(scatterer_table, selected_components, "yp"),
    }

class _TwissNonPhysicalError(ValueError):
    """
    Exception raised when a spatial-sigma reconstruction has no admissible covariance.
    """

import re
import sys

HISTOGRAM_N_BINS = None   # set by configure_histogram_binning(parameters)


def configure_histogram_binning(constant_parameters):
    """
    Set the common number of histogram bins (module variable `HISTOGRAM_N_BINS`) from the parameters. It must be called before `make_auto_binning_from_dataframe_light`.

    Args:
        constant_parameters: Parameter dict containing the integer `histogram_n_bins` (>= 2).

    Returns:
        None. Raises KeyError if `histogram_n_bins` is missing and ValueError if it is not an integer >= 2; prints the chosen value.
    """
    global HISTOGRAM_N_BINS

    if "histogram_n_bins" not in constant_parameters:
        raise KeyError(
            "Manca 'histogram_n_bins' nei constant_parameters."
        )

    n_bins = constant_parameters["histogram_n_bins"]

    if (
        isinstance(n_bins, bool)
        or not isinstance(n_bins, int)
        or n_bins < 2
    ):
        raise ValueError(
            "'histogram_n_bins' deve essere "
            "un numero intero maggiore o uguale a 2."
        )

    HISTOGRAM_N_BINS = n_bins

    print(
        "[INFO] Numero comune di bin degli istogrammi: "
        f"{HISTOGRAM_N_BINS}"
    )



def load_data_light(filepath, column_names, nRows=None):
    """
    Light-analysis version of `load_data`: reads a whitespace-separated simulation output file (.23 or .23.gz) into a DataFrame, optionally only the first rows. It prints [DEBUG] lines with the path and the result.

    Args:
        filepath: Path of the file (.23 or .23.gz).
        column_names: Column names of the file, in file order.
        nRows: Number of rows to read; None reads all rows. Default: None.

    Returns:
        DataFrame, or None if the file cannot be read (the error is printed).
    """
    path = Path(filepath)

    print(f"\n[DEBUG] Percorso ricevuto: {filepath}")
    print(f"[DEBUG] Percorso assoluto: {path.resolve()}")
    print(f"[DEBUG] File esistente: {path.is_file()}")

    try:
        df = pd.read_csv(
            path,
            sep=r"\s+",
            header=None,
            names=column_names,
            nrows=nRows,
        )
        print(f"[DEBUG] File caricato: {df.shape}")
        return df

    except Exception as e:
        print(f"[DEBUG] Tipo di errore: {type(e).__name__}")
        print(f"[DEBUG] Dettaglio: {e!r}")
        return None



def make_auto_binning_from_dataframe_light(
    df,
    column,
    *,
    low_percentile=0.1,
    high_percentile=99.9,
    padding_fraction=0.10,
    fine_grid_size=2048,
):
    """
    Light-analysis version of `make_auto_binning_from_dataframe`: the number of bins is the common `HISTOGRAM_N_BINS` (set by `configure_histogram_binning`); the range is the robust percentile range plus padding, always widened to contain all finite data.

    Args:
        df: DataFrame of particle rows or variations.
        column: Name of the column to bin.
        low_percentile: Lower percentile of the robust range, in [0, 100). Default: 0.1.
        high_percentile: Upper percentile of the robust range, in (0, 100]. Default: 99.9.
        padding_fraction: Padding added on both sides, as a fraction of the robust width. Default: 0.1.
        fine_grid_size: Number of points of the fine grid (integer >= 2). Default: 2048.

    Returns:
        Dict with column, range, nbins, edges, centers, bin_width, finegrid, finedx, data_min, data_max and protocol. Raises RuntimeError if the binning was not configured.
    """
    if HISTOGRAM_N_BINS is None:
        raise RuntimeError(
            "Binning non configurato. Chiamare "
            "configure_histogram_binning(constant_parameters) "
            "prima dell'analisi."
        )

    if not (
        0.0 <= low_percentile
        < high_percentile
        <= 100.0
    ):
        raise ValueError(
            "Percentiles must satisfy "
            "0 <= low_percentile < high_percentile <= 100."
        )

    if (
        not np.isfinite(padding_fraction)
        or padding_fraction < 0.0
    ):
        raise ValueError(
            "padding_fraction must be finite and non-negative."
        )

    if (
        isinstance(fine_grid_size, bool)
        or not isinstance(fine_grid_size, (int, np.integer))
        or fine_grid_size < 2
    ):
        raise ValueError(
            "fine_grid_size must be an integer of at least 2."
        )

    data = get_clean_data(
        df,
        column,
    )

    if data.size == 0:
        raise ValueError(
            f"Column {column!r} contains no finite values."
        )

    data_min = float(np.min(data))
    data_max = float(np.max(data))

    robust_min, robust_max = np.percentile(
        data,
        [low_percentile, high_percentile],
    )

    robust_min = float(robust_min)
    robust_max = float(robust_max)
    robust_width = robust_max - robust_min

    if (
        not np.isfinite(robust_width)
        or robust_width <= 1.0e-14
    ):
        centre = float(np.mean(data))

        half_width = max(
            abs(centre) * 0.05,
            1.0e-6,
        )

        robust_min = centre - half_width
        robust_max = centre + half_width
        robust_width = robust_max - robust_min

    padding = max(
        float(padding_fraction) * robust_width,
        1.0e-9,
    )

    xmin = min(
        data_min,
        robust_min - padding,
    )

    xmax = max(
        data_max,
        robust_max + padding,
    )

    if not np.isfinite(xmin) or not np.isfinite(xmax):
        raise ValueError(
            f"Non-finite binning range for column {column!r}."
        )

    if xmax <= xmin:
        centre = 0.5 * (xmin + xmax)

        half_width = max(
            abs(centre) * 0.05,
            1.0e-6,
        )

        xmin = centre - half_width
        xmax = centre + half_width

    nbins = HISTOGRAM_N_BINS

    edges = np.linspace(
        xmin,
        xmax,
        nbins + 1,
        dtype=float,
    )

    centers = 0.5 * (
        edges[:-1] + edges[1:]
    )

    finegrid = np.linspace(
        xmin,
        xmax,
        fine_grid_size,
        dtype=float,
    )

    return {
        "column": column,
        "range": (
            float(xmin),
            float(xmax),
        ),
        "nbins": nbins,
        "edges": edges,
        "centers": centers,
        "bin_width": float(
            edges[1] - edges[0]
        ),
        "finegrid": finegrid,
        "finedx": float(
            finegrid[1] - finegrid[0]
        ),
        "data_min": data_min,
        "data_max": data_max,
        "protocol": (
            "fixed_nbins_dynamic_range"
        ),
    }



def histogram_from_df_light(
    df,
    column,
    binning=None,
    **binning_params,
):
    """
    Build the binning (if not supplied) and the histogram of one DataFrame column; the same data are used for range, histogram and every later fit.

    Light-analysis copy of `histogram_from_df` (same code as the complete version). It is renamed because it depends on functions whose light versions differ from the complete ones.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe_light`; built automatically if None. Default: None.
        **binning_params: See the function body; the default is shown below.

    Returns:
        Dict from `histogram_from_data` plus `data` and `binning`.
    """

    if binning is None:
        binning = make_auto_binning_from_dataframe_light(
            df,
            column,
            **binning_params,
        )

    data = get_clean_data(
        df,
        column,
    )

    result = histogram_from_data(
        data,
        binning,
    )

    result["data"] = data
    result["binning"] = binning

    return result


def gaussian_model_light(
    df,
    column,
    binning=None,
    n_points=2048,
    withbaseline=False,
):
    """
    Fit a Gaussian (optionally with a constant baseline) to the histogram of a column by least squares on the counts.

    Light-analysis copy of `gaussian_model` (same code as the complete version). It is renamed because it depends on functions whose light versions differ from the complete ones.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe_light`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.
        withbaseline: Include a constant baseline in the fit. Default: False.

    Returns:
        (x_fit, y_fit, n_events, mu, sigma, baseline).
    """

    if binning is None:
        binning = make_auto_binning_from_dataframe_light(
            df,
            column,
        )

    histogram = histogram_from_df_light(
        df=df,
        column=column,
        binning=binning,
    )

    data = histogram["data"]
    hist = histogram["hist"]
    edges = histogram["edges"]
    centers = histogram["centers"]
    bin_width = histogram["bin_width"]

    xfit = np.linspace(
        edges[0],
        edges[-1],
        int(n_points),
    )

    if data.size < 5 or np.sum(hist) <= 0:
        mu = float(
            np.mean(data)
        ) if data.size else 0.0

        sigma = max(
            float(
                np.std(
                    data,
                    ddof=1,
                )
            )
            if data.size > 1
            else 0.0,
            1.0e-6,
        )

        yfit = np.zeros_like(
            xfit
        )

        return (
            xfit,
            yfit,
            float(data.size),
            mu,
            sigma,
            0.0,
        )

    n0 = float(
        np.sum(hist)
    )

    mu0 = float(
        np.mean(data)
    )

    sigma0 = max(
        float(
            np.std(
                data,
                ddof=1,
            )
        ),
        1.0e-6,
    )

    baseline0 = (
        float(np.min(hist))
        if withbaseline
        else 0.0
    )

    if withbaseline:

        def model(
            x,
            n_events,
            mu,
            sigma,
            baseline,
        ):
            return gaussian_model_counts(
                x,
                n_events,
                mu,
                sigma,
                baseline,
                bin_width,
            )

        p0 = (
            n0,
            mu0,
            sigma0,
            baseline0,
        )

        lower_bounds = (
            0.0,
            float(edges[0]),
            1.0e-9,
            0.0,
        )

        upper_bounds = (
            np.inf,
            float(edges[-1]),
            np.inf,
            np.inf,
        )

    else:

        def model(
            x,
            n_events,
            mu,
            sigma,
        ):
            return gaussian_model_counts(
                x,
                n_events,
                mu,
                sigma,
                0.0,
                bin_width,
            )

        p0 = (
            n0,
            mu0,
            sigma0,
        )

        lower_bounds = (
            0.0,
            float(edges[0]),
            1.0e-9,
        )

        upper_bounds = (
            np.inf,
            float(edges[-1]),
            np.inf,
        )

    margin = max(
        1.0e-12,
        1.0e-9
        * (
            edges[-1] - edges[0]
        ),
    )

    p0 = list(p0)

    p0[1] = float(
        np.clip(
            p0[1],
            edges[0] + margin,
            edges[-1] - margin,
        )
    )

    p0[2] = max(
        float(p0[2]),
        1.0e-9,
    )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore",
                OptimizeWarning,
            )

            popt, _ = curve_fit(
                model,
                centers,
                hist,
                p0=p0,
                bounds=(
                    lower_bounds,
                    upper_bounds,
                ),
                maxfev=50000,
            )

    except (
        RuntimeError,
        ValueError,
    ):
        popt = p0

    if withbaseline:
        n_fit, mu_fit, sigma_fit, baseline_fit = (
            map(float, popt)
        )
    else:
        n_fit, mu_fit, sigma_fit = map(
            float,
            popt,
        )
        baseline_fit = 0.0

    sigma_fit = max(
        abs(sigma_fit),
        1.0e-9,
    )

    yfit = gaussian_model_counts(
        xfit,
        n_fit,
        mu_fit,
        sigma_fit,
        baseline_fit,
        bin_width,
    )

    return (
        xfit,
        yfit,
        n_fit,
        mu_fit,
        sigma_fit,
        baseline_fit,
    )


def gaussian_curve_light(
    df,
    column,
    binning=None,
    n_points=2048,
    withbaseline=False,
):
    """
    Public wrapper of `gaussian_model`.

    Light-analysis copy of `gaussian_curve` (same code as the complete version). It is renamed because it depends on functions whose light versions differ from the complete ones.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe_light`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.
        withbaseline: Include a constant baseline in the fit. Default: False.

    Returns:
        Same tuple as `gaussian_model_light`.
    """

    return gaussian_model_light(
        df=df,
        column=column,
        binning=binning,
        n_points=n_points,
        withbaseline=withbaseline,
    )


def langau_curve_light(
    df,
    column,
    x_scale_factor=1.0,
    binning=None,
    n_points=2048,
):
    """
    Fit a Landau-Gaussian convolution (Langau) to the histogram of a column; the fit works in a scaled coordinate and results are converted back to physical units.

    Light-analysis copy of `langau_curve` (same code as the complete version). It is renamed because it depends on functions whose light versions differ from the complete ones.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        x_scale_factor: See the function body; the default is shown below. Default: 1.0.
        binning: Binning dict from `make_auto_binning_from_dataframe_light`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.

    Returns:
        (x_fit, y_fit, amplitude, mpv, xi, sigma).
    """

    if x_scale_factor <= 0.0:
        raise ValueError(
            "x_scale_factor must be positive."
        )

    if binning is None:
        binning = make_auto_binning_from_dataframe_light(
            df,
            column,
        )

    histogram = histogram_from_df_light(
        df=df,
        column=column,
        binning=binning,
    )

    data = histogram["data"]
    hist = histogram["hist"]
    edges = histogram["edges"]
    centers = histogram["centers"]
    bin_width = histogram["bin_width"]

    xfit = np.linspace(
        edges[0],
        edges[-1],
        int(n_points),
    )

    if data.size < 10 or np.sum(hist) <= 0:
        mpv = float(
            np.median(data)
        ) if data.size else 0.0

        sigma = max(
            float(
                np.std(
                    data,
                    ddof=1,
                )
            )
            if data.size > 1
            else 0.0,
            1.0e-6,
        )

        xi = max(
            0.30 * sigma,
            1.0e-6,
        )

        return (
            xfit,
            np.zeros_like(xfit),
            float(data.size),
            mpv,
            xi,
            sigma,
        )

    nonzero_mask = hist > 0.0

    xhist_physical = centers[
        nonzero_mask
    ]

    yhist = hist[
        nonzero_mask
    ]

    if xhist_physical.size < 5:
        mpv = float(
            np.median(data)
        )

        sigma = max(
            float(
                np.std(
                    data,
                    ddof=1,
                )
            ),
            1.0e-6,
        )

        xi = max(
            0.30 * sigma,
            1.0e-6,
        )

        return (
            xfit,
            np.zeros_like(xfit),
            float(np.sum(hist)),
            mpv,
            xi,
            sigma,
        )

    # Everything below is represented in scaled coordinates.
    xhist = (
        xhist_physical
        / float(x_scale_factor)
    )

    bin_width_scaled = (
        float(bin_width)
        / float(x_scale_factor)
    )

    xmin = float(
        edges[0]
        / float(x_scale_factor)
    )

    xmax = float(
        edges[-1]
        / float(x_scale_factor)
    )

    a0 = float(
        np.sum(yhist)
    )

    mpv0 = float(
        np.median(data)
        / float(x_scale_factor)
    )

    std0 = max(
        float(
            np.std(
                data,
                ddof=1,
            )
        )
        / float(x_scale_factor),
        1.0e-6,
    )

    xi0 = max(
        0.30 * std0,
        1.0e-6,
    )

    sigma0 = max(
        0.20 * std0,
        1.0e-6,
    )

    # Prevent initial MPV from landing on/outside a finite bound.
    margin = max(
        1.0e-9,
        1.0e-9
        * abs(xmax - xmin),
    )

    mpv0 = float(
        np.clip(
            mpv0,
            xmin + margin,
            xmax - margin,
        )
    )

    def langau_model(
        x,
        amplitude,
        mpv,
        xi,
        sigma,
    ):
        xi = max(
            abs(float(xi)),
            1.0e-12,
        )

        sigma = max(
            abs(float(sigma)),
            1.0e-12,
        )

        return (
            amplitude
            * langauss.pdf(
                x,
                landau_x_mpv=mpv,
                landau_xi=xi,
                gauss_sigma=sigma,
            )
            * bin_width_scaled
        )

    lower_bounds = np.array(
        [
            0.0,
            xmin,
            1.0e-9,
            1.0e-9,
        ],
        dtype=float,
    )

    upper_bounds = np.array(
        [
            np.inf,
            xmax,
            np.inf,
            np.inf,
        ],
        dtype=float,
    )

    p0 = np.array(
        [
            a0,
            mpv0,
            xi0,
            sigma0,
        ],
        dtype=float,
    )

    # Guarantee that all starting values lie in their valid bounds.
    p0[0] = max(
        p0[0],
        1.0e-12,
    )

    p0[1] = float(
        np.clip(
            p0[1],
            xmin + margin,
            xmax - margin,
        )
    )

    p0[2] = max(
        p0[2],
        1.0e-9,
    )

    p0[3] = max(
        p0[3],
        1.0e-9,
    )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore",
                OptimizeWarning,
            )

            popt, _ = curve_fit(
                langau_model,
                xhist,
                yhist,
                p0=p0,
                bounds=(
                    lower_bounds,
                    upper_bounds,
                ),
                maxfev=50000,
            )

    except (
        RuntimeError,
        ValueError,
    ):
        # A controlled fallback is preferable to interrupting
        # the whole simulation due to a single unstable fit.
        popt = p0

    amplitude_scaled, mpv_scaled, xi_scaled, sigma_scaled = map(
        float,
        popt,
    )

    amplitude = amplitude_scaled

    mpv = (
        mpv_scaled
        * float(x_scale_factor)
    )

    xi = (
        xi_scaled
        * float(x_scale_factor)
    )

    sigma = (
        sigma_scaled
        * float(x_scale_factor)
    )

    xfit_scaled = (
        xfit
        / float(x_scale_factor)
    )

    yfit = langau_model(
        xfit_scaled,
        amplitude_scaled,
        mpv_scaled,
        xi_scaled,
        sigma_scaled,
    )

    return (
        xfit,
        yfit,
        amplitude,
        mpv,
        xi,
        sigma,
    )


def theta_model_light(
    df,
    column,
    binning=None,
    n_points=2048,
):
    """
    Fit the theta distribution with a core plus a Rutherford-like tail.

    Light-analysis copy of `theta_model` (same code as the complete version). It is renamed because it depends on functions whose light versions differ from the complete ones.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe_light`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.

    Returns:
        (x_fit, y_fit, theta_peak, amplitude, tail_amplitude, sigma, cut1, cut2).
    """

    if binning is None:
        binning = make_auto_binning_from_dataframe_light(
            df,
            column,
        )

    histogram = histogram_from_df_light(
        df=df,
        column=column,
        binning=binning,
    )

    data = histogram["data"]
    hist = histogram["hist"]
    edges = histogram["edges"]
    centers = histogram["centers"]

    xfit = np.linspace(
        edges[0],
        edges[-1],
        int(n_points),
    )

    if data.size < 5 or np.sum(hist) <= 0:
        sigma = max(
            float(
                np.std(
                    data,
                    ddof=1,
                )
            )
            if data.size > 1
            else 0.0,
            1.0e-6,
        )

        return (
            xfit,
            np.zeros_like(xfit),
            0.0,
            0.0,
            0.0,
            sigma,
            0.0,
            0.0,
        )

    peak_index = int(
        np.argmax(hist)
    )

    theta_peak = float(
        centers[peak_index]
    )

    if theta_peak <= 0.0:
        positive_centers = centers[
            centers > 0.0
        ]

        theta_peak = (
            float(positive_centers[0])
            if positive_centers.size
            else 1.0e-6
        )

    cut1 = 1.8 * theta_peak
    cut2 = 2.5 * theta_peak

    mask = hist > 0.0

    xhist = centers[mask]
    yhist = hist[mask].astype(float)

    if xhist.size < 5:
        sigma = max(
            float(
                np.std(
                    data,
                    ddof=1,
                )
            )
            if data.size > 1
            else theta_peak,
            1.0e-6,
        )

        return (
            xfit,
            np.zeros_like(xfit),
            theta_peak,
            float(np.max(hist)),
            0.0,
            sigma,
            cut1,
            cut2,
        )

    a0 = max(
        float(np.max(yhist)),
        1.0,
    )

    sigma0 = max(
        theta_peak,
        1.0e-6,
    )

    positive_x = xhist[
        xhist > 0.0
    ]

    if positive_x.size:
        xlast = float(
            positive_x[-1]
        )

        ylast = float(
            yhist[
                xhist > 0.0
            ][-1]
        )

        b0 = max(
            ylast
            * xlast**4,
            1.0e-12,
        )
    else:
        b0 = 1.0e-12

    def model(
        theta,
        amplitude,
        tail_amplitude,
        sigma,
    ):
        return mask_theta(
            theta,
            amplitude,
            tail_amplitude,
            sigma,
            cut1,
            cut2,
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore",
                OptimizeWarning,
            )

            popt, _ = curve_fit(
                model,
                xhist,
                yhist,
                p0=(
                    a0,
                    b0,
                    sigma0,
                ),
                bounds=(
                    (
                        0.0,
                        0.0,
                        1.0e-9,
                    ),
                    (
                        np.inf,
                        np.inf,
                        np.inf,
                    ),
                ),
                maxfev=100000,
            )

    except (
        RuntimeError,
        ValueError,
    ):
        popt = (
            a0,
            b0,
            sigma0,
        )

    amplitude, tail_amplitude, sigma = map(
        float,
        popt,
    )

    sigma = max(
        abs(sigma),
        1.0e-9,
    )

    yfit = mask_theta(
        xfit,
        amplitude,
        tail_amplitude,
        sigma,
        cut1,
        cut2,
    )

    return (
        xfit,
        yfit,
        theta_peak,
        amplitude,
        tail_amplitude,
        sigma,
        cut1,
        cut2,
    )


def fit_theta_light(
    df,
    column,
    binning=None,
    n_points=2048,
):
    """
    Public wrapper of `theta_model`.

    Light-analysis copy of `fit_theta` (same code as the complete version). It is renamed because it depends on functions whose light versions differ from the complete ones.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe_light`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.

    Returns:
        Same tuple as `theta_model_light`.
    """

    return theta_model_light(
        df=df,
        column=column,
        binning=binning,
        n_points=n_points,
    )


def triangular_symmetric_curve_light(
    df,
    column,
    binning=None,
    n_points=2048,
):
    """
    Fit a symmetric triangular model to the histogram of a column.

    Light-analysis copy of `triangular_symmetric_curve` (same code as the complete version). It is renamed because it depends on functions whose light versions differ from the complete ones.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe_light`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.

    Returns:
        (x_fit, y_fit, n_events, centre, half-width, sigma).
    """

    if binning is None:
        binning = make_auto_binning_from_dataframe_light(
            df,
            column,
        )

    histogram = histogram_from_df_light(
        df=df,
        column=column,
        binning=binning,
    )

    data = histogram["data"]
    hist = histogram["hist"]
    edges = histogram["edges"]
    centers = histogram["centers"]
    bin_width = histogram["bin_width"]

    xfit = np.linspace(
        edges[0],
        edges[-1],
        int(n_points),
    )

    if data.size < 10 or np.sum(hist) <= 0:
        mpv = float(
            np.median(data)
        ) if data.size else 0.0

        xi = max(
            0.5 * (
                edges[-1] - edges[0]
            ),
            bin_width,
            1.0e-6,
        )

        sigma = max(
            xi / np.sqrt(6.0),
            1.0e-6,
        )

        return (
            xfit,
            np.zeros_like(xfit),
            float(data.size),
            mpv,
            xi,
            sigma,
        )

    mask = hist > 0.0

    xhist = centers[mask]
    yhist = hist[mask].astype(float)

    peak_index = int(
        np.argmax(yhist)
    )

    a0 = max(
        float(yhist[peak_index]),
        1.0e-12,
    )

    mpv0 = float(
        xhist[peak_index]
    )

    xi0 = max(
        0.5
        * (
            float(xhist.max())
            - float(xhist.min())
        ),
        bin_width,
        1.0e-6,
    )

    def model(
        x,
        amplitude,
        mpv,
        xi,
    ):
        xi = max(
            abs(float(xi)),
            1.0e-12,
        )

        distance = np.abs(
            x - mpv
        )

        return np.where(
            distance <= xi,
            amplitude
            * (
                1.0
                - distance / xi
            ),
            0.0,
        )

    margin = max(
        1.0e-9,
        1.0e-9
        * (
            edges[-1] - edges[0]
        ),
    )

    mpv0 = float(
        np.clip(
            mpv0,
            edges[0] + margin,
            edges[-1] - margin,
        )
    )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore",
                OptimizeWarning,
            )

            popt, _ = curve_fit(
                model,
                xhist,
                yhist,
                p0=(
                    a0,
                    mpv0,
                    xi0,
                ),
                bounds=(
                    (
                        0.0,
                        edges[0],
                        1.0e-9,
                    ),
                    (
                        np.inf,
                        edges[-1],
                        np.inf,
                    ),
                ),
                maxfev=20000,
            )

    except (
        RuntimeError,
        ValueError,
    ):
        popt = (
            a0,
            mpv0,
            xi0,
        )

    amplitude, mpv, xi = map(
        float,
        popt,
    )

    sigma = max(
        xi / np.sqrt(6.0),
        1.0e-9,
    )

    yfit = model(
        xfit,
        amplitude,
        mpv,
        xi,
    )

    return (
        xfit,
        yfit,
        amplitude,
        mpv,
        xi,
        sigma,
    )


def energy_fit_function_for_surface_diff_light(z_position, positions_scoring, ripple_filters):
    """
    Same choice as `energy_fit_function_for_surface_diff`, used for the energy-loss variation between surfaces.

    Light-analysis copy of `energy_fit_function_for_surface_diff` (same code as the complete version). It is renamed because it depends on functions whose light versions differ from the complete ones.

    Args:
        z_position: Scoring-surface position (same units as `positions_scoring`).
        positions_scoring: Scoring-surface positions [cm], in beam order.
        ripple_filters: False/None for no ripple filters; True for ripple filters in the second contribution; an integer k >= 1 for ripple filters in contribution k.

    Returns:
        Fit function (callable).
    """
    contribution = ripple_contribution_from_flag(ripple_filters)
    if contribution is None:
        return langau_curve_light
    if _surface_index(z_position, positions_scoring) == contribution - 1:
        return triangular_symmetric_curve_light
    return langau_curve_light


def apply_dataset_cleaning_cut_light(
    df,
    cut_mode="ellipse",
    theta_percentile_min=None,
    theta_percentile_max=None,
    ellipse_peak_fraction=None,
    angle_percentile_min=None,
    angle_percentile_max=None
):
    """
    Light-analysis version of `apply_dataset_cleaning_cut`: applies exactly one cleaning cut. 'ellipse' = phase-space ellipses in x-x' and y-y' (`ellipse_cut`); 'theta' = percentile cut on theta; 'angle_percentile' = one common population cut between percentiles in x_prime and y_prime (the complete version has independent populations and energy percentiles).

    Args:
        df: DataFrame of particle rows.
        cut_mode: 'ellipse', 'theta' or 'angle_percentile'. Default: 'ellipse'.
        theta_percentile_min: Mode 'theta': lower percentile in [0, 100). Default: None.
        theta_percentile_max: Mode 'theta': upper percentile in (0, 100]. Default: None.
        ellipse_peak_fraction: Mode 'ellipse': peak-density fraction, 0 < value < 1. Default: None.
        angle_percentile_min: Mode 'angle_percentile': lower percentile in [0, 100). Default: None.
        angle_percentile_max: Mode 'angle_percentile': upper percentile in (0, 100]. Default: None.

    Returns:
        Filtered DataFrame (copy). Raises ValueError/KeyError if the parameters of the chosen mode are missing or invalid.
    """
    if df is None:
        raise ValueError(
            "Input dataframe cannot be None."
        )

    if df.empty:
        return df.copy()

    cut_mode = str(
        cut_mode
    ).strip().lower()

    if cut_mode == "ellipse":
        if ellipse_peak_fraction is None:
            raise ValueError(
                "ellipse_peak_fraction is required when "
                "cut_mode='ellipse'."
            )

        ellipse_peak_fraction = float(
            ellipse_peak_fraction
        )

        if (
            ellipse_peak_fraction <= 0.0
            or ellipse_peak_fraction >= 1.0
        ):
            raise ValueError(
                "ellipse_peak_fraction must satisfy "
                "0 < ellipse_peak_fraction < 1."
            )

        return ellipse_cut(
            df,
            pairs=[
                ("x - coordinate", "x_prime"),
                ("y - coordinate", "y_prime"),
            ],
            peak_fraction=ellipse_peak_fraction,
            robust=True,
        )

    if cut_mode == "theta":
        if "theta" not in df.columns:
            raise KeyError(
                "Column 'theta' is required when cut_mode='theta'."
            )

        if theta_percentile_min is None:
            raise ValueError(
                "theta_percentile_min is required when "
                "cut_mode='theta'."
            )

        if theta_percentile_max is None:
            raise ValueError(
                "theta_percentile_max is required when "
                "cut_mode='theta'."
            )

        theta_percentile_min = float(theta_percentile_min)
        theta_percentile_max = float(theta_percentile_max)

        if (
            theta_percentile_min < 0.0
            or theta_percentile_max > 100.0
            or theta_percentile_min >= theta_percentile_max
        ):
            raise ValueError(
                "Theta percentiles must satisfy "
                "0 <= min < max <= 100."
            )

        theta_values = pd.to_numeric(
            df["theta"],
            errors="coerce",
        ).to_numpy(
            dtype=float
        )

        finite_mask = np.isfinite(
            theta_values
        )

        if np.count_nonzero(finite_mask) == 0:
            return df.iloc[0:0].copy()

        theta_values_finite = theta_values[
            finite_mask
        ]

        theta_lower = float(
            np.percentile(
                theta_values_finite,
                theta_percentile_min,
            )
        )

        theta_upper = float(
            np.percentile(
                theta_values_finite,
                theta_percentile_max,
            )
        )

        keep_mask = (
            finite_mask
            & (theta_values >= theta_lower)
            & (theta_values <= theta_upper)
        )

        df_theta_cleaned = df.loc[
            keep_mask
        ].copy()

        print(
            f"Theta cut: "
            f"[{theta_percentile_min:.3f}%, "
            f"{theta_percentile_max:.3f}%] | "
            f"theta range: "
            f"[{theta_lower:.6g}, {theta_upper:.6g}] | "
            f"kept {len(df_theta_cleaned)}/{len(df)} rows."
        )
        return df_theta_cleaned

    if cut_mode == "angle_percentile":

        missing_columns = [
            column
            for column in ("x_prime", "y_prime")
            if column not in df.columns
        ]

        if missing_columns:
            raise KeyError(
                "Missing columns required when "
                "cut_mode='angle_percentile': "
                f"{missing_columns}."
            )

        if angle_percentile_min is None:
            raise ValueError(
                "angle_percentile_min is required when "
                "cut_mode='angle_percentile'."
            )

        if angle_percentile_max is None:
            raise ValueError(
                "angle_percentile_max is required when "
                "cut_mode='angle_percentile'."
            )

        angle_percentile_min = float(
            angle_percentile_min
        )

        angle_percentile_max = float(
            angle_percentile_max
        )

        if (
            not np.isfinite(angle_percentile_min)
            or not np.isfinite(angle_percentile_max)
            or not (
                0.0
                <= angle_percentile_min
                < angle_percentile_max
                <= 100.0
            )
        ):
            raise ValueError(
                "Angle percentiles must be finite and satisfy "
                "0 <= min < max <= 100."
            )

        xp_values = pd.to_numeric(
            df["x_prime"],
            errors="coerce",
        ).to_numpy(dtype=float)

        yp_values = pd.to_numeric(
            df["y_prime"],
            errors="coerce",
        ).to_numpy(dtype=float)

        finite_mask = (
            np.isfinite(xp_values)
            & np.isfinite(yp_values)
        )

        if not np.any(finite_mask):
            return df.iloc[0:0].copy()

        xp_lower, xp_upper = np.percentile(
            xp_values[finite_mask],
            [
                angle_percentile_min,
                angle_percentile_max,
            ],
        )

        yp_lower, yp_upper = np.percentile(
            yp_values[finite_mask],
            [
                angle_percentile_min,
                angle_percentile_max,
            ],
        )

        keep_mask = (
            finite_mask
            & (xp_values >= xp_lower)
            & (xp_values <= xp_upper)
            & (yp_values >= yp_lower)
            & (yp_values <= yp_upper)
        )

        df_angle_cleaned = df.loc[
            keep_mask
        ].copy()

        print(
            f"Angular percentile cut: "
            f"[{angle_percentile_min:.3f}%, "
            f"{angle_percentile_max:.3f}%] | "
            f"x_prime range: "
            f"[{xp_lower:.6g}, {xp_upper:.6g}] mrad | "
            f"y_prime range: "
            f"[{yp_lower:.6g}, {yp_upper:.6g}] mrad | "
            f"kept {len(df_angle_cleaned)}/{len(df)} rows."
        )

        return df_angle_cleaned

    raise ValueError(
        f"Unsupported cut_mode={cut_mode!r}. "
        "Use 'ellipse' or 'theta' or 'angle_percentile'."
    )



def _discover_outputs(
    case_dir,
    particle,
    *,
    file_classifier=None,
    overwrite_gz=False,
):
    """
    Find the FLUKA output files (.23 or .23.gz) of one case folder without decompressing them and classify each as vacuum/air with/without ripple filter. If both the .23 and the .23.gz exist, the .gz is used.

    Args:
        case_dir: Folder of one energy case.
        particle: 'proton' or 'carbon'.
        file_classifier: Optional function path -> (medium, has_ripple_filter) replacing the default classification by file name. Default: None.
        overwrite_gz: Kept for compatibility with the older batch code; not used. Default: False.

    Returns:
        Dict mapping `vacuum_no_rf`, `vacuum_rf`, `air_no_rf`, `air_rf` (only those found) to the real file Path. Raises NotADirectoryError, FileNotFoundError, or RuntimeError if two files get the same key.
    """
    case_dir = Path(case_dir)

    if not case_dir.is_dir():
        raise NotADirectoryError(
            f"Case directory does not exist: {case_dir}"
        )

    candidates = (
        sorted(case_dir.glob("*.23"))
        + sorted(case_dir.glob("*.23.gz"))
    )

    candidates = [
        path
        for path in candidates
        if path.is_file()
    ]

    if not candidates:
        raise FileNotFoundError(
            f"No .23/.23.gz files found in {case_dir}."
        )

    selected_files = {}

    for candidate in candidates:
        # Serve soltanto per identificare due versioni
        # dello stesso file. Non crea nulla su disco.
        logical_path = (
            candidate.with_suffix("")
            if candidate.suffix.lower() == ".gz"
            else candidate
        )

        # I .gz vengono elaborati dopo i .23:
        # quindi hanno la precedenza.
        selected_files[logical_path] = candidate

    output_map = {}

    for logical_path, actual_path in sorted(
        selected_files.items(),
        key=lambda item: item[0].name,
    ):
        if file_classifier is None:
            # Il classificatore predefinito riceve il nome
            # senza .gz, come nel precedente percorso.
            medium, has_rf = _classify_output_file(
                logical_path,
                particle,
            )
        else:
            # Un classificatore custom riceve il file reale.
            medium, has_rf = file_classifier(actual_path)

        key = f"{medium}_{'rf' if has_rf else 'no_rf'}"

        if key in output_map and output_map[key] != actual_path:
            raise RuntimeError(
                f"Multiple files classified as {key} in {case_dir}: "
                f"{output_map[key].name!r} and "
                f"{actual_path.name!r}."
            )

        # Restituisce il percorso del file realmente esistente,
        # incluso il suffisso .gz quando presente.
        output_map[key] = actual_path

        print(
            f"[INFO] Selected {key}: {actual_path.name}"
        )

    return output_map


def _parse_case_folder(folder_name):
    """
    Parse a case folder name such as p030mm or c270mm (case-insensitive) into particle type and range.

    Args:
        folder_name: Folder name.

    Returns:
        (particle, range_mm): 'proton' or 'carbon', and the range as float. Raises ValueError if the name does not match p***mm / c***mm.
    """
    match = re.fullmatch(
        r"([pcPC])(\d+(?:\.\d+)?)mm",
        folder_name.strip(),
    )

    if match is None:
        raise ValueError(
            f"Folder {folder_name!r} does not follow the expected "
            "p***mm or c***mm convention."
        )

    particle = "proton" if match.group(1).lower() == "p" else "carbon"
    return particle, float(match.group(2))


def _classify_input_file(input_path, particle):
    """
    Infer (medium, has_ripple_filter) from the name of a FLUKA input file: 'air' or 'vac' in the name gives the medium; protons never have ripple filters; carbon has them unless the name contains 'noRippFilters' (or similar).

    Args:
        input_path: Path of the .inp file.
        particle: 'proton' or 'carbon'.

    Returns:
        (medium, has_ripple_filter) with medium 'air' or 'vacuum'. Raises ValueError if the medium or particle is not recognised.
    """
    name = input_path.name.lower()

    if "air" in name:
        medium = "air"

    elif "vac" in name:
        medium = "vacuum"

    else:
        raise ValueError(
            f"Cannot determine medium from input filename: "
            f"{input_path.name}"
        )

    if particle == "proton":
        has_ripple_filter = False

    elif particle == "carbon":
        no_ripple_keywords = (
            "norippfilters",
            "noripplefilters",
            "no_ripple",
            "no-ripple",
        )

        has_no_ripple_keyword = any(
            keyword in name
            for keyword in no_ripple_keywords
        )

        has_ripple_filter = not has_no_ripple_keyword

    else:
        raise ValueError(
            f"Unsupported particle type: {particle!r}"
        )

    return medium, has_ripple_filter


def _find_input_files(case_dir, particle):
    """
    Find the .inp files of a case folder and index them by medium and ripple-filter status.

    Args:
        case_dir: Path of the case folder.
        particle: 'proton' or 'carbon'.

    Returns:
        Dict with keys `vacuum_no_rf`, `air_no_rf`, `vacuum_rf`, `air_rf` (only those present). Raises FileNotFoundError if there is no .inp, RuntimeError if two files get the same key.
    """
    input_files = sorted(case_dir.glob("*.inp"))

    if not input_files:
        raise FileNotFoundError(
            f"No .inp files found in {case_dir}."
        )

    input_map = {}

    for input_path in input_files:
        medium, has_ripple_filter = _classify_input_file(
            input_path,
            particle,
        )

        key = (
            f"{medium}_rf"
            if has_ripple_filter
            else f"{medium}_no_rf"
        )

        if key in input_map:
            raise RuntimeError(
                f"More than one .inp file classified as '{key}' "
                f"in {case_dir}: "
                f"{input_map[key].name} and {input_path.name}"
            )

        input_map[key] = input_path

    return input_map


def _classify_output_file(output_path, particle):
    """
    Infer (medium, has_ripple_filter) from the name of a FLUKA output file (same convention as for the input files).

    Args:
        output_path: Path of the output file (.23, with .gz removed).
        particle: 'proton' or 'carbon'.

    Returns:
        (medium, has_ripple_filter). Raises ValueError if the medium or particle is not recognised.
    """
    name = output_path.name.lower()

    if "air" in name:
        medium = "air"

    elif "vac" in name:
        medium = "vacuum"

    else:
        raise ValueError(
            f"Cannot determine medium from output filename: "
            f"{output_path.name}"
        )

    if particle == "proton":
        has_ripple_filter = False

    elif particle == "carbon":
        has_ripple_filter = (
            "norippfilters" not in name
            and "noripplefilters" not in name
            and "no_ripple" not in name
            and "no-ripple" not in name
        )

    else:
        raise ValueError(
            f"Unsupported particle type: {particle!r}"
        )

    return medium, has_ripple_filter


def _beam_parameters_from_input(
    input_path,
    particle,
):
    """
    Read the first numeric value of the BEAM card of a FLUKA .inp file and build the beam parameters of the case. The value is taken in GeV (GeV per nucleon for carbon), by absolute value, and converted to MeV.

    Args:
        input_path: Path of the FLUKA input file.
        particle: 'proton' or 'carbon' (carbon = 12C, Z=6, A=12).

    Returns:
        Dict with `rest_energy` [MeV], `kinetic_energy` [MeV, total per particle], `z`, `mass_number` and `energy_per_u_mev` (None for protons). Raises ValueError if no BEAM card or unsupported particle.
    """
    input_path = Path(input_path)

    particle = str(particle).strip().lower()

    beam_value_gev = None

    with input_path.open(
        "r",
        encoding="utf-8",
        errors="ignore",
    ) as handle:

        for raw_line in handle:
            line = raw_line.strip()

            if not line:
                continue

            if line.startswith("*"):
                continue

            tokens = line.split()

            if not tokens:
                continue

            if tokens[0].upper() != "BEAM":
                continue

            for token in tokens[1:]:
                try:
                    beam_value_gev = float(token)
                    break
                except ValueError:
                    continue

            if beam_value_gev is not None:
                break

    if beam_value_gev is None:
        raise ValueError(
            f"No numeric BEAM card found in {input_path}."
        )

    beam_energy_mev = abs(
        float(beam_value_gev)
    ) * 1000.0

    if particle == "proton":
        return {
            "rest_energy": 938.2720813,
            "kinetic_energy": beam_energy_mev,
            "z": 1.0,
            "mass_number": 1,
            "energy_per_u_mev": None,
        }

    if particle == "carbon":
        # All datasets under the CARBON root are 12C.
        z = 6
        a = 12

        return {
            "rest_energy": a * 931.49410242,
            "kinetic_energy": a * beam_energy_mev,
            "z": float(z),
            "mass_number": int(a),
            "energy_per_u_mev": beam_energy_mev,
        }

    raise ValueError(
        f"Unsupported particle type: {particle!r}."
    )


def _copy_base_parameters(base_parameters):
    """
    Shallow copy of the user parameter dict so the original is not modified.

    Args:
        base_parameters: Parameter dict common to all cases.

    Returns:
        New dict. Raises ValueError if the input is None.
    """
    if base_parameters is None:
        raise ValueError("base_parameters cannot be None.")
    return dict(base_parameters)


def _required_output_keys(particle):
    """
    List the analysis configurations required for a particle and the output-map keys they need: protons only without ripple filters, carbon with and without.

    Args:
        particle: 'proton' or 'carbon'.

    Returns:
        List of (configuration label, vacuum key, air key). Raises ValueError for an unsupported particle.
    """
    if particle == "proton":
        return [
            (
                "No ripple filter",
                "vacuum_no_rf",
                "air_no_rf",
            ),
        ]

    if particle == "carbon":
        return [
            (
                "No ripple filter",
                "vacuum_no_rf",
                "air_no_rf",
            ),
            (
                "With ripple filter",
                "vacuum_rf",
                "air_rf",
            ),
        ]

    raise ValueError(f"Unsupported particle type: {particle!r}")


def _prepare_parameters_for_case(base_parameters, particle, beam_parameters, ripple_filters):
    """
    Insert the case-specific beam settings into a copy of the base parameters.

    Args:
        base_parameters: Parameter dict common to all cases.
        particle: 'proton' or 'carbon'.
        beam_parameters: Dict from `_beam_parameters_from_input`.
        ripple_filters: True for the with-ripple-filter configuration.

    Returns:
        New parameter dict with `particle_type`, `rest_energy`, `kinetic_energy`, `z` and `ripple_filters` set.
    """
    params = _copy_base_parameters(base_parameters)
    params.update({
        "particle_type": particle,
        "rest_energy": float(beam_parameters["rest_energy"]),
        "kinetic_energy": float(beam_parameters["kinetic_energy"]),
        "z": float(beam_parameters["z"]),
        "ripple_filters": bool(ripple_filters),
    })
    return params


def _get_library(library_module=None):
    """
    Return the module that provides the analysis functions: the module passed by the caller, or this module itself.

    Args:
        library_module: Module to use; None means this module. Default: None.

    Returns:
        Module object.
    """
    return sys.modules[__name__] if library_module is None else library_module


def _sequential_particles_fast(frame, positions):
    """
    Keep only the particles that cross all the scoring surfaces in order: a particle is a run of N consecutive rows with the N surfaces in the order of `positions`. Adds a `particle_id` column.

    Args:
        frame: DataFrame with a `scoring_surface` column, in file order.
        positions: The N >= 1 distinct surface positions, in crossing order.

    Returns:
        Copy of the selected rows with `particle_id` (1, 2, ...). Raises ValueError if there is no surface, if the surfaces are not distinct or if no complete sequence is found.
    """
    pattern = np.asarray(positions, dtype=float)
    if len(pattern) < 1 or len(np.unique(pattern)) != len(pattern):
        raise ValueError("At least one scoring surface is required and the surfaces must be distinct.")
    values = frame["scoring_surface"].to_numpy(dtype=float)
    starts = np.flatnonzero(values == pattern[0])
    starts = starts[starts+len(pattern) <= len(values)]
    valid = np.ones(len(starts), dtype=bool)
    for offset, surface in enumerate(pattern):
        valid &= values[starts+offset] == surface
    starts = starts[valid]
    if not len(starts):
        raise ValueError(f"No complete sequence of the {len(pattern)} scoring surfaces survived.")
    indices = (starts[:, None]+np.arange(len(pattern))).ravel()
    selected = frame.iloc[indices].copy()
    selected["particle_id"] = np.repeat(np.arange(1, len(starts)+1), len(pattern))
    return selected


def _validate_parameters(p):
    """
    Check that the parameters of the table-only analysis are complete and valid: required keys present, at least one finite increasing scoring surface (names, sources and ripple-filter contribution are checked by `normalize_surface_setup`), positive finite tolerance, `nRows` None or a positive integer.

    Args:
        p: Parameter dict.

    Returns:
        List with the scoring-surface positions. Raises KeyError or ValueError.
    """
    required = ["column_names", "positions_scoring", "tolerance", "rest_energy",
                "kinetic_energy", "z", "X0", "K", "Z_A_water",
                "rest_energy_electron", "I", "j", "histogram_n_bins", "ripple_filters", "particle_type"]
    missing = [key for key in required if key not in p]
    if missing:
        raise KeyError(f"Missing table-only parameters: {missing}")
    setup = normalize_surface_setup(p)
    if not np.isfinite(float(p["tolerance"])) or float(p["tolerance"]) <= 0:
        raise ValueError("tolerance must be positive and finite.")
    nrows = p.get("nRows")
    if nrows is not None and (isinstance(nrows, bool) or not isinstance(nrows, (int, np.integer)) or nrows <= 0):
        raise ValueError("nRows must be a positive integer or None.")
    return list(setup["positions_cm"])


def _read_and_fit(file, label, p, indices, lib):
    """
    Read one dataset (vacuum or air) and compute, for the requested scoring surfaces, the values needed by the scatterers table: sigma of x' and y', sigma of theta, most probable energy loss and mean energy loss. Only particles crossing all four surfaces are used and the cleaning cut is applied per surface. It uses the `_light` versions of the library functions.

    Args:
        file: Path of the dataset (.23 or .23.gz).
        label: 'Vacuum' or 'Air', used in messages and in the variation calculation.
        p: Parameter dict of the case.
        indices: Indices (in `positions_scoring`) of the surfaces to evaluate.
        lib: Module providing the analysis functions (load_data_light, conversion, ...).

    Returns:
        Dict {surface index: (sigma_xp, sigma_yp, sigma_theta, mpv, mean_energy)}. Raises ValueError if the file cannot be loaded, a surface has no particles left or a result is not finite.
    """
    positions = list(p["positions_scoring"])
    frame = lib.load_data_light(file, column_names=p["column_names"], nRows=p.get("nRows"))
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"Cannot load {label} dataset: {file}")
    frame = lib.conversion(frame, E_0=float(p["rest_energy"])+float(p["kinetic_energy"]))
    frame = lib.assign_scoring_surface(frame, positions, float(p["tolerance"]))
    if "scoring position" in frame:
        frame.drop(columns=["scoring position"], inplace=True)
    filtered = _sequential_particles_fast(frame, positions)
    del frame
    # Include preceding surfaces for particle-paired differences after cleaning.
    needed = sorted({j for i in indices for j in (i-1, i) if j >= 0})
    selected_surfaces = []
    for index in needed:
        surface = filtered.loc[filtered["scoring_surface"] == positions[index]].copy()
        cleaned = lib.apply_dataset_cleaning_cut_light(
            surface, cut_mode=p.get("cleaning_cut_mode", "ellipse"),
            theta_percentile_min=p.get("theta_percentile_min", 0.0),
            theta_percentile_max=p.get("theta_percentile_max", 99.0),
            ellipse_peak_fraction=p.get("ellipse_peak_fraction", 0.1),
            angle_percentile_min=p.get("angle_percentile_min", 0.0),
            angle_percentile_max=p.get("angle_percentile_max", 99.0),
        )
        if cleaned.empty:
            raise ValueError(f"{label}: no cleaned particles at {positions[index]} cm")
        selected_surfaces.append(cleaned)
    masked = pd.concat(selected_surfaces, ignore_index=True)
    del selected_surfaces
    results = {}
    for index in indices:
        position = positions[index]
        variations = lib.calculate_variations(masked, position, label)[0]
        variation_surface = variations.loc[variations["scoring_surface"] == position].copy()
        if variation_surface.empty:
            raise ValueError(f"{label}: no paired cleaned variations at {position} cm")
        sigma_xp = float(lib.gaussian_curve_light(variation_surface, "delta_xp")[4])
        sigma_yp = float(lib.gaussian_curve_light(variation_surface, "delta_yp")[4])
        setup = normalize_surface_setup(p)
        fit = lib.energy_fit_function_for_surface_diff_light(
            position, positions, setup["ripple_contribution"] if setup["ripple_filters"] else False)
        binning = lib.make_auto_binning_from_dataframe_light(df=variations, column="delta_energy")
        kwargs = {"binning": binning}
        if fit is lib.langau_curve_light:
            kwargs["x_scale_factor"] = 1.0 if p["particle_type"] == "proton" else 0.05
        mpv = float(fit(variation_surface, "delta_energy", **kwargs)[3])
        sigma_theta = float(lib.fit_theta_light(variation_surface, "delta_theta")[5])
        # Preserve the current run_whole Bethe population and convention.
        # analyze_surface_filt calls calculate_variations on ONE surface;
        # consequently its delta_energy is the cumulative 'delta energy'.
        # Do not silently replace this with cleaned or inter-surface losses.
        mean_energy = float(
            lib.mean_energy_loss(
                variation_surface,
                "delta_energy",
            )
        )
        result = (sigma_xp, sigma_yp, sigma_theta, mpv, mean_energy)
        if not np.isfinite(result).all():
            raise ValueError(f"Non-finite fit/mean at {label}, surface {position}: {result}")
        results[index] = result
    return results


def run_whole_scatterers_only(file_vacuum, file_air, constant_parameters, *, library_module=None):
    """
    Table-only analysis of one case: from the vacuum and air files it returns only the scatterers table (angular contributions, energy contributions and equivalent thicknesses of every material between the scoring surfaces), without plots or the full run_whole pipeline.

    The number of scoring surfaces N (at least 1) is the length of `positions_scoring`; there are N contributions: the material before surface 1 and the material between consecutive surfaces. Each contribution is measured in the run given by `contribution_sources` ('vacuum' by default, or 'air') and is named by `contribution_names` (default 'Material before surface 1', 'Material between surface 1 and 2', ...).

    Args:
        file_vacuum: Path of the vacuum-run dataset (may be None if no contribution has source 'vacuum').
        file_air: Path of the air-run dataset (may be None if no contribution has source 'air').
        constant_parameters: Parameter dict (see `_validate_parameters`); it is copied, not modified.
        library_module: Module providing the analysis functions; None means this module. Default: None.

    Returns:
        Dict {`export_table_scatterers`: DataFrame with the 11 columns of `TABLE_COLUMNS` and N rows, in beam order}.
    """
    lib = _get_library(library_module)
    p = copy.deepcopy(constant_parameters)
    _validate_parameters(p)
    setup = normalize_surface_setup(p)
    lib.configure_histogram_binning(p)
    particle = str(p["particle_type"]).strip().lower()
    if particle in ("proton", "protons"):
        p["particle_type"] = "proton"
    elif particle in ("carbon", "carbon ion", "carbon ions", "12c", "c12"):
        p["particle_type"] = "carbon"
    else:
        raise ValueError(f"Unsupported particle_type: {particle!r}")
    fits = {}
    for source, path, label in (("vacuum", file_vacuum, "Vacuum"), ("air", file_air, "Air")):
        indices = indices_by_source(setup, source)
        if not indices:
            continue
        if path is None or str(path) == "":
            names = [setup["names"][k] for k in indices]
            raise ValueError(f"The file of the {source} run is required: {names} are measured in the {source} run.")
        fits.update(_read_and_fit(path, label, p, tuple(indices), lib))
    kinetic, rest = float(p["kinetic_energy"]), float(p["rest_energy"])
    if not np.isfinite([kinetic, rest]).all() or kinetic <= 0 or rest <= 0:
        raise ValueError("Positive finite kinetic and rest energies required.")
    pc = np.sqrt(kinetic**2+2*kinetic*rest)
    beta = pc/(rest+kinetic)
    gamma = 1/np.sqrt(1-beta**2)
    rows = []
    for k in range(setup["n_surfaces"]):
        name = setup["names"][k]
        xp, yp, theta, mpv, mean = fits[k]
        wet = lib.calc_equivalent_x(
            xp, yp, theta, pc, beta, float(p["z"]), float(p["X0"]), mpv,
            float(p["K"]), float(p["Z_A_water"]), float(p["rest_energy_electron"]),
            float(p["I"]), float(p["j"]), gamma, mean_delta_energy=mean,
        )
        if len(wet) != 5 or not np.isfinite(wet).all():
            raise ValueError(f"Invalid equivalent thicknesses for {name}: {wet}")
        rows.append([name, xp, yp, theta, mpv, mean, *wet])
    return {"export_table_scatterers": pd.DataFrame(rows, columns=TABLE_COLUMNS)}

########################################
# 18. Functions for histograms and fits of the bar of charge
########################################

def bar_gaussian_pdf(x, mu, a, b, sigma_g):
    """
    PDF of mu + Uniform(-a, a) + Uniform(-b, b) + Gaussian(0, sigma_g); a and b are projected half-widths.

    Args:
        x: 1D array of abscissa values.
        mu: See the function body; the default is shown below.
        a: See the function body; the default is shown below.
        b: See the function body; the default is shown below.
        sigma_g: Standard deviation (units as in the name/context).

    Returns:
        PDF array.
    """
    x = np.asarray(x, dtype=float)

    a, b = sorted((float(a), float(b)), reverse=True)
    sigma_g = float(sigma_g)

    if a <= 0.0 or b < 0.0 or sigma_g <= 0.0:
        raise ValueError("Require a > 0, b >= 0, sigma_g > 0.")

    t = x - float(mu)

    # Rectangular limit; also avoids division by a nearly zero b.
    if b <= 1e-5 * min(a, sigma_g):
        pdf = (
            ndtr((t + a) / sigma_g)
            - ndtr((t - a) / sigma_g)
        ) / (2.0 * a)

    else:
        def H(y):
            u = y / sigma_g
            normal_pdf = np.exp(-0.5 * u**2) / np.sqrt(2.0 * np.pi)

            return y * ndtr(u) + sigma_g * normal_pdf

        pdf = (
            H(t + a + b)
            - H(t + a - b)
            - H(t - a + b)
            + H(t - a - b)
        ) / (4.0 * a * b)

    # Removes tiny negative values caused by cancellation in the tails.
    return np.maximum(pdf, 0.0)


def fit_bar_gaussian_histogram(
    counts,
    edges,
    rectangular=False,
    quadrature_order=24,
):
    """
    Unweighted histogram fit with the bar-Gaussian model (two uniforms plus a Gaussian, or one uniform if `rectangular`).

    Args:
        counts: Histogram counts.
        edges: Bin edges.
        rectangular: If True, fit one uniform (b=0) convolved with a Gaussian; otherwise two uniforms. Default: False.
        quadrature_order: Gauss quadrature order used by the bar-Gaussian model. Default: 24.

    Returns:
        Fit dict (mu, a, b, sigma_g, errors, diagnostics).
    """
    counts = np.asarray(counts, dtype=float)
    edges = np.asarray(edges, dtype=float)

    if counts.ndim != 1 or edges.ndim != 1:
        raise ValueError("counts and edges must be one-dimensional.")

    if len(edges) != len(counts) + 1:
        raise ValueError("Require len(edges) == len(counts) + 1.")

    if (
        not np.all(np.isfinite(counts))
        or not np.all(np.isfinite(edges))
        or np.any(counts < 0.0)
        or np.any(np.diff(edges) <= 0.0)
        or counts.sum() <= 0.0
    ):
        raise ValueError("Invalid histogram.")

    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)

    total = counts.sum()
    mu0 = np.average(centers, weights=counts)

    variance0 = np.average(
        (centers - mu0)**2,
        weights=counts,
    )

    std0 = np.sqrt(max(variance0, np.finfo(float).eps))
    span = edges[-1] - edges[0]

    resolution_floor = max(
        0.02 * widths.min(),
        1e-8 * span,
    )

    nodes, weights = leggauss(int(quadrature_order))

    evaluation_points = (
        centers[:, None]
        + 0.5 * widths[:, None] * nodes[None, :]
    )

    def unpack(parameters):
        if rectangular:
            mu, a, sigma_g = parameters
            return mu, a, 0.0, sigma_g

        mu, a, ratio, sigma_g = parameters

        # Enforces 0 <= b <= a, avoiding the a/b exchange degeneracy.
        b = ratio * a

        return mu, a, b, sigma_g

    def expected_counts(parameters):
        mu, a, b, sigma_g = unpack(parameters)

        density = bar_gaussian_pdf(
            evaluation_points,
            mu=mu,
            a=a,
            b=b,
            sigma_g=sigma_g,
        )

        probabilities = (
            0.5
            * widths
            * np.sum(density * weights[None, :], axis=1)
        )

        probabilities = np.maximum(probabilities, 1e-300)

        # Conditional model within the histogram range.
        probabilities /= probabilities.sum()

        return total * probabilities

    def residuals(parameters):
        expected = expected_counts(parameters)

        deviance_terms = 2.0 * (
            expected
            - counts
            + xlogy(counts, counts / expected)
        )

        return (
            np.sign(counts - expected)
            * np.sqrt(np.maximum(deviance_terms, 0.0))
        )

    if rectangular:
        lower = [edges[0], resolution_floor, resolution_floor]
        upper = [edges[-1], 2.0 * span, span]
        ratios = [0.0]
    else:
        lower = [
            edges[0],
            resolution_floor,
            0.0,
            resolution_floor,
        ]
        upper = [edges[-1], 2.0 * span, 1.0, span]
        ratios = [0.02, 0.25, 0.75, 1.0]

    candidates = []

    for ratio0 in ratios:
        for gaussian_fraction in (0.05, 0.2, 0.5):
            sigma0 = max(
                gaussian_fraction * std0,
                2.0 * resolution_floor,
            )

            intrinsic_variance0 = max(
                variance0 - sigma0**2,
                resolution_floor**2,
            )

            a0 = np.sqrt(
                3.0 * intrinsic_variance0 / (1.0 + ratio0**2)
            )

            if rectangular:
                initial = [mu0, a0, sigma0]
            else:
                initial = [mu0, a0, ratio0, sigma0]

            initial = np.clip(
                initial,
                np.asarray(lower) + 1e-12,
                np.asarray(upper) - 1e-12,
            )

            result = least_squares(
                residuals,
                x0=initial,
                bounds=(lower, upper),
                x_scale="jac",
                max_nfev=3000,
            )

            candidates.append(result)

    successful = [r for r in candidates if r.success]

    if not successful:
        raise RuntimeError(
            "No fit converged. Inspect histogram range and starting values."
        )

    best = min(successful, key=lambda r: r.cost)

    mu, a, b, sigma_g = unpack(best.x)

    sigma_intrinsic = np.sqrt((a**2 + b**2) / 3.0)
    sigma_total = np.sqrt(sigma_intrinsic**2 + sigma_g**2)

    return {
        "mu": mu,
        "a": a,
        "b": b,
        "sigma_gaussian": sigma_g,
        "sigma_intrinsic": sigma_intrinsic,
        "sigma_total": sigma_total,
        "intrinsic_support_width": 2.0 * (a + b),
        "intrinsic_plateau_width": 2.0 * (a - b),
        "expected_counts": expected_counts(best.x),
        "deviance": 2.0 * best.cost,
        "degrees_of_freedom": len(counts) - 1 - len(best.x),
        "optimizer_result": best,
    }


def bar_fit_for_surface(
    surface_df, column, *, rectangular=False,
    sigma_quantity="width", quadrature_order=24,
):
    """
    Bar-Gaussian fit of one column of one surface.

    Args:
        surface_df: See the function body; the default is shown below.
        column: Name of the DataFrame column to use.
        rectangular: If True, fit one uniform (b=0) convolved with a Gaussian; otherwise two uniforms. Default: False.
        sigma_quantity: Which bar width is reported as sigma (e.g. 'width'). Default: 'width'.
        quadrature_order: Gauss quadrature order used by the bar-Gaussian model. Default: 24.

    Returns:
        Dict with the fit, N and the chosen sigma quantity.
    """
    if sigma_quantity not in ("width", "intrinsic_rms", "total_rms"):
        raise ValueError("sigma_quantity must be width, intrinsic_rms or total_rms.")
    histogram = histogram_from_df(surface_df, column)
    if histogram["data"].size < 20:
        raise ValueError(f"Too few finite values for bar fit: {column!r}.")
    fit = fit_bar_gaussian_histogram(
        histogram["hist"], histogram["edges"],
        rectangular=rectangular, quadrature_order=quadrature_order,
    )
    width = float(fit["intrinsic_support_width"])
    quantities = {
        "width": width,
        "intrinsic_rms": float(fit["sigma_intrinsic"]),
        "total_rms": float(fit["sigma_total"]),
    }
    return {
        **fit,
        "N": float(np.sum(histogram["hist"])),
        "sigma": quantities[sigma_quantity],
        "sigma_quantity": sigma_quantity,
        "width": width,
        "column": column,
        "xfit": histogram["centers"].copy(),
        "yfit": np.asarray(fit["expected_counts"], dtype=float).copy(),
        "edges": histogram["edges"].copy(),
        "counts": histogram["hist"].copy(),
        "sigma_rms_data": float(np.std(histogram["data"], ddof=0)),
    }


def add_bar_metadata(statistics, bar_fits, sigma_quantity):
    """
    Attach the bar-fit results to a statistics dict.

    Args:
        statistics: See the function body; the default is shown below.
        bar_fits: See the function body; the default is shown below.
        sigma_quantity: Which bar width is reported as sigma (e.g. 'width').

    Returns:
        Statistics dict.
    """
    statistics["transverse_fit_model"] = "bar_gaussian"
    statistics["transverse_sigma_quantity"] = sigma_quantity
    statistics["bar_fits"] = bar_fits
    for key, fit in bar_fits.items():
        statistics[f"bar_width_{key}"] = fit["width"]
        statistics[f"bar_plateau_width_{key}"] = fit["intrinsic_plateau_width"]
        statistics[f"bar_a_{key}"] = fit["a"]
        statistics[f"bar_b_{key}"] = fit["b"]
        statistics[f"sigma_gaussian_{key}"] = fit["sigma_gaussian"]
        statistics[f"sigma_intrinsic_rms_{key}"] = fit["sigma_intrinsic"]
        statistics[f"sigma_total_rms_{key}"] = fit["sigma_total"]
        statistics[f"sigma_data_rms_{key}"] = fit["sigma_rms_data"]
    return statistics


def analyze_surface_orig_bar(df_original, df_filtered, z_position, label, ripple_filters, positions_scoring, particle_type, *, rectangular=False, sigma_quantity='width', quadrature_order=24):
    """
    Bar-of-charge version of `analyze_surface_orig`.

    Args:
        df_original: Original (unfiltered) dataset.
        df_filtered: Dataset after sequential-particle filtering.
        z_position: Scoring-surface position (same units as `scoring_surface`).
        label: Text label of the dataset (logs and plot titles).
        ripple_filters: True if the ripple filters are in the beam line.
        positions_scoring: Scoring-surface positions [cm], in beam order.
        particle_type: Particle species, 'proton' or 'carbon ion'.
        rectangular: If True, fit one uniform (b=0) convolved with a Gaussian; otherwise two uniforms. Default: False.
        sigma_quantity: Which bar width is reported as sigma (e.g. 'width'). Default: 'width'.
        quadrature_order: Gauss quadrature order used by the bar-Gaussian model. Default: 24.

    Returns:
        (statistics, surface_df, surface_df_var).
    """
    surface_df = df_original[df_original['scoring_surface'] == z_position].copy()
    bar_fits = {}
    bar_fits['x'] = bar_fit_for_surface(surface_df, 'x - coordinate', rectangular=rectangular, sigma_quantity=sigma_quantity, quadrature_order=quadrature_order)
    A_x = bar_fits['x']['N']
    mu_x = bar_fits['x']['mu']
    sigma_x = bar_fits['x']['sigma']
    bar_fits['y'] = bar_fit_for_surface(surface_df, 'y - coordinate', rectangular=rectangular, sigma_quantity=sigma_quantity, quadrature_order=quadrature_order)
    A_y = bar_fits['y']['N']
    mu_y = bar_fits['y']['mu']
    sigma_y = bar_fits['y']['sigma']
    bar_fits['xp'] = bar_fit_for_surface(surface_df, 'x_prime', rectangular=rectangular, sigma_quantity=sigma_quantity, quadrature_order=quadrature_order)
    A_xp = bar_fits['xp']['N']
    mu_xp = bar_fits['xp']['mu']
    sigma_xp = bar_fits['xp']['sigma']
    bar_fits['yp'] = bar_fit_for_surface(surface_df, 'y_prime', rectangular=rectangular, sigma_quantity=sigma_quantity, quadrature_order=quadrature_order)
    A_yp = bar_fits['yp']['N']
    mu_yp = bar_fits['yp']['mu']
    sigma_yp = bar_fits['yp']['sigma']
    fit_func = energy_fit_function_for_surface(z_position, positions_scoring, ripple_filters)
    if fit_func is langau_curve:
        x_scale_factor = 1.0 if particle_type == 'proton' else 0.1
        _, _, _, mu_energy, _, sigma_delta_energy = fit_func(surface_df, 'delta energy', binning=make_auto_binning_from_dataframe(surface_df, column='delta energy'), x_scale_factor=x_scale_factor)
    else:
        _, _, _, mu_energy, _, sigma_delta_energy = fit_func(surface_df, 'delta energy', binning=make_auto_binning_from_dataframe(surface_df, column='delta energy'))
    _, _, _, _, _, sigma_theta, _, _ = fit_theta(surface_df, 'theta')
    df_filtered_variations, _, _, _, _ = calculate_variations(df_filtered, z_position, label)
    surface_df_filtered_variations = df_filtered_variations[df_filtered_variations['scoring_surface'] == z_position].copy()
    value_ranges_orig = {'delta_xp': (1, 99), 'delta_yp': (1, 99), 'delta_energy': (0, 99), 'delta_theta': (5, 100)}
    selected_cols_orig = ['delta_xp', 'delta_yp', 'delta_energy', 'delta_theta']
    surface_df_var = percentile_cut(value_ranges_orig, surface_df_filtered_variations, selected_cols_orig)
    _, _, _, mu_var_xp, sigma_var_xp, _ = gaussian_curve(surface_df_var, 'delta_xp')
    _, _, _, mu_var_yp, sigma_var_yp, _ = gaussian_curve(surface_df_var, 'delta_yp')
    fit_func = energy_fit_function_for_surface_diff(z_position, positions_scoring, ripple_filters)
    if fit_func is langau_curve:
        x_scale_factor = 1.0 if particle_type == 'proton' else 0.1
        _, _, _, mpv, _, sigma_var_delta_energy = fit_func(surface_df_var, 'delta_energy', binning=make_auto_binning_from_dataframe(surface_df_var, column='delta_energy'), x_scale_factor=x_scale_factor)
    else:
        _, _, _, mpv, _, sigma_var_delta_energy = fit_func(surface_df_var, 'delta_energy', binning=make_auto_binning_from_dataframe(surface_df_var, column='delta_energy'))
    _, _, _, _, _, sigma_var_theta, _, _ = fit_theta(surface_df_var, 'delta_theta')
    statistics = {'z_position': z_position, 'counts': len(surface_df), 'max delta energy': surface_df['delta energy'].max(), 'theta': surface_df['theta'].values, 'min theta': surface_df['theta'].min(), 'sigma_theta': sigma_theta, 'A_x': A_x, 'mu_x': mu_x, 'sigma_x': sigma_x, 'A_y': A_y, 'mu_y': mu_y, 'sigma_y': sigma_y, 'A_xp': A_xp, 'mu_xp': mu_xp, 'sigma_xp': sigma_xp, 'A_yp': A_yp, 'mu_yp': mu_yp, 'sigma_yp': sigma_yp, 'sigma_delta_energy': sigma_delta_energy, 'sigma_var_xp': sigma_var_xp, 'sigma_var_yp': sigma_var_yp, 'sigma_var_delta_energy': sigma_var_delta_energy, 'mu_var_xp': mu_var_xp, 'mu_var_yp': mu_var_yp, 'mpv': mpv, 'sigma_var_theta': sigma_var_theta}
    add_bar_metadata(statistics, bar_fits, sigma_quantity)
    return (statistics, surface_df, surface_df_var)


def analyze_surface_filt_bar(df, surface_data_original_cut, z_position, label, ripple_filters, positions_scoring, particle_type, *, rectangular=False, sigma_quantity='width', quadrature_order=24):
    """
    Bar-of-charge version of `analyze_surface_filt`.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        surface_data_original_cut: See the function body; the default is shown below.
        z_position: Scoring-surface position (same units as `scoring_surface`).
        label: Text label of the dataset (logs and plot titles).
        ripple_filters: True if the ripple filters are in the beam line.
        positions_scoring: Scoring-surface positions [cm], in beam order.
        particle_type: Particle species, 'proton' or 'carbon ion'.
        rectangular: If True, fit one uniform (b=0) convolved with a Gaussian; otherwise two uniforms. Default: False.
        sigma_quantity: Which bar width is reported as sigma (e.g. 'width'). Default: 'width'.
        quadrature_order: Gauss quadrature order used by the bar-Gaussian model. Default: 24.

    Returns:
        (statistics, surface_df, surface_df_variations).
    """
    surface_df = df[df['scoring_surface'] == z_position].copy()
    print(surface_df.columns)
    bar_fits = {}
    bar_fits['x'] = bar_fit_for_surface(surface_df, 'x - coordinate', rectangular=rectangular, sigma_quantity=sigma_quantity, quadrature_order=quadrature_order)
    A_x = bar_fits['x']['N']
    mu_x = bar_fits['x']['mu']
    sigma_x = bar_fits['x']['sigma']
    bar_fits['y'] = bar_fit_for_surface(surface_df, 'y - coordinate', rectangular=rectangular, sigma_quantity=sigma_quantity, quadrature_order=quadrature_order)
    A_y = bar_fits['y']['N']
    mu_y = bar_fits['y']['mu']
    sigma_y = bar_fits['y']['sigma']
    bar_fits['xp'] = bar_fit_for_surface(surface_df, 'x_prime', rectangular=rectangular, sigma_quantity=sigma_quantity, quadrature_order=quadrature_order)
    A_xp = bar_fits['xp']['N']
    mu_xp = bar_fits['xp']['mu']
    sigma_xp = bar_fits['xp']['sigma']
    bar_fits['yp'] = bar_fit_for_surface(surface_df, 'y_prime', rectangular=rectangular, sigma_quantity=sigma_quantity, quadrature_order=quadrature_order)
    A_yp = bar_fits['yp']['N']
    mu_yp = bar_fits['yp']['mu']
    sigma_yp = bar_fits['yp']['sigma']
    fit_func = energy_fit_function_for_surface(z_position, positions_scoring, ripple_filters)
    df_variations, _, _, _, _ = calculate_variations(surface_df, z_position, label)
    surface_df_variations = df_variations[df_variations['scoring_surface'] == z_position].copy()
    if fit_func is langau_curve:
        x_scale_factor = 1.0 if particle_type == 'proton' else 0.1
        _, _, _, mu_delta_energy, _, sigma_delta_energy = fit_func(surface_df, 'delta energy', binning=make_auto_binning_from_dataframe(surface_df_variations, column='delta energy'), x_scale_factor=x_scale_factor)
    else:
        _, _, _, mu_delta_energy, _, sigma_delta_energy = fit_func(surface_df, 'delta energy', binning=make_auto_binning_from_dataframe(surface_df_variations, column='delta energy'))
    _, _, theta_peak, A_theta, B_theta, sigma_theta, _, _ = fit_theta(surface_df, 'theta')
    emittance_x, alpha_x, beta_x, gamma_x = beam_parameters(surface_df, 'x - coordinate', 'x_prime')
    emittance_y, alpha_y, beta_y, gamma_y = beam_parameters(surface_df, 'y - coordinate', 'y_prime')
    cov_x_stat = np.cov(surface_df['x - coordinate'], surface_df['x_prime'])[0, 1]
    cov_y_stat = np.cov(surface_df['y - coordinate'], surface_df['y_prime'])[0, 1]
    statistics = {'z_position': z_position, 'counts': len(surface_df), 'max delta energy': surface_df['delta energy'].max(), 'theta': surface_df['theta'].values, 'min theta': surface_df['theta'].min(), 'std_xp': surface_df['x_prime'].std(), 'std_yp': surface_df['y_prime'].std(), 'emittance_x': emittance_x, 'alpha_x': alpha_x, 'beta_x': beta_x, 'gamma_x': gamma_x, 'emittance_y': emittance_y, 'alpha_y': alpha_y, 'beta_y': beta_y, 'gamma_y': gamma_y, 'mu_delta_energy': mu_delta_energy, 'sigma_delta_energy': sigma_delta_energy, 'sigma_theta': sigma_theta, 'theta_peak': theta_peak, 'Atheta': A_theta, 'Btheta': B_theta, 'cov_x': cov_x_stat, 'cov_y': cov_y_stat, 'A_x': A_x, 'mu_x': mu_x, 'sigma_x': sigma_x, 'A_y': A_y, 'mu_y': mu_y, 'sigma_y': sigma_y, 'A_xp': A_xp, 'mu_xp': mu_xp, 'sigma_xp': sigma_xp, 'A_yp': A_yp, 'mu_yp': mu_yp, 'sigma_yp': sigma_yp}
    add_bar_metadata(statistics, bar_fits, sigma_quantity)
    return (statistics, surface_df, surface_df_variations)


def analyze_surface_masked_bar(df_masked, z_position, label, ripple_filters, positions_scoring, particle_type, *, rectangular=False, sigma_quantity='width', quadrature_order=24):
    """
    Bar-of-charge version of `analyze_surface_masked`.

    Args:
        df_masked: See the function body; the default is shown below.
        z_position: Scoring-surface position (same units as `scoring_surface`).
        label: Text label of the dataset (logs and plot titles).
        ripple_filters: True if the ripple filters are in the beam line.
        positions_scoring: Scoring-surface positions [cm], in beam order.
        particle_type: Particle species, 'proton' or 'carbon ion'.
        rectangular: If True, fit one uniform (b=0) convolved with a Gaussian; otherwise two uniforms. Default: False.
        sigma_quantity: Which bar width is reported as sigma (e.g. 'width'). Default: 'width'.
        quadrature_order: Gauss quadrature order used by the bar-Gaussian model. Default: 24.

    Returns:
        (statistics, surface_df, surface_df_masked_variations).
    """
    surface_df = df_masked.loc[df_masked['scoring_surface'] == z_position].copy()
    if surface_df.empty:
        raise ValueError(f'No masked particles found at z = {z_position}.')
    bar_fits = {}
    bar_fits['x'] = bar_fit_for_surface(surface_df, 'x - coordinate', rectangular=rectangular, sigma_quantity=sigma_quantity, quadrature_order=quadrature_order)
    A_x = bar_fits['x']['N']
    mu_x = bar_fits['x']['mu']
    sigma_x = bar_fits['x']['sigma']
    bar_fits['y'] = bar_fit_for_surface(surface_df, 'y - coordinate', rectangular=rectangular, sigma_quantity=sigma_quantity, quadrature_order=quadrature_order)
    A_y = bar_fits['y']['N']
    mu_y = bar_fits['y']['mu']
    sigma_y = bar_fits['y']['sigma']
    bar_fits['xp'] = bar_fit_for_surface(surface_df, 'x_prime', rectangular=rectangular, sigma_quantity=sigma_quantity, quadrature_order=quadrature_order)
    A_xp = bar_fits['xp']['N']
    mu_xp = bar_fits['xp']['mu']
    sigma_xp = bar_fits['xp']['sigma']
    bar_fits['yp'] = bar_fit_for_surface(surface_df, 'y_prime', rectangular=rectangular, sigma_quantity=sigma_quantity, quadrature_order=quadrature_order)
    A_yp = bar_fits['yp']['N']
    mu_yp = bar_fits['yp']['mu']
    sigma_yp = bar_fits['yp']['sigma']
    energy_fit_function = energy_fit_function_for_surface(z_position, positions_scoring, ripple_filters)
    energy_binning = make_auto_binning_from_dataframe(df=df_masked, column='delta energy')
    if energy_fit_function is langau_curve:
        x_scale_factor = 1.0 if particle_type == 'proton' else 0.05
        _, _, _, mu_delta_energy, _, sigma_delta_energy = energy_fit_function(surface_df, 'delta energy', binning=energy_binning, x_scale_factor=x_scale_factor)
    else:
        _, _, _, mu_delta_energy, _, sigma_delta_energy = energy_fit_function(surface_df, 'delta energy', binning=energy_binning)
    _, _, theta_peak, A_theta, B_theta, sigma_theta, _, _ = fit_theta(surface_df, 'theta')
    emittance_x, alpha_x, beta_x, gamma_x = beam_parameters(surface_df, 'x - coordinate', 'x_prime')
    emittance_y, alpha_y, beta_y, gamma_y = beam_parameters(surface_df, 'y - coordinate', 'y_prime')
    cov_x_stat = np.cov(surface_df['x - coordinate'], surface_df['x_prime'], ddof=0)[0, 1]
    cov_y_stat = np.cov(surface_df['y - coordinate'], surface_df['y_prime'], ddof=0)[0, 1]
    df_masked_variations, _, _, _, _ = calculate_variations(df_masked, z_position, label)
    df_masked_variations = df_masked_variations.copy()
    surface_df_masked_variations = df_masked_variations[df_masked_variations['scoring_surface'] == z_position].copy()
    if df_masked_variations.empty:
        raise ValueError(f'No masked variation data found at z = {z_position}.')
    _, _, _, mu_var_xp, sigma_var_xp, _ = gaussian_curve(surface_df_masked_variations, 'delta_xp')
    _, _, _, mu_var_yp, sigma_var_yp, _ = gaussian_curve(surface_df_masked_variations, 'delta_yp')
    variation_energy_fit_function = energy_fit_function_for_surface_diff(z_position, positions_scoring, ripple_filters)
    variation_energy_binning = make_auto_binning_from_dataframe(df=df_masked_variations, column='delta_energy')
    if variation_energy_fit_function is langau_curve:
        x_scale_factor = 1.0 if particle_type == 'proton' else 0.05
        _, _, _, mpv, _, sigma_var_delta_energy = variation_energy_fit_function(surface_df_masked_variations, 'delta_energy', binning=variation_energy_binning, x_scale_factor=x_scale_factor)
    else:
        _, _, _, mpv, _, sigma_var_delta_energy = variation_energy_fit_function(surface_df_masked_variations, 'delta_energy', binning=variation_energy_binning)
    _, _, _, _, _, sigma_var_theta, _, _ = fit_theta(surface_df_masked_variations, 'delta_theta')
    statistics = {'z_position': z_position, 'counts': len(surface_df), 'max delta energy': surface_df['delta energy'].max(), 'theta': surface_df['theta'].to_numpy(dtype=float), 'min theta': surface_df['theta'].min(), 'std_xp': surface_df['x_prime'].std(), 'std_yp': surface_df['y_prime'].std(), 'emittance_x': emittance_x, 'alpha_x': alpha_x, 'beta_x': beta_x, 'gamma_x': gamma_x, 'emittance_y': emittance_y, 'alpha_y': alpha_y, 'beta_y': beta_y, 'gamma_y': gamma_y, 'cov_x': cov_x_stat, 'cov_y': cov_y_stat, 'A_x': A_x, 'mu_x': mu_x, 'sigma_x': sigma_x, 'A_y': A_y, 'mu_y': mu_y, 'sigma_y': sigma_y, 'A_xp': A_xp, 'mu_xp': mu_xp, 'sigma_xp': sigma_xp, 'A_yp': A_yp, 'mu_yp': mu_yp, 'sigma_yp': sigma_yp, 'mu_delta_energy': mu_delta_energy, 'sigma_delta_energy': sigma_delta_energy, 'theta_peak': theta_peak, 'Atheta': A_theta, 'Btheta': B_theta, 'sigma_theta': sigma_theta, 'mu_var_xp': mu_var_xp, 'sigma_var_xp': sigma_var_xp, 'mu_var_yp': mu_var_yp, 'sigma_var_yp': sigma_var_yp, 'mpv': mpv, 'sigma_var_delta_energy': sigma_var_delta_energy, 'sigma_var_theta': sigma_var_theta}
    add_bar_metadata(statistics, bar_fits, sigma_quantity)
    return (statistics, surface_df, surface_df_masked_variations)


def bar(
    df_original,
    df_filtered,
    label,
    positions_scoring,
    ripple_filters=False,
    particle_type="proton",
    cleaning_cut_mode="ellipse",
    theta_percentile_min=0.0,
    theta_percentile_max=99.0,
    ellipse_peak_fraction=0.1,
    angle_percentile_min=0.0,
    angle_percentile_max=99.0,
    *,
    bar_rectangular=False,
    bar_sigma_quantity="width",
    bar_quadrature_order=24,
):
    """
    Analyze one dataset across all surfaces with bar-of-charge fits (same pipeline as `analyze_dataset`).

    Args:
        df_original: Original (unfiltered) dataset.
        df_filtered: Dataset after sequential-particle filtering.
        label: Text label of the dataset (logs and plot titles).
        positions_scoring: Scoring-surface positions [cm], in beam order.
        ripple_filters: True if the ripple filters are in the beam line. Default: False.
        particle_type: Particle species, 'proton' or 'carbon ion'. Default: 'proton'.
        cleaning_cut_mode: See the function body; the default is shown below. Default: 'ellipse'.
        theta_percentile_min: Percentile bound in [0, 100]. Default: 0.0.
        theta_percentile_max: Percentile bound in [0, 100]. Default: 99.0.
        ellipse_peak_fraction: See the function body; the default is shown below. Default: 0.1.
        angle_percentile_min: Percentile bound in [0, 100]. Default: 0.0.
        angle_percentile_max: Percentile bound in [0, 100]. Default: 99.0.
        bar_rectangular: See the function body; the default is shown below. Default: False.
        bar_sigma_quantity: See the function body; the default is shown below. Default: 'width'.
        bar_quadrature_order: See the function body; the default is shown below. Default: 24.

    Returns:
        Tuple of results and data, as `analyze_dataset`.
    """

    if df_original is None:
        raise ValueError(
            "df_original cannot be None."
        )

    if df_filtered is None:
        raise ValueError(
            "df_filtered cannot be None."
        )

    if df_original.empty:
        raise ValueError(
            f"{label}: df_original is empty."
        )

    if df_filtered.empty:
        raise ValueError(
            f"{label}: df_filtered is empty."
        )

    if "scoring_surface" not in df_original.columns:
        raise KeyError(
            "df_original requires column "
            "'scoring_surface'."
        )

    if "scoring_surface" not in df_filtered.columns:
        raise KeyError(
            "df_filtered requires column "
            "'scoring_surface'."
        )

    positions_scoring = [
        float(position)
        for position in positions_scoring
    ]

    if not positions_scoring:
        raise ValueError(
            "positions_scoring cannot be empty."
        )

    cleaning_cut_mode = str(
        cleaning_cut_mode
    ).strip().lower()

    if cleaning_cut_mode not in (
        "ellipse",
        "theta",
        "angle_percentile"
    ):
        raise ValueError(
            "cleaning_cut_mode must be "
            "'ellipse', 'theta', or 'angle_percentile'."
        )

    theta_percentile_min = float(
        theta_percentile_min
    )

    theta_percentile_max = float(
        theta_percentile_max
    )

    ellipse_peak_fraction = float(
        ellipse_peak_fraction
    )

    angle_percentile_max = float(angle_percentile_max)
    angle_percentile_min = float(angle_percentile_min)

    if cleaning_cut_mode == "theta":
        if (
            theta_percentile_min < 0.0
            or theta_percentile_max > 100.0
            or theta_percentile_min >= theta_percentile_max
        ):
            raise ValueError(
                "Theta percentile limits must satisfy "
                "0 <= min < max <= 100."
            )

    if cleaning_cut_mode == "ellipse":
        if (
            ellipse_peak_fraction <= 0.0
            or ellipse_peak_fraction >= 1.0
        ):
            raise ValueError(
                "ellipse_peak_fraction must satisfy "
                "0 < ellipse_peak_fraction < 1."
            )
        
    if cleaning_cut_mode == "angle_percentile":
        angle_percentile_min = float(angle_percentile_min)
        angle_percentile_max = float(angle_percentile_max)

        if (
            not np.isfinite(angle_percentile_min)
            or not np.isfinite(angle_percentile_max)
            or not (
                0.0
                <= angle_percentile_min
                < angle_percentile_max
                <= 100.0
            )
        ):
            raise ValueError(
                "Angle percentile limits must satisfy "
                "0 <= angle_percentile_min "
                "< angle_percentile_max <= 100."
            )

    results_original = []
    results_filtered = []
    results_masked = []

    all_surface_original = []
    all_surface_filtered = []
    all_surface_masked = []

    all_variations_masked = []
    all_variations_filtered = []

    stored_surface_plots = []
    stored_distribution_plots = []

    print(
        f"\n========== ANALYZE DATASET: {label} =========="
    )

    print(
        f"Final cleaning mode: {cleaning_cut_mode}"
    )

    if cleaning_cut_mode == "theta":
        print(
            "Theta percentile range: "
            f"{theta_percentile_min:.2f}% "
            f"to {theta_percentile_max:.2f}%"
        )

    elif cleaning_cut_mode == "ellipse":
        print(
            "Ellipse peak fraction: "
            f"{ellipse_peak_fraction:.6g}"
        )

    elif cleaning_cut_mode == "angle_percentile":
        print(
            "Angle percentile range: "
            f"{angle_percentile_min:.2f}% "
            f"to {angle_percentile_max:.2f}%"
        )

    print(
        "\nOriginal scoring-surface counts:"
    )

    print(
        df_original[
            "scoring_surface"
        ].value_counts().sort_index()
    )

    # ============================================================
    # FIRST PASS:
    # build the final cleaned dataset independently at every
    # scoring surface.
    # ============================================================

    for position in positions_scoring:
        original_surface_mask = np.isclose(
            pd.to_numeric(
                df_original[
                    "scoring_surface"
                ],
                errors="coerce",
            ).to_numpy(
                dtype=float
            ),
            position,
            rtol=0.0,
            atol=1e-9,
        )

        filtered_surface_mask = np.isclose(
            pd.to_numeric(
                df_filtered[
                    "scoring_surface"
                ],
                errors="coerce",
            ).to_numpy(
                dtype=float
            ),
            position,
            rtol=0.0,
            atol=1e-9,
        )

        df_surf_original = df_original.loc[
            original_surface_mask
        ].copy()

        df_surf_filtered = df_filtered.loc[
            filtered_surface_mask
        ].copy()

        if df_surf_original.empty:
            print(
                f"WARNING: {label} | z={position:.3f} cm | "
                "no original rows."
            )

        if df_surf_filtered.empty:
            print(
                f"WARNING: {label} | z={position:.3f} cm | "
                "no filtered rows."
            )

            continue

        df_surf_masked = apply_dataset_cleaning_cut(
            df_surf_filtered,

            cut_mode=cleaning_cut_mode,

            theta_percentile_min=(
                theta_percentile_min
            ),

            theta_percentile_max=(
                theta_percentile_max
            ),

            ellipse_peak_fraction=(
                ellipse_peak_fraction
            ),
            angle_percentile_max=(
                angle_percentile_max
            ),
            angle_percentile_min=(
                angle_percentile_min
            )
        )

        print(
            f"{label} | z={position:.3f} cm | "
            f"mode={cleaning_cut_mode} | "
            f"N original={len(df_surf_original)} | "
            f"N filtered={len(df_surf_filtered)} | "
            f"N cleaned={len(df_surf_masked)}"
        )

        all_surface_original.append(
            df_surf_original
        )

        all_surface_filtered.append(
            df_surf_filtered
        )

        all_surface_masked.append(
            df_surf_masked
        )

    if all_surface_filtered:
        df_filtered_complete = pd.concat(
            all_surface_filtered,
            ignore_index=True,
        )

    else:
        df_filtered_complete = pd.DataFrame(
            columns=df_filtered.columns
        )

    if all_surface_masked:
        df_masked_complete = pd.concat(
            all_surface_masked,
            ignore_index=True,
        )

    else:
        df_masked_complete = pd.DataFrame(
            columns=df_filtered.columns
        )

    all_surface_filtered.clear()
    all_surface_masked.clear()

    del df_surf_original
    del df_surf_filtered
    del df_surf_masked


    # ============================================================
    # SECOND PASS:
    # calculate original, filtered and final-cleaned statistics.
    # ============================================================

    for position in positions_scoring:
        original_surface_mask = np.isclose(
            pd.to_numeric(
                df_original[
                    "scoring_surface"
                ],
                errors="coerce",
            ).to_numpy(
                dtype=float
            ),
            position,
            rtol=0.0,
            atol=1e-9,
        )

        filtered_surface_mask = np.isclose(
            pd.to_numeric(
                df_filtered_complete[
                    "scoring_surface"
                ],
                errors="coerce",
            ).to_numpy(
                dtype=float
            ),
            position,
            rtol=0.0,
            atol=1e-9,
        )

        masked_surface_mask = np.isclose(
            pd.to_numeric(
                df_masked_complete[
                    "scoring_surface"
                ],
                errors="coerce",
            ).to_numpy(
                dtype=float
            ),
            position,
            rtol=0.0,
            atol=1e-9,
        )

        df_surf_original = df_original.loc[
            original_surface_mask
        ].copy()

        df_surf_filtered = df_filtered_complete.loc[
            filtered_surface_mask
        ].copy()

        df_surf_masked = df_masked_complete.loc[
            masked_surface_mask
        ].copy()

        if df_surf_original.empty:
            print(
                f"WARNING: {label} | z={position:.3f} cm | "
                "original surface unavailable; skipped."
            )

            continue

        if df_surf_filtered.empty:
            print(
                f"WARNING: {label} | z={position:.3f} cm | "
                "filtered surface unavailable; skipped."
            )

            continue

        if df_surf_masked.empty:
            print(
                f"WARNING: {label} | z={position:.3f} cm | "
                f"no rows survived the "
                f"'{cleaning_cut_mode}' cleaning cut; skipped."
            )

            continue

        # --------------------------------------------------------
        # Original-data statistics.
        # --------------------------------------------------------

        (
            statistics_original,
            surface_data_original_current,
            surface_data_original_variations,
        ) = analyze_surface_orig_bar(
            df_original,
            df_filtered_complete,
            position,
            label,
            ripple_filters=ripple_filters,
            positions_scoring=positions_scoring,
            particle_type=particle_type,
            rectangular=bar_rectangular,
            sigma_quantity=bar_sigma_quantity,
            quadrature_order=bar_quadrature_order,
        )

        # --------------------------------------------------------
        # Sequentially filtered-data statistics.
        # --------------------------------------------------------

        (
            statistics_filtered,
            surface_data_filtered_current,
            surface_data_filtered_variations_current,
        ) = analyze_surface_filt_bar(
            df_surf_filtered,
            surface_data_original_variations,
            position,
            label,
            ripple_filters=ripple_filters,
            positions_scoring=positions_scoring,
            particle_type=particle_type,
            rectangular=bar_rectangular,
            sigma_quantity=bar_sigma_quantity,
            quadrature_order=bar_quadrature_order,
        )

        # --------------------------------------------------------
        # Statistics after selected cleaning mode:
        # ellipse or theta percentile cut.
        # --------------------------------------------------------

        (
            statistics_masked,
            surface_data_masked_current,
            surface_data_masked_variations_current,
        ) = analyze_surface_masked_bar(
            df_masked=df_masked_complete,
            z_position=position,
            label=label,
            ripple_filters=ripple_filters,
            positions_scoring=positions_scoring,
            particle_type=particle_type,
            rectangular=bar_rectangular,
            sigma_quantity=bar_sigma_quantity,
            quadrature_order=bar_quadrature_order,
        )

        # Store the selected cleaning mode for traceability.
        statistics_original[
            "cleaning_cut_mode"
        ] = "original"

        statistics_filtered[
            "cleaning_cut_mode"
        ] = "filtered"

        statistics_masked[
            "cleaning_cut_mode"
        ] = cleaning_cut_mode

        if cleaning_cut_mode == "theta":
            statistics_masked[
                "theta_percentile_min"
            ] = theta_percentile_min

            statistics_masked[
                "theta_percentile_max"
            ] = theta_percentile_max

        elif cleaning_cut_mode == "ellipse":
            statistics_masked[
                "ellipse_peak_fraction"
            ] = ellipse_peak_fraction

        elif cleaning_cut_mode == "angle_percentile":
            statistics_masked[
                "angle_percentile_min"
            ] = angle_percentile_min

            statistics_masked[
                "angle_percentile_max"
            ] = angle_percentile_max

        results_original.append(
            statistics_original.copy()
        )

        results_filtered.append(
            statistics_filtered.copy()
        )

        results_masked.append(
            statistics_masked.copy()
        )

        all_variations_masked.append(
            surface_data_masked_variations_current.copy()
        )

        all_variations_filtered.append(
            surface_data_filtered_variations_current.copy()
        )

        stored_surface_plots.append(
            {
                "surface_df_original": (
                    df_surf_original.copy()
                ),

                "surface_df_filtered": (
                    df_surf_filtered.copy()
                ),
                

                # This is either ellipse-cleaned or theta-cleaned,
                # depending on cleaning_cut_mode.
                "surface_df_masked": (
                    surface_data_masked_current.copy()
                ),

                "surface_data_masked": (
                    surface_data_masked_variations_current.copy()
                ),

                # Legacy compatibility key used by histogram sliders.
                "surface_data_masked_cut": (
                    surface_data_masked_variations_current.copy()
                ),

                "z_position": float(
                    position
                ),

                "theta_peak": statistics_masked.get(
                    "theta_peak"
                ),

                "A": statistics_masked.get(
                    "Atheta"
                ),

                "B": statistics_masked.get(
                    "Btheta"
                ),

                "sigma": statistics_masked.get(
                    "sigma_theta"
                ),

                "label": label,

                "cleaning_cut_mode": (
                    cleaning_cut_mode
                ),
                "bar_fits": statistics_masked["bar_fits"],
            }
        )

        stored_distribution_plots.append(
            {
                "surface_df_original": (
                    df_surf_original.copy()
                ),

                "surface_df_filtered": (
                    df_surf_filtered.copy()
                ),

                # This is the final selected dataset.
                "surface_df_masked": (
                    surface_data_masked_current.copy()
                ),

                "z_position": float(
                    position
                ),

                "label": label,

                "cleaning_cut_mode": (
                    cleaning_cut_mode
                ),
            }
        )

    if all_surface_original:
        surface_data_original = pd.concat(
            all_surface_original,
            ignore_index=True,
        )

    else:
        surface_data_original = pd.DataFrame(
            columns=df_original.columns
        )

    surface_data_filtered = df_filtered_complete

    if results_masked:
        surface_data_masked = pd.concat(
            [
                item["surface_df_masked"]
                for item in stored_surface_plots
            ],
            ignore_index=True,
        )

    else:
        surface_data_masked = pd.DataFrame(
            columns=df_filtered.columns
        )

    if all_variations_masked:
        surface_data_masked_variations = pd.concat(
            all_variations_masked,
            ignore_index=True,
        )
    else:
        surface_data_masked_variations = pd.DataFrame()

    if all_variations_filtered:
        surface_data_filtered_variations = pd.concat(
            all_variations_filtered,
            ignore_index=True,
        )
    else:
        surface_data_filtered_variations = pd.DataFrame()



    print(
        f"\n========== END ANALYSIS: {label} =========="
    )

    print(
        f"Cleaning mode: {cleaning_cut_mode}"
    )

    print(
        f"Filtered rows: {len(df_filtered_complete)}"
    )

    print(
        f"Final cleaned rows: {len(df_masked_complete)}"
    )

    return (
        results_original,
        results_filtered,
        results_masked,
        df_filtered_complete,
        df_masked_complete,
        surface_data_original,
        surface_data_filtered,
        surface_data_masked,
        stored_surface_plots,
        stored_distribution_plots,
        surface_data_masked_variations,
        surface_data_filtered_variations
    )


def setup_dataset(file_name, label, E_0, positions_scoring, tolerance, column_names):
    """
    Load a dataset file, convert units and assign scoring surfaces.

    Args:
        file_name: Path of the input file.
        label: Text label of the dataset (logs and plot titles).
        E_0: Reference total energy [MeV].
        positions_scoring: Scoring-surface positions [cm], in beam order.
        tolerance: Tolerance [cm] used to snap rows to a scoring surface.
        column_names: Column names of the input file.

    Returns:
        DataFrame, or (None, None) on failure.
    """
    print(f"\nProcessing dataset: {label}")

    df = load_data(file_name, column_names=column_names)
    if df is None:
        print("File not found or error in loading.")
        return None, None

    df = conversion(df, E_0 = E_0)
    df = assign_scoring_surface(df, positions_scoring, tolerance)

    if 'scoring position' in df.columns:
        df.drop(columns=['scoring position'], inplace=True)
    print(f"Base dataframe for {label}: {len(df)} rows")

    df_original = df.copy()

    return df_original


def bar_source_covariance(
    alpha,
    beta,
    emittance_scale,
    full_width,
    full_height,
    phase_deg,
):
    """
    Effective covariance of a uniformly populated normalized rectangle (bar of charge) at a given phase.

    Args:
        alpha: Twiss alpha.
        beta: Twiss beta (mm/mrad).
        emittance_scale: See the function body; the default is shown below.
        full_width: See the function body; the default is shown below.
        full_height: See the function body; the default is shown below.
        phase_deg: See the function body; the default is shown below.

    Returns:
        2x2 covariance matrix.
    """
    values = np.asarray(
        [
            alpha,
            beta,
            emittance_scale,
            full_width,
            full_height,
            phase_deg,
        ],
        dtype=float,
    )

    if not np.all(np.isfinite(values)):
        raise ValueError("Bar source parameters must be finite.")

    if (
        beta <= 0.0
        or emittance_scale <= 0.0
        or full_width <= 0.0
        or full_height <= 0.0
    ):
        raise ValueError(
            "beta, emittance_scale and rectangle dimensions "
            "must be positive."
        )

    phase = np.deg2rad(phase_deg)

    rotation = np.array(
        [
            [np.cos(phase), -np.sin(phase)],
            [np.sin(phase), np.cos(phase)],
        ],
        dtype=float,
    )

    covariance_rectangle = np.diag(
        [
            float(full_width)**2 / 12.0,
            float(full_height)**2 / 12.0,
        ]
    )

    transformation = np.array(
        [
            [
                np.sqrt(emittance_scale * beta),
                0.0,
            ],
            [
                -alpha * np.sqrt(emittance_scale / beta),
                np.sqrt(emittance_scale / beta),
            ],
        ],
        dtype=float,
    )

    covariance = (
        transformation
        @ rotation
        @ covariance_rectangle
        @ rotation.T
        @ transformation.T
    )

    return 0.5 * (covariance + covariance.T)


def twiss_from_bar_covariance(covariance):
    """
    Twiss parameters from a bar covariance matrix.

    Args:
        covariance: See the function body; the default is shown below.

    Returns:
        Dict with alpha, beta, gamma and emittance.
    """
    covariance = np.asarray(covariance, dtype=float)

    if covariance.shape != (2, 2):
        raise ValueError("Expected a 2x2 covariance matrix.")

    if not np.all(np.isfinite(covariance)):
        raise ValueError("Covariance must be finite.")

    if not np.allclose(covariance, covariance.T):
        raise ValueError("Covariance must be symmetric.")

    if np.min(np.linalg.eigvalsh(covariance)) <= 0.0:
        raise ValueError(
            "Bar covariance must be positive definite."
        )

    emittance = float(
        np.sqrt(np.linalg.det(covariance))
    )

    alpha = -float(covariance[0, 1]) / emittance
    beta = float(covariance[0, 0]) / emittance
    gamma = float(covariance[1, 1]) / emittance

    return {
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "emittance": emittance,
    }

QUALITY = {
    "fast": {"max_n": 513, "samples_feature": 4, "base_n": 129, "candidates": 17, "cv_views": 4},
    "standard": {"max_n": 1025, "samples_feature": 8, "base_n": 257, "candidates": 25, "cv_views": 6},
    "accurate": {"max_n": 8193, "samples_feature": 12, "base_n": 513, "candidates": 33, "cv_views": 8},
}

########################################
# 19. Functions for CT
########################################

def array(series):
    """
    Parse a numeric column that may use 'D' exponents into floats.

    Args:
        series: See the function body; the default is shown below.

    Returns:
        NumPy array.
    """
    return pd.to_numeric(series.astype(str).str.replace("D", "E", regex=False)
                         .str.replace("d", "e", regex=False), errors="coerce").to_numpy(float)


def library(params, library_module):
    """
    Resolve the library module (given, or imported by name).

    Args:
        params: Parameter dict.
        library_module: Library module (normally `libreriaberetta`).

    Returns:
        Module.
    """
    return library_module or importlib.import_module(params.get("ct_library_module", "libreriaberetta"))


def read_surface(path, p):
    """
    Read one scoring-surface file for the CT analysis.

    Args:
        path: See the function body; the default is shown below.
        p: CT parameter dict.

    Returns:
        DataFrame.
    """
    names = list(p["column_names"])
    if not names or len(names) != len(set(names)):
        raise ValueError("column_names: distinct names in actual file order required")
    opener = gzip.open if str(path).lower().endswith(".gz") else open
    with opener(path,"rt") as handle:
        for line in handle:
            content=line.split("*",1)[0].strip()
            if content:
                if len(content.split()) != len(names):
                    raise ValueError(f"{path}: raw field count does not match column_names")
                break
    zcol = p.get("ct_surface_column", "scoring position")
    xcol = p.get("ct_x_column", "x - coordinate")
    ycol = p.get("ct_y_column", "y - coordinate")
    wcol = p.get("ct_weight_column")
    filters = p.get("ct_equality_filters", {})
    direct = {"x_prime", "y_prime"}.issubset(names)
    angle_cols = ["x_prime", "y_prime"] if direct else ["cx", "cy", "cz"]
    use = list(dict.fromkeys([zcol, xcol, ycol, *angle_cols, *filters, *([wcol] if wcol else [])]))
    if set(use) - set(names):
        raise ValueError(f"Missing raw columns: {sorted(set(use)-set(names))}")
    factor = float(p.get("ct_position_to_mm", 10.0))
    parts = []
    reader = pd.read_csv(path, sep=r"\s+", names=names, header=None, comment="*", usecols=use,
                         compression="infer", chunksize=int(p.get("ct_chunksize", 200000)))
    with reader as chunks:
        for chunk in chunks:
            keep = np.isclose(array(chunk[zcol])*factor, float(p["ct_z_mm"]),
                              rtol=0, atol=float(p["ct_tolerance_mm"]))
            for key, value in filters.items():
                keep &= array(chunk[key]) == float(value)
            chunk = chunk.loc[keep]
            if chunk.empty:
                continue
            w = array(chunk[wcol]) if wcol else np.ones(len(chunk))
            if np.any(~np.isfinite(w)) or np.any(w < 0):
                raise ValueError(f"{path}: weights must be finite and nonnegative")
            if direct:
                xp, yp = array(chunk["x_prime"]), array(chunk["y_prime"])
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    xp = 1000*array(chunk["cx"])/array(chunk["cz"])
                    yp = 1000*array(chunk["cy"])/array(chunk["cz"])
            parts.append(pd.DataFrame({"x - coordinate": array(chunk[xcol])*factor,
                                       "y - coordinate": array(chunk[ycol])*factor,
                                       "x_prime": xp, "y_prime": yp, "weight": w}))
    if not parts:
        raise ValueError(f"{path}: no records at selected scoring surface")
    frame = pd.concat(parts, ignore_index=True)
    frame["theta"] = np.hypot(frame["x_prime"], frame["y_prime"])
    return frame


def selection(frame, p, plane, lib):
    """
    Apply the CT particle selection/cut to a surface frame.

    Args:
        frame: See the function body; the default is shown below.
        p: CT parameter dict.
        plane: Transverse plane ('x' / 'y', or 'xp' / 'yp' for the angular model).
        lib: Library module providing the CT helper functions.

    Returns:
        (selected values, kept mask, info).
    """
    mode = p.get("ct_cut_mode", "angle_percentile")
    q = frame.copy()
    common = p.get("ct_cut_scope", "per_plane") == "joint" or mode == "theta"
    needed = ["x - coordinate", "x_prime", "y - coordinate", "y_prime"] if common else [f"{plane} - coordinate", f"{plane}_prime"]
    finite = np.isfinite(q[needed].to_numpy()).all(axis=1) & (q["weight"].to_numpy() > 0)
    q = q.loc[finite]
    if q.empty:
        raise ValueError(f"No finite positive-weight particles in plane {plane}")
    info = {"cut_mode": mode, "cut_scope": "joint" if common else "per_plane",
            "rows_raw": len(frame), "rows_finite": len(q), "weight_finite": float(q.weight.sum())}
    if mode == "none":
        kept = q
    elif mode == "ellipse" and not common:
        kept = lib.ellipse_cut(q, pairs=[(f"{plane} - coordinate", f"{plane}_prime")],
                               peak_fraction=float(p["ellipse_peak_fraction"]), robust=True)
    elif mode == "angle_percentile" and not common:
        col = f"{plane}_prime"
        lo, hi = np.percentile(q[col], [float(p["angle_percentile_min"]), float(p["angle_percentile_max"])])
        kept = q.loc[q[col].between(lo, hi)]
        info.update(angle_lower=float(lo), angle_upper=float(hi))
    elif mode == "theta":
        # q contiene già soltanto la superficie CT selezionata.
        kept = lib.apply_dataset_cleaning_cut(
            q,
            cut_mode="theta",
            theta_percentile_min=float(
                p["theta_percentile_min"]
            ),
            theta_percentile_max=float(
                p["theta_percentile_max"]
            ),
            surface_column=None,
        )

    elif mode == "ellipse":
        # Il caso per_plane è già gestito sopra.
        # Qui rimane il caso joint.
        kept = lib.ellipse_cut(
            q,
            pairs=[
                ("x - coordinate", "x_prime"),
                ("y - coordinate", "y_prime"),
            ],
            peak_fraction=float(
                p["ellipse_peak_fraction"]
            ),
            robust=True,
        )

    elif mode == "angle_percentile":
        # Il caso per_plane è già gestito sopra.
        # Qui rimane il caso joint.
        lower = float(p["angle_percentile_min"])
        upper = float(p["angle_percentile_max"])

        if not (
            np.isfinite(lower)
            and np.isfinite(upper)
            and 0.0 <= lower < upper <= 100.0
        ):
            raise ValueError(
                "Angle percentiles must satisfy "
                "0 <= min < max <= 100."
            )

        keep = np.ones(
            len(q),
            dtype=bool,
        )

        for column in ("x_prime", "y_prime"):
            values = q[column].to_numpy(
                dtype=float
            )

            lo, hi = np.percentile(
                values,
                [lower, upper],
            )

            keep &= (
                (values >= lo)
                & (values <= hi)
            )

            info[f"{column}_lower"] = float(lo)
            info[f"{column}_upper"] = float(hi)

        kept = q.iloc[
            np.flatnonzero(keep)
        ].copy()
    else:
        raise ValueError(f"Unsupported ct_cut_mode: {mode}")
    if len(kept) < 20 or kept.weight.sum() <= 0:
        raise ValueError(f"Too few selected particles in plane {plane}: {len(kept)}")
    info.update(rows_selected=len(kept), weight_selected=float(kept.weight.sum()),
                retained_row_fraction=len(kept)/len(q), retained_weight_fraction=float(kept.weight.sum()/q.weight.sum()))
    return q, kept, info


def grid(half, target_dt, quality):
    """
    Uniform projection grid for a given half width and target step.

    Args:
        half: See the function body; the default is shown below.
        target_dt: See the function body; the default is shown below.
        quality: See the function body; the default is shown below.

    Returns:
        (t, edges, dt).
    """
    cfg = QUALITY[quality]
    n_required = max(cfg["base_n"], int(np.ceil(2*half/target_dt))+1)
    n = cfg["base_n"]
    while n < n_required and n < cfg["max_n"]:
        n = 2*(n-1)+1
    if n < n_required:
        raise ValueError(f"Retained tails require at least {n_required} samples to resolve the requested feature; "
                         f"quality limit={cfg['max_n']}. Tighten/inspect the scientific cut or use a higher quality. "
                         "No particles were silently discarded and no coarse grid was substituted.")
    t = np.linspace(-half,half,n)
    dt = float(t[1]-t[0])
    return t, np.r_[t-dt/2,t[-1]+dt/2], dt


def histograms(paths, coordinate, edges):
    """
    Histogram the projections of several files (train and validation).

    Args:
        paths: See the function body; the default is shown below.
        coordinate: See the function body; the default is shown below.
        edges: Bin edges.

    Returns:
        (angles, train, validation).
    """
    n = len(coordinate)
    groups = {}
    for path in paths:
        with np.load(path) as a:
            key = round(float(a["angle"]),8)
            h0 = np.histogram(a["t"],edges,weights=a["w"]*a["train"])[0]
            h1 = np.histogram(a["t"],edges,weights=a["w"]*(~a["train"]))[0]
            if key >= 180:
                key, h0, h1 = 0., h0[::-1], h1[::-1]
            if key not in groups:
                groups[key] = [np.zeros(n),np.zeros(n)]
            groups[key][0] += h0
            groups[key][1] += h1
    angles = np.array(sorted(groups))
    train = np.column_stack([groups[a][0] for a in angles])
    validation = np.column_stack([groups[a][1] for a in angles])
    return angles, train, validation


def reconvolve(profile, dt, sigma):
    """
    Convolve a profile with a Gaussian kernel via FFT.

    Args:
        profile: 1D projection profile.
        dt: Projection-grid step.
        sigma: Standard deviation.

    Returns:
        Profile array.
    """
    n = len(profile); size = next_fast_len(4*n); left = (size-n)//2
    padded = np.zeros(size); padded[left:left+n] = profile
    H = np.exp(-2*np.pi**2*sigma**2*rfftfreq(size,dt)**2)
    return irfft(rfft(padded)*H,size)[left:left+n]


def ct_prepare_projection_phases(runs, params):
    """
    Assign the reconstruction phases to the runs; optionally index the Gaussian y views with the x phase.

    Args:
        runs: CT run table (files and phases).
        params: Parameter dict.

    Returns:
        Table of phases.
    """
    table = pd.DataFrame(runs).copy()
    if table.empty or "file" not in table:
        raise ValueError("A nonempty manifest with a file column is required")
    for plane in ("x", "y"):
        source_column = f"phase_{plane}_deg"
        if source_column not in table:
            raise ValueError(f"Missing actual source phase column: {source_column}")
        values = pd.to_numeric(table[source_column], errors="coerce").to_numpy(float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Actual source phases must be finite: {source_column}")
        table[source_column] = values
        table[f"phase_{plane}_reconstruction_deg"] = values
        table[f"phase_{plane}_assignment"] = "actual_source_phase"
    enabled = params.get("ct_gaussian_phase_from_x", True)
    if not isinstance(enabled, (bool, np.bool_)):
        raise ValueError("ct_gaussian_phase_from_x must be a boolean")
    if enabled and params.get("ct_source_model_y", "gaussian") == "gaussian":
        table["phase_y_reconstruction_deg"] = table["phase_x_deg"].to_numpy(float)
        table["phase_y_assignment"] = "shared_horizontal_schedule_not_measured_rotation"
    return table


def ct3_fit_profile(counts, edges, lib, params):
    """
    Fit a profile with the bar-Gaussian model and return its Gaussian width.

    Args:
        counts: Histogram counts.
        edges: Bin edges.
        lib: Library module providing the CT helper functions.
        params: Parameter dict.

    Returns:
        (sigma, record).
    """
    import numpy as np
    fit = lib.fit_bar_gaussian_histogram(
        counts, edges,
        rectangular=bool(params.get("ct_fit_rectangular", False)),
        quadrature_order=int(params.get("ct_fit_quadrature_order", 24)),
    )
    sigma = float(fit["sigma_gaussian"])
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("The bar-Gaussian fit returned an invalid Gaussian sigma.")
    keep = ("mu", "a", "b", "sigma_gaussian", "sigma_intrinsic",
            "sigma_total", "intrinsic_support_width", "intrinsic_plateau_width",
            "deviance", "degrees_of_freedom")
    record = {key: float(fit[key]) for key in keep}
    jac = np.asarray(fit["optimizer_result"].jac, dtype=float)
    record["jacobian_condition"] = float(np.linalg.cond(jac))
    return sigma, record


def ct3_select_lambda(train, validation, dt, sigmas, lib, quality, branch):
    """
    Choose the Wiener lambda on train/validation projections.

    Args:
        train: See the function body; the default is shown below.
        validation: See the function body; the default is shown below.
        dt: Projection-grid step.
        sigmas: Standard deviation (units as in the name/context).
        lib: Library module providing the CT helper functions.
        quality: See the function body; the default is shown below.
        branch: See the function body; the default is shown below.

    Returns:
        (lambda, history, warnings).
    """
    import numpy as np
    sigmas = np.broadcast_to(np.asarray(sigmas, float), (train.shape[1],))
    if not np.all(np.isfinite(sigmas)) or np.any(sigmas < 0):
        raise ValueError("Invalid per-view scattering widths.")
    if not np.any(sigmas):
        return 0.0, [], []
    cfg = QUALITY[quality]
    indices = np.unique(np.linspace(
        0, train.shape[1]-1, min(cfg["cv_views"], train.shape[1]), dtype=int))
    history = []
    for lam in np.logspace(-12, 2, cfg["candidates"]):
        errors = []
        for j in indices:
            if train[:, j].sum() <= 0 or validation[:, j].sum() <= 0:
                continue
            sigma = float(sigmas[j])
            clean, _ = lib.ct_wiener(train[:, j], dt, sigma, float(lam))
            predicted = reconvolve(clean, dt, sigma)
            target = lib.ct_normalize(validation[:, j], dt)
            errors.append(float(np.sum((predicted-target)**2) /
                                max(np.sum(target**2), 1e-300)))
        if not errors:
            raise ValueError("Independent train/validation profiles are required.")
        history.append({"branch": branch, "lambda": float(lam),
                        "validation_relative_l2_squared": float(np.mean(errors)),
                        "n_views": len(errors)})
    best = int(np.argmin([r["validation_relative_l2_squared"] for r in history]))
    warnings = []
    if best in (0, len(history)-1):
        warnings.append(f"{branch}: lambda minimum is at a search boundary.")
    return history[best]["lambda"], history, warnings


def tomography(paths, ranges, scale, p, plane, lib):
    """
    Three independent branches (measured, configured scattering, fitted Gaussian) of the same selected projections: profiles, sinograms and CT.

    Args:
        paths: See the function body; the default is shown below.
        ranges: See the function body; the default is shown below.
        scale: See the function body; the default is shown below.
        p: CT parameter dict.
        plane: Transverse plane ('x' / 'y', or 'xp' / 'yp' for the angular model).
        lib: Library module providing the CT helper functions.

    Returns:
        Dict of branch data.
    """
    import numpy as np
    if not ranges or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Plane {plane}: invalid cache or geometric scale.")
    quality = p.get("ct_quality", "standard")
    cfg = QUALITY[quality]
    model = p.get(f"ct_source_model_{plane}", "bar")
    half = float(max(ranges))*1.05 + 1e-9
    feature = (float(p.get(f"bar_full_height_{plane}", .2)) if model == "bar"
               else float(p.get("ct_gaussian_feature_scale", 1.)))
    if not np.isfinite(feature) or feature <= 0:
        raise ValueError("A finite positive feature scale is required.")
    sigma_mm = float(lib.ct_scattering_sigma(p, plane))
    sigma_model = sigma_mm / float(scale)
    weighted = False
    for path in paths:
        with np.load(path) as cache:
            weighted |= not np.allclose(cache["w"], 1.0, rtol=0, atol=1e-12)

    def evaluate(t, edges, dt):
        angles, train, validation = histograms(paths, t, edges)
        nviews = len(angles)
        if not nviews:
            raise ValueError(f"Plane {plane}: no measured projections.")
        counts = train + validation
        measured = np.column_stack([
            lib.ct_normalize(counts[:, j], dt) for j in range(nviews)])
        warnings, fits, diagnostics, history = [], [], [], []
        if weighted:
            warnings.append("Non-unit particle weights: bar-fit deviance is a shape "
                            "objective, not a calibrated Poisson goodness-of-fit.")
        fit_profiles = np.full_like(measured, np.nan)
        sigma_fit = np.full(nviews, np.nan)
        sigma_train = np.full(nviews, np.nan)
        fit_available = model == "bar"
        fit_reason = ""
        if not fit_available:
            fit_reason = ("Gaussian source: a Gaussian profile alone does not separate "
                          "intrinsic width and scattering. No total-width removal was performed.")
        else:
            for j, angle in enumerate(angles):
                try:
                    st, _ = ct3_fit_profile(train[:, j], edges, lib, p)
                    sf, record = ct3_fit_profile(counts[:, j], edges, lib, p)
                    sigma_train[j], sigma_fit[j] = st, sf
                    fit_profiles[:, j] = lib.ct_normalize(lib.bar_gaussian_pdf(
                        t, record["mu"], record["a"], record["b"], sf), dt)
                    fits.append({"plane": plane, "angle_deg": float(angle),
                                 "status": "ok", "coordinate_units": "normalized t",
                                 "sigma_fit_mm": sf*scale,
                                 "sigma_training_mm": st*scale,
                                 "sigma_model_mm": sigma_mm,
                                 "sigma_fit_minus_model_mm": sf*scale-sigma_mm,
                                 **record})
                    if record["jacobian_condition"] > 1e10:
                        warnings.append(f"Fit at {angle:g} deg is poorly conditioned; "
                                        "the Gaussian component may not be identifiable.")
                except Exception as exc:
                    fits.append({"plane": plane, "angle_deg": float(angle),
                                 "status": "failed", "message": str(exc)})
                    fit_available = False
                    fit_reason = ("At least one bar-Gaussian fit failed. The entire fit "
                                  "CT branch is unavailable: no angles were silently removed.")
            if fit_available:
                warnings.append("The fitted Gaussian component can include effects other "
                                "than scattering; it is not an independent scattering measurement.")
        if not fit_available:
            warnings.append(fit_reason)

        before_image, gap = lib.ct_inverse_radon(measured, angles, dt, p)
        result = {"coordinate": t, "dt": float(dt), "angles_deg": angles,
                  "observed_angles_deg": angles.copy(), "observed_sinogram": measured,
                  "sinogram_before": measured, "image_before": before_image,
                  "fit_branch_available": bool(fit_available),
                  "fit_branch_reason": fit_reason, "fit_diagnostics": fits,
                  "fitted_profiles": fit_profiles,
                  "sigma_fit_normalized": sigma_fit,
                  "sigma_fit_mm": sigma_fit*scale,
                  "sigma_fit_training_normalized": sigma_train,
                  "max_gap_deg": gap, "lambda_history": history,
                  "deconvolution_diagnostics": diagnostics, "warnings": warnings}
        for branch, training_sigmas, final_sigmas, available in (
            ("after", np.full(nviews, sigma_model), np.full(nviews, sigma_model), True),
            ("fit", sigma_train, sigma_fit, fit_available),
        ):
            if not available:
                result[f"sinogram_{branch}"] = np.full_like(measured, np.nan)
                result[f"image_{branch}"] = np.full_like(before_image, np.nan)
                result[f"lambda_{branch}"] = None
                continue
            lam, branch_history, branch_warnings = ct3_select_lambda(
                train, validation, dt, training_sigmas, lib, quality, branch)
            history.extend(branch_history)
            warnings.extend(branch_warnings)
            cleaned = []
            for j, angle in enumerate(angles):
                kernel_sigma = float(final_sigmas[j])
                #clean, info = lib.ct_wiener(
                #    measured[:, j], dt, kernel_sigma, lam if kernel_sigma else 1.)
                clean, info = lib.ct_wiener(
                    counts[:, j],       # Conteggi non normalizzati
                    dt,
                    kernel_sigma,
                    lam if kernel_sigma else 1.,
                )
                cleaned.append(clean)
                diagnostics.append({"plane": plane, "branch": branch,
                                    "angle_deg": float(angle), "lambda": lam,
                                    "kernel_sigma_normalized": kernel_sigma,
                                    "kernel_sigma_mm": kernel_sigma*scale,
                                    "cv_kernel_sigma_normalized": float(training_sigmas[j]),
                                    **info})
            sinogram = np.column_stack(cleaned)
            image, _ = lib.ct_inverse_radon(sinogram, angles, dt, p)
            result[f"sinogram_{branch}"] = sinogram
            result[f"image_{branch}"] = image
            result[f"lambda_{branch}"] = lam
        for stage in ("before", "after", "fit"):
            image = result[f"image_{stage}"]
            available = np.all(np.isfinite(image))
            result[f"mass_{stage}"] = float(image.sum()*dt**2) if available else None
            result[f"negative_fraction_{stage}"] = (float(np.maximum(-image, 0).sum() /
                max(np.abs(image).sum(), 1e-300)) if available else None)
        return result

    t, edges, dt = grid(half, feature/cfg["samples_feature"], quality)
    data = evaluate(t, edges, dt)
    convergence = {}
    if 2*(len(t)-1)+1 <= cfg["max_n"]:
        fine_t = np.linspace(-half, half, 2*(len(t)-1)+1)
        fine_dt = float(fine_t[1]-fine_t[0])
        fine_edges = np.r_[fine_t-fine_dt/2, fine_t[-1]+fine_dt/2]
        fine = evaluate(fine_t, fine_edges, fine_dt)
        for stage in ("before", "after", "fit"):
            coarse_image = data[f"image_{stage}"]
            fine_image = fine[f"image_{stage}"][::2, ::2]
            if np.all(np.isfinite(coarse_image)) and np.all(np.isfinite(fine_image)):
                convergence[stage] = float(np.linalg.norm(fine_image-coarse_image) /
                                          max(np.linalg.norm(coarse_image), 1e-300))
        if any(value > .15 for value in convergence.values()):
            data = fine
            data["warnings"].append("Finer COMMON grid adopted after a >15% CT change; "
                                    "further convergence has not been demonstrated.")
    else:
        data["warnings"].append("No extra grid-refinement check within the memory budget.")
    data.update(method="tomography", source_model=model, projection_mode="angular_scan",
                real_view_count=len(data["angles_deg"]), synthetic_view_count=0,
                grid_half_width=half, grid_n=len(data["coordinate"]),
                sigma_scattering_mm=sigma_mm, scale_mm=float(scale),
                grid_refinement_relative_l2=convergence,
                comparison_population="same selected measured profiles in all three branches")
    data["measured_sinogram"] = data["sinogram_before"]
    data["sinogram"] = data["sinogram_after"]
    data["image"] = data["image_after"]
    data["lambda"] = data["lambda_after"]
    data["mass"] = data["mass_after"]
    data["negative_fraction"] = data["negative_fraction_after"]
    return data


def frame(value):
    """
    Convert to DataFrame.

    Args:
        value: See the function body; the default is shown below.

    Returns:
        DataFrame.
    """
    if isinstance(value, pd.DataFrame):
        return value.copy()
    return pd.DataFrame(value) if value is not None else pd.DataFrame()


def align(frame, angles, column):
    """
    Align a column to a set of angles.

    Args:
        frame: See the function body; the default is shown below.
        angles: Projection angles [deg].
        column: Name of the DataFrame column to use.

    Returns:
        Array.
    """
    values = np.full(len(angles), np.nan)
    if frame.empty:
        return values
    if "angle_deg" not in frame or column not in frame:
        raise ValueError(f"Diagnostics need angle_deg and {column}.")
    a = pd.to_numeric(frame["angle_deg"], errors="coerce").to_numpy(float)
    s = pd.to_numeric(frame[column], errors="coerce").to_numpy(float)
    for i, angle in enumerate(angles):
        selected = s[np.isclose(a, angle, rtol=0, atol=1e-7)]
        finite = selected[np.isfinite(selected)]
        if len(finite) and not np.allclose(finite, finite[0], rtol=1e-10, atol=1e-12):
            raise ValueError(f"Conflicting kernel widths for angle {angle:g} deg.")
        if len(finite):
            values[i] = finite[0]
    return values


def vector(values, angles, name):
    """
    Broadcast or validate a vector with one value per angle.

    Args:
        values: Input values.
        angles: Projection angles [deg].
        name: Name used in error messages.

    Returns:
        Array.
    """
    a = np.asarray(values, dtype=float).squeeze()
    if a.ndim == 0:
        return np.full(len(angles), float(a))
    if a.ndim != 1 or len(a) != len(angles):
        raise ValueError(f"{name} must have one value per CT angle.")
    return a.copy()

def build_scattering_sigma_comparison(
    result,
    *,
    make_figure=True,
):
    """
    Compare the stored CT scattering kernels with the stored fitted Gaussian widths.

    Args:
        result: Result dict returned by the analysis.
        make_figure: See the function body; the default is shown below. Default: True.

    Returns:
        (per-view DataFrame, summary, 2x2 figure).
    """
    import matplotlib.pyplot as plt
    rows = []
    top_diagnostics = frame(result.get("view_diagnostics"))
    fit_diagnostics = frame(result.get("fit_diagnostics"))
    for plane in ("x", "y"):
        data = result[plane]
        angles = np.asarray(data["angles_deg"], dtype=float)
        if angles.ndim != 1 or not len(angles) or not np.isfinite(angles).all():
            raise ValueError(f"Invalid stored CT angles for plane {plane}.")
        diag = top_diagnostics.copy()
        if diag.empty:
            diag = frame(data.get("deconvolution_diagnostics"))
        if "plane" in diag:
            diag = diag.loc[diag["plane"].astype(str).str.lower() == plane]
        def actual_kernel(branch):
            if diag.empty or not {"branch", "kernel_sigma_mm", "angle_deg"}.issubset(diag):
                return None
            subset = diag.loc[diag["branch"] == branch]
            return align(subset, angles, "kernel_sigma_mm") if not subset.empty else None
        model = actual_kernel("after")
        model_source = "executed physical kernel diagnostics"
        if model is None:
            if "sigma_scattering_mm" not in data:
                raise ValueError(f"Plane {plane}: stored sigma_scattering_mm is missing.")
            model = vector(data["sigma_scattering_mm"], angles, "sigma_scattering_mm")
            model_source = "stored spatial scattering sigma"
        if not np.isfinite(model).all() or np.any(model < 0):
            raise ValueError(f"Plane {plane}: invalid stored physical kernel sigmas.")
        fitted = actual_kernel("fit")
        fit_source = "executed fitted kernel diagnostics"
        if fitted is None:
            fit_source = "stored per-view fitted sigma"
            if "sigma_fit_mm" in data:
                fitted = vector(data["sigma_fit_mm"], angles, "sigma_fit_mm")
            else:
                fd = fit_diagnostics.copy()
                if "plane" in fd:
                    fd = fd.loc[fd["plane"].astype(str).str.lower() == plane]
                else:
                    fd = frame(data.get("fit_diagnostics"))
                if not fd.empty and "sigma_fit_mm" in fd:
                    fitted = align(fd, angles, "sigma_fit_mm")
                else:
                    fitted = np.full(len(angles), np.nan)
        branch_used = bool(data.get("fit_branch_available",
            "image_fit" in data and np.isfinite(data["image_fit"]).all()))
        if branch_used and not np.isfinite(fitted).all():
            raise ValueError(f"Plane {plane}: the fitted branch is marked available but some fitted sigmas are missing.")
        reason = data.get("fit_branch_reason", "")
        for i, angle in enumerate(angles):
            valid_fit = bool(np.isfinite(fitted[i]) and fitted[i] >= 0)
            if np.isfinite(fitted[i]) and fitted[i] < 0:
                raise ValueError("A fitted Gaussian width cannot be negative.")
            difference = float(fitted[i]-model[i]) if valid_fit else np.nan
            relative = 100*difference/model[i] if valid_fit and model[i] > 0 else np.nan
            ratio = fitted[i]/model[i] if valid_fit and model[i] > 0 else np.nan
            rows.append({"plane": plane, "angle_deg": float(angle),
                "source_model": data.get("source_model", result.get("parameters", {}).get(f"ct_source_model_{plane}", "")),
                "sigma_scattering_mm": float(model[i]),
                "sigma_fit_gaussian_mm": float(fitted[i]) if valid_fit else np.nan,
                "difference_mm": difference, "difference_um": 1000*difference,
                "relative_difference_percent": relative, "sigma_fit_over_scattering": ratio,
                "fit_value_available": valid_fit,
                "fit_kernel_used_in_CT": bool(branch_used and valid_fit),
                "relative_difference_defined": bool(valid_fit and model[i] > 0),
                "physical_sigma_source": model_source, "fitted_sigma_source": fit_source,
                "note": (reason if not branch_used else "") or
                        ("Zero modeled scattering: relative difference undefined" if model[i] == 0 else "")})
    table = pd.DataFrame(rows).sort_values(["plane", "angle_deg"]).reset_index(drop=True)
    summary = []
    for plane, g in table.groupby("plane", sort=False):
        valid = g.loc[g.fit_value_available]
        delta = valid.difference_mm.to_numpy(float)
        fitted = valid.sigma_fit_gaussian_mm.to_numpy(float)
        summary.append({"plane": plane, "n_views": len(g), "n_valid_fits": len(valid),
            "sigma_scattering_min_mm": float(g.sigma_scattering_mm.min()),
            "sigma_scattering_max_mm": float(g.sigma_scattering_mm.max()),
            "sigma_fit_mean_mm": float(fitted.mean()) if fitted.size else np.nan,
            "sigma_fit_median_mm": float(np.median(fitted)) if fitted.size else np.nan,
            "sigma_fit_std_across_angles_mm": float(fitted.std(ddof=1)) if fitted.size > 1 else np.nan,
            "mean_difference_mm": float(delta.mean()) if delta.size else np.nan,
            "mean_absolute_difference_mm": float(np.abs(delta).mean()) if delta.size else np.nan,
            "rms_difference_mm": float(np.sqrt(np.mean(delta**2))) if delta.size else np.nan})
    summary = pd.DataFrame(summary)

    if not make_figure:
        return table, summary, None

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 8),
        sharex="col",
        gridspec_kw={
            "height_ratios": [2, 1],
        },
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex="col",
                              gridspec_kw={"height_ratios": [2, 1]})
    for col, plane in enumerate(("x", "y")):
        g = table.loc[table.plane == plane]
        axes[0, col].plot(g.angle_deg, g.sigma_scattering_mm, "--", color="tab:blue", linewidth=2,
                          label="Configured spatial scattering")
        axes[0, col].plot(g.angle_deg, g.sigma_fit_gaussian_mm, "o-", color="tab:orange", linewidth=1.5,
                          markersize=5, label="Fitted Gaussian component")
        axes[0, col].set_title(f"Plane {plane.upper()}", fontsize=22, fontweight="bold")
        axes[0, col].set_ylabel("Kernel sigma [mm]", fontsize=16, fontweight="bold")
        axes[1, col].plot(g.angle_deg, g.difference_mm, "o-", color="tab:red", markersize=4)
        axes[1, col].axhline(0, color="0.4", linestyle=":", linewidth=1)
        axes[1, col].set_ylabel("Fit - scattering [mm]", fontsize=16, fontweight="bold")
        if not g.fit_value_available.any():
            axes[0, col].text(.5, .5, "No identifiable fitted Gaussian component",
                              transform=axes[0, col].transAxes, ha="center", color="0.4")
            axes[1, col].text(.5, .5, "Difference unavailable",
                              transform=axes[1, col].transAxes, ha="center", color="0.4")
        for axis in axes[:, col]:
            axis.grid(alpha=.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(.5, .97))
    fig.suptitle("CT kernel comparison - stored run values", y=.995)
    fig.supxlabel("Effective reconstruction angle [deg]")
    fig.tight_layout(rect=[0, .035, 1, .92])
    return table, summary, fig

def ct_geometry(params, plane, phase):
    """
    Scale in mm and projection angle of the normalized bar for a given phase.

    Args:
        params: Parameter dict.
        plane: Transverse plane ('x' / 'y', or 'xp' / 'yp' for the angular model).
        phase: See the function body; the default is shown below.

    Returns:
        (scale, angle mod 180, sign).
    """
    np = _ct_np
    direct = params.get("ct_ab_" + plane)
    if direct is not None:
        a, b = map(float, direct)
    else:
        alpha = float(params["twiss_alpha_" + plane])
        beta = float(params["twiss_beta_" + plane])
        eps = float(params["twiss_emittance_" + plane])
        if not np.all(np.isfinite([alpha, beta, eps])) or beta <= 0 or eps <= 0:
            raise ValueError("Parametri fissi della trasformazione sorgente non validi")
        matrix = params.get("ct_transfer_" + plane)
        if matrix is None:
            m11 = 1.0
            m12 = (float(params["ct_z_mm"]) - float(params["twiss_reference_z_mm"])) * 1e-3
        else:
            matrix = np.asarray(matrix, float)
            if matrix.shape != (2, 2) or not np.all(np.isfinite(matrix)):
                raise ValueError("Matrice di trasporto CT non valida")
            m11, m12 = matrix[0]
        a = m11 * np.sqrt(eps * beta) - m12 * alpha * np.sqrt(eps / beta)
        b = m12 * np.sqrt(eps / beta)
    scale = float(np.hypot(a, b))
    angle = float(np.degrees(np.arctan2(b, a)) - float(phase))
    #angle = float (phase)
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(angle):
        raise ValueError("Geometria di proiezione non valida")
    sign = -1.0 if int(np.floor(angle / 180.0)) % 2 else 1.0
    print(f"ct_geometry: plane={plane}, phase={phase}, scale={scale}, angle={angle}, sign={sign}")
    return scale, angle % 180.0, sign


def ct_normalize(profile, dt):
    """
    Normalize a profile to unit area.

    Args:
        profile: 1D projection profile.
        dt: Projection-grid step.

    Returns:
        Profile.
    """
    area = float(_ct_np.sum(profile) * dt)
    if not _ct_np.isfinite(area) or area <= 0:
        raise ValueError("Profilo senza massa positiva")
    return profile / area


def ct_wiener(profile, dt, sigma, regularization):
    """
    Wiener deconvolution of an unnormalized profile, with clipping/cropping and final normalization.

    Args:
        profile: 1D projection profile.
        dt: Projection-grid step.
        sigma: Standard deviation.
        regularization: See the function body; the default is shown below.

    Returns:
        (clean profile, diagnostics dict).
    """
    np = _ct_np

    measured = np.asarray(profile, dtype=float)

    if measured.ndim != 1 or measured.size < 3:
        raise ValueError(
            "Il profilo deve essere un array 1D con almeno tre punti."
        )

    if not np.all(np.isfinite(measured)):
        raise ValueError(
            "Il profilo contiene valori non finiti."
        )

    dt = float(dt)
    sigma = float(sigma)

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt deve essere finito e positivo.")

    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma deve essere finita e non negativa.")

    area = float(np.sum(measured) * dt)

    if not np.isfinite(area) or area <= 0:
        raise ValueError("Profilo senza massa positiva.")

    if sigma == 0:
        return ct_normalize(measured, dt), {
            "negative_fraction": 0.0,
            "forward_relative_l2": 0.0,
            "crop_fraction": 0.0,
        }

    lam = float(regularization)

    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("ct_wiener: lambda deve essere positiva.")

    n = len(measured)
    size = next_fast_len(4 * n)
    left = (size - n) // 2

    padded = np.zeros(size)
    padded[left:left + n] = measured

    H = np.exp(
        -2 * np.pi**2 * sigma**2 * rfftfreq(size, dt)**2
    )

    # Deconvoluzione prima della normalizzazione.
    signed = irfft(
        rfft(padded) * H / (H**2 + lam),
        size,
    )

    negative = float(
        np.maximum(-signed, 0).sum()
        / max(np.abs(signed).sum(), 1e-300)
    )

    positive = np.maximum(signed, 0)

    lost = (
        1
        - positive[left:left + n].sum()
        / max(positive.sum(), 1e-300)
    )

    # Normalizzazione soltanto dopo la deconvoluzione.
    clean = ct_normalize(
        positive[left:left + n],
        dt,
    )

    check = np.zeros(size)
    check[left:left + n] = clean

    reco = irfft(
        rfft(check) * H,
        size,
    )[left:left + n]

    # Copia normalizzata usata solo per la diagnostica:
    # non è l'ingresso della deconvoluzione.
    measured_normalized = ct_normalize(measured, dt)

    residual = float(
        np.linalg.norm(reco - measured_normalized)
        / max(np.linalg.norm(measured_normalized), 1e-300)
    )

    return clean, {
        "negative_fraction": negative,
        "forward_relative_l2": residual,
        "crop_fraction": float(max(lost, 0)),
    }


def ct_inverse_radon(sinogram, angles, dt, params):
    """
    Inverse Radon transform of a sinogram (filtered back projection).

    Args:
        sinogram: See the function body; the default is shown below.
        angles: Projection angles [deg].
        dt: Projection-grid step.
        params: Parameter dict.

    Returns:
        (image, maximum angular gap).
    """
    np = _ct_np
    angles = np.asarray(angles, float)
    if len(angles) < 3:
        raise ValueError("Meno di tre orientazioni distinte: manca informazione tomografica")
    gaps = np.diff(np.r_[angles, angles[0] + 180.0])
    if gaps.max() > float(params.get("ct_max_angular_gap_deg", 15.0)):
        raise ValueError(f"Copertura angolare insufficiente: gap massimo {gaps.max():.3f} gradi")
    weights = (gaps + np.roll(gaps, 1)) / 2.0
    weighted = sinogram * (len(angles) * weights / 180.0)[None, :]
    # Convenzione fisica t=u*cos(theta)+v*sin(theta), righe v crescenti.
    image = iradon(
        weighted, theta=-angles, output_size=sinogram.shape[0],
        filter_name=params.get("ct_radon_filter", "ramp"), interpolation="linear",
        circle=False, preserve_range=True,
    ) / dt
    return image, float(gaps.max())


def ct_validate_scatterer_table(scatterer_table):
    """
    Validate the CT scatterer table.

    Args:
        scatterer_table: Table of scatterers (component, kind, positions, sigmas).

    Returns:
        DataFrame.
    """
    import numpy as np
    import pandas as pd
    cols=["component","name","kind","z_mm","z_start_mm","z_end_mm","sigma_xp","sigma_yp"]
    numeric=["z_mm","z_start_mm","z_end_mm","sigma_xp","sigma_yp"]
    table=pd.DataFrame(scatterer_table).copy() if scatterer_table is not None else pd.DataFrame(columns=cols)
    if not table.empty:
        table=table.replace(r"^\s*$",np.nan,regex=True).dropna(how="all")
    if table.empty:
        return pd.DataFrame({c:pd.Series(dtype=float if c in numeric else str) for c in cols})
    missing=set(cols)-set(table)
    if missing:raise ValueError(f"Missing scatterer columns: {sorted(missing)}")
    table=table[cols].copy()
    for c in ("component","name","kind"):
        if table[c].isna().any():raise ValueError(f"Every configured row requires {c}")
        table[c]=table[c].astype(str).str.strip()
        if table[c].eq("").any():raise ValueError(f"Every configured row requires {c}")
    table["kind"]=table["kind"].str.lower()
    if not set(table["kind"]).issubset({"point","distributed_total","distributed_rate"}):
        raise ValueError("kind must be point, distributed_total or distributed_rate")
    for c in numeric:
        values = table[c].astype("string").str.strip().str.replace(",", ".", regex=False)
        table[c] = pd.to_numeric(values, errors="coerce")
    for _,row in table.iterrows():
        label=f"Scatterer {row['name']!r}"
        if not np.all(np.isfinite([row["sigma_xp"],row["sigma_yp"]])) or min(row["sigma_xp"],row["sigma_yp"])<0:
            raise ValueError(label+": enter finite nonnegative sigma_xp and sigma_yp")
        if row["kind"]=="point":
            if not np.isfinite(row["z_mm"]):raise ValueError(label+": z_mm is required")
        elif not np.all(np.isfinite([row["z_start_mm"],row["z_end_mm"]])) or row["z_end_mm"]<=row["z_start_mm"]:
            raise ValueError(label+": require finite z_start_mm < z_end_mm")
    return table.reset_index(drop=True)


def ct_scatterer_records(scatterer_table):
    """
    Convert a scatterer table to a list of records.

    Args:
        scatterer_table: Table of scatterers (component, kind, positions, sigmas).

    Returns:
        List of dicts.
    """
    table=ct_validate_scatterer_table(scatterer_table)
    return table.astype(object).where(table.notna(),None).to_dict(orient="records")


def ct_scattering_sigma(params,plane,row=None):
    """
    Spatial scattering sigma [mm] from the scatterer table only; an empty table gives zero.

    Args:
        params: Parameter dict.
        plane: Transverse plane ('x' / 'y', or 'xp' / 'yp' for the angular model).
        row: See the function body; the default is shown below. Default: None.

    Returns:
        Float.
    """
    import numpy as np
    if plane not in ("x","y"):raise ValueError("plane must be x or y")
    if "scatterer_table" not in params:raise ValueError("Missing scatterer_table; use [] explicitly for no scatterers")
    table=ct_validate_scatterer_table(params["scatterer_table"])
    if table.empty:return 0.0
    z=float(params["ct_z_mm"])
    if not np.isfinite(z):raise ValueError("ct_z_mm must be finite")
    column="sigma_xp" if plane=="x" else "sigma_yp"
    variance=0.0
    for _,item in table.iterrows():
        sigma=float(item[column])
        if item["kind"]=="point":
            distance=z-float(item["z_mm"])
            if distance>0:variance+=(sigma*1e-3*distance)**2
        else:
            start,end=float(item["z_start_mm"]),float(item["z_end_mm"])
            stop=min(z,end)
            if stop<=start:continue
            q=sigma**2 if item["kind"]=="distributed_rate" else sigma**2/(end-start)
            length=stop-start;d=z-stop
            variance+=q*1e-6*length*(d*d+d*length+length*length/3.)
    if not np.isfinite(variance) or variance<0:raise ValueError("Invalid scattering variance")
    return float(np.sqrt(variance))


def ct_build_sigma_phase_table(result):
    """
    Align the spatial sigmas to the manifest phases using the effective geometry diagnostics.

    Args:
        result: Result dict returned by the analysis.

    Returns:
        DataFrame.
    """
    import numpy as np
    import pandas as pd
    diagnostics = pd.DataFrame(result.get("diagnostics", []))
    required = {"plane", "effective_angle_deg", "actual_source_phase_deg",
                "reconstruction_phase_deg", "phase_assignment", "file"}
    if not required.issubset(diagnostics.columns):
        raise ValueError(f"Diagnostiche di fase mancanti: {sorted(required-set(diagnostics.columns))}")
    rows = []
    for plane in ("x", "y"):
        data = result[plane]
        angles = np.asarray(data["angles_deg"], float)
        if angles.ndim != 1 or not len(angles) or not np.isfinite(angles).all():
            raise ValueError(f"Angoli non validi nel piano {plane}")
        model = np.asarray(data["sigma_scattering_mm"], float).reshape(-1)
        if model.size == 1:
            model = np.full(len(angles),model[0])
        if model.size != len(angles) or not np.isfinite(model).all() or np.any(model<0):
            raise ValueError(f"Sigma di scattering non valide nel piano {plane}")
        if not np.allclose(model,model[0],rtol=1e-10,atol=1e-12):
            raise ValueError(f"Kernel non costante in {plane}: non imposto una linea costante artificiale")
        fitted = np.asarray(data.get("sigma_fit_mm",np.full(len(angles),np.nan)),float).reshape(-1)
        if fitted.size != len(angles):
            raise ValueError(f"Una sigma fittata per vista e' richiesta in {plane}")
        fd = pd.DataFrame(data.get("fit_diagnostics",[]))
        for record in diagnostics.loc[diagnostics.plane.eq(plane)].to_dict("records"):
            angle=float(record["effective_angle_deg"])
            distance=np.abs((angles-angle+90.)%180.-90.)
            matches=np.flatnonzero(distance<1e-6)
            if len(matches)!=1:
                raise ValueError(f"Allineamento fase/vista ambiguo: {plane}, angolo {angle}")
            j=int(matches[0]); value=float(fitted[j])
            status="unavailable"; condition=np.nan
            if not fd.empty and "angle_deg" in fd:
                fangle=pd.to_numeric(fd.angle_deg,errors="coerce").to_numpy(float)
                hit=fd.loc[np.abs((fangle-angle+90.)%180.-90.)<1e-6]
                if len(hit)==1:
                    item=hit.iloc[0];status=str(item.get("status","unknown"))
                    condition=float(item.get("jacobian_condition",np.nan))
            rows.append(dict(
                plane=plane,file=record["file"],
                surface_z_mm=float(result["parameters"]["ct_z_mm"]),
                source_phase_deg=float(record["actual_source_phase_deg"]),
                reconstruction_phase_deg=float(record["reconstruction_phase_deg"]),
                effective_angle_deg=float(angles[j]),
                phase_assignment=str(record["phase_assignment"]),
                sigma_scattering_mm=float(model[j]),sigma_fit_mm=value,
                fit_status=status,jacobian_condition=condition,
                fit_branch_available=bool(data.get("fit_branch_available",False)),
                fit_branch_reason=str(data.get("fit_branch_reason","")),
            ))
    table=pd.DataFrame(rows)
    table["files_in_effective_view"]=table.groupby(["plane","effective_angle_deg"])["file"].transform("nunique")
    table["difference_mm"]=table.sigma_fit_mm-table.sigma_scattering_mm
    return table.sort_values(["plane","reconstruction_phase_deg","file"]).reset_index(drop=True)


def ct_plot_sigma_vs_phase(
    result,
    phase_axis="reconstruction_phase_deg",
):
    """
    Two panels (x and y) of sigma versus phase; no new fits.

    Args:
        result: Result dict returned by the analysis.
        phase_axis: See the function body; the default is shown below. Default: 'reconstruction_phase_deg'.

    Returns:
        (table, figure).
    """

    import numpy as np
    import matplotlib.pyplot as plt

    labels = {
        "reconstruction_phase_deg":
            "Initial phase used for reconstruction [deg]",

        "source_phase_deg":
            "Actual initial source phase [deg]",

        "effective_angle_deg":
            "Effective projection angle [deg]",
    }

    if phase_axis not in labels:
        raise ValueError(
            f"Asse non supportato: {phase_axis}"
        )

    label_size = 16
    title_size = 22
    tick_size = 13
    legend_size = 10
    note_size = 9

    table = ct_build_sigma_phase_table(result)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(18, 7),
        layout="constrained",
    )

    for ax, plane in zip(axes, ("x", "y")):
        part = (
            table.loc[table.plane.eq(plane)]
            .sort_values(phase_axis)
        )

        # Elimina soltanto copie esatte della stessa vista/fase.
        part = part.drop_duplicates(
            [phase_axis, "effective_angle_deg"]
        )

        ax.axhline(
            float(part.sigma_scattering_mm.iloc[0]),
            color="tab:orange",
            linewidth=2.2,
            linestyle="--",
            label="Configured scattering: total spatial kernel",
        )

        valid = (
            np.isfinite(part.sigma_fit_mm)
            & part.sigma_fit_mm.ge(0)
        )

        y = part.sigma_fit_mm.where(valid)

        duplicate_x = (
            part[phase_axis]
            .duplicated(keep=False)
            .any()
        )

        ax.plot(
            part[phase_axis],
            y,
            color="tab:blue",
            marker="o",
            markersize=4,
            linestyle="None" if duplicate_x else "-",
            label="Fitted Gaussian component",
        )

        assigned = (
            part.phase_assignment
            .ne("actual_source_phase")
            .any()
        )

        notes = []

        if assigned:
            notes.append(
                "Assigned phase schedule: "
                "not independently measured rotations"
            )

        if not valid.any():
            notes.append(
                "Gaussian-component fit unavailable "
                "(see branch diagnostics)"
            )

        elif not bool(part.fit_branch_available.all()):
            notes.append(
                "Fit CT branch unavailable; finite fitted "
                "widths shown for diagnostics"
            )

        if part.files_in_effective_view.gt(1).any():
            notes.append(
                "Some phases share a pooled effective-view fit"
            )

        if notes:
            ax.text(
                0.02,
                0.98,
                "\n".join(notes),
                transform=ax.transAxes,
                va="top",
                fontsize=note_size,
                fontweight="bold",
                bbox={
                    "facecolor": "white",
                    "alpha": 0.85,
                    "edgecolor": "none",
                },
            )

        ax.set_title(
            "Horizontal plane"
            if plane == "x"
            else "Vertical plane",
            fontsize=title_size,
            fontweight="bold",
            pad=12,
        )

        ax.set_xlabel(
            labels[phase_axis],
            fontsize=label_size,
            fontweight="bold",
        )

        # Carattere Unicode per avere anche sigma in grassetto.
        ax.set_ylabel(
            "Spatial σ [mm]",
            fontsize=label_size,
            fontweight="bold",
        )

        if len(part):
            lo = float(part[phase_axis].min())
            hi = float(part[phase_axis].max())

            padding = max(
                (hi - lo) * 0.03,
                1.0,
            )

            ax.set_xlim(
                lo - padding,
                hi + padding,
            )

        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)

        ax.tick_params(
            axis="both",
            which="both",
            labelsize=tick_size,
        )

        for tick in (
            ax.get_xticklabels(which="both")
            + ax.get_yticklabels(which="both")
        ):
            tick.set_fontweight("bold")

        # Eventuale testo della notazione scientifica.
        for axis in (ax.xaxis, ax.yaxis):
            axis.get_offset_text().set_fontsize(
                tick_size
            )
            axis.get_offset_text().set_fontweight(
                "bold"
            )

        ax.legend(
            loc="best",
            prop={
                "size": legend_size,
                "weight": "bold",
            },
        )

    z = float(
        result["parameters"]["ct_z_mm"]
    )

    fig.suptitle(
        "Scattering kernel vs fitted Gaussian component "
        f"— z = {z:g} mm",
        fontsize=title_size,
        fontweight="bold",
    )

    return table, fig


########################################
# 20. Run whole
########################################

def run_whole(file_vacuum, file_air, constant_parameters):
    """
    Complete vacuum/air analysis pipeline of the parallel-beam case: loading, filtering, cleaning, histograms, phase space, Twiss, scatterer sigmas, direct/inverse methods and validation.

    Args:
        file_vacuum: Path of the vacuum-run file.
        file_air: Path of the air-run file.
        constant_parameters: Dict of analysis parameters (see `get_default_parameters` in the matching streamlit module).

    Returns:
        Dict with all tables, plots and metadata. `positions_scoring` can have any number N >= 1 of surfaces. The contributions (material between surfaces) have the names, the source run ("vacuum" or "air"), the kind ("point" or "distributed"), the centroid and, if distributed, the length set by `contribution_names`, `contribution_sources`, `contribution_kinds`, `contribution_centers_cm` and `contribution_lengths_mm` (see `normalize_surface_setup`). The direct and inverse methods use the original model for the original four contributions and the general model (`run_analysis_general`) otherwise; without the geometry of the contributions they are skipped (the related keys are None and `reconstruction_methods_note` says why). The comparison plots of all methods exist only for the original configuration.
    """

    # ============================================================
    # CONSTANTS
    # ============================================================

    spatial_profile_data_vacuum = {}
    spatial_profile_data_air = {}

    ripple_filters = bool(
        constant_parameters["ripple_filters"]
    )

    column_names = constant_parameters[
        "column_names"
    ]

    positions_scoring = list(
        constant_parameters["positions_scoring"]
    )

    tolerance = float(
        constant_parameters["tolerance"]
    )

    rest_energy = float(
        constant_parameters["rest_energy"]
    )

    kinetic_energy = float(
        constant_parameters["kinetic_energy"]
    )

    FWHM_0 = float(
        constant_parameters["FWHM_0"]
    )

    sigma_0_angle = float(
        constant_parameters["sigma_0_angle"]
    )

    sigma_0_theta = float(
        constant_parameters["sigma_0_theta"]
    )

    z0 = float(
        constant_parameters["z0"]
    )

    z = float(
        constant_parameters["z"]
    )

    X0 = float(
        constant_parameters["X0"]
    )

    j = float(
        constant_parameters["j"]
    )

    Z_A_water = float(
        constant_parameters["Z_A_water"]
    )

    K = float(
        constant_parameters["K"]
    )

    I = float(
        constant_parameters["I"]
    )

    rest_energy_electron = float(
        constant_parameters[
            "rest_energy_electron"
        ]
    )

    particle_type = constant_parameters[
        "particle_type"
    ]

    cleaning_cut_mode = constant_parameters.get(
    "cleaning_cut_mode",
        "ellipse",
    )

    theta_percentile_min = constant_parameters.get(
        "theta_percentile_min",
        0.0,
    )

    theta_percentile_max = constant_parameters.get(
        "theta_percentile_max",
        99.0,
    )

    ellipse_peak_fraction = constant_parameters.get(
        "ellipse_peak_fraction",
        0.1,
    )

    angle_percentile_min = constant_parameters.get(
        "angle_percentile_min",
        1.0,
    )

    angle_percentile_max = constant_parameters.get(
        "angle_percentile_max",
        99.0,
    )
    
    covariance0_x = float(
        constant_parameters["covariance0_x"]
    )
    covariance0_y = float(
        constant_parameters["covariance0_y"]
    )

    # ============================================================
    # INPUT VALIDATION
    # ============================================================

    if not positions_scoring:
        raise ValueError(
            "positions_scoring cannot be empty."
        )

    if tolerance <= 0.0:
        raise ValueError(
            "tolerance must be positive."
        )

    # ============================================================
    # BEAM AND GEOMETRY PARAMETERS
    # ============================================================

    E_0 = rest_energy + kinetic_energy

    sigma_0_space = FWHM_0 / (
        2.0 * np.sqrt(
            2.0 * np.log(2.0)
        )
    )

    pc = np.sqrt(
        kinetic_energy**2
        + 2.0
        * kinetic_energy
        * rest_energy
    )

    beta = pc / E_0

    gamma = 1.0 / np.sqrt(
        1.0 - beta**2
    )

    positions_scoring_mm = (
        10.0
        * np.asarray(
            positions_scoring,
            dtype=float,
        )
    )

    z_nozzle_start = -925.5
    z_nozzle_end = -705.5

    # Scoring surfaces and contributions (any number of surfaces, at least one).
    surface_setup = normalize_surface_setup(constant_parameters)
    n_surfaces = surface_setup["n_surfaces"]

    # The original four-contribution configuration (window, nozzle, 60 cm and 100 cm of air) keeps its
    # dedicated reconstruction methods. Any other configuration uses the general model, built from the
    # kind (point / distributed) and the centroid of every contribution.
    full_methods = (
        n_surfaces == 4
        and list(surface_setup["sources"]) == list(LEGACY_CONTRIBUTION_SOURCES)
    )
    methods_available = full_methods
    methods_note = ""
    if not full_methods:
        if surface_setup["geometry_ok"]:
            geometry_problems = contribution_geometry_problems(surface_setup)
            if geometry_problems:
                raise ValueError(
                    "Invalid geometry of the contributions: " + " ".join(geometry_problems)
                )
            methods_available = True
        else:
            methods_note = (
                "give the kind (point / distributed), the centroid and, for the distributed ones, "
                "the length of every contribution."
            )

    # ============================================================
    # LOAD DATASETS
    # ============================================================

    setup_vacuum = setup_dataset(
        file_vacuum,
        "Vacuum",
        E_0,
        positions_scoring,
        tolerance,
        column_names,
    )

    setup_air = setup_dataset(
        file_air,
        "Air",
        E_0,
        positions_scoring,
        tolerance,
        column_names,
    )

    if setup_vacuum is None:
        raise ValueError(
            "Could not load the vacuum dataset."
        )

    if setup_air is None:
        raise ValueError(
            "Could not load the air dataset."
        )

    df_original_vacuum = setup_vacuum.copy()
    df_original_air = setup_air.copy()

    # ============================================================
    # SEQUENTIAL PARTICLE FILTERING
    # ============================================================

    (
        df_filtered_vacuum,
        idx_vacuum_dropped,
    ) = build_sequential_particles(
        setup_vacuum,
        label="Vacuum",
        positions_scoring=positions_scoring,
    )

    (
        df_filtered_air,
        idx_air_dropped,
    ) = build_sequential_particles(
        setup_air,
        label="Air",
        positions_scoring=positions_scoring,
    )

    print(
        "Indexes dropped rows (Vacuum):",
        idx_vacuum_dropped.tolist()[:20],
        "...",
    )

    print(
        "Indexes dropped rows (Air):",
        idx_air_dropped.tolist()[:20],
        "...",
    )

    # ============================================================
    # ANALYZE VACUUM DATASET
    # ============================================================

    (
        results_original_vacuum,
        results_filtered_vacuum,
        results_masked_vacuum,
        df_filtered_vacuum,
        df_masked_vacuum,
        surface_data_original_vacuum,
        surface_data_filtered_vacuum,
        surface_data_masked_vacuum,
        stored_surface_plots_vacuum,
        stored_distribution_plots_vacuum,
        surface_data_masked_variations_vacuum,
        surface_data_filtered_variations_vacuum
    ) = analyze_dataset(
        df_original_vacuum,
        df_filtered_vacuum,
        "Vacuum",
        positions_scoring,
        ripple_filters=ripple_filters,
        particle_type=particle_type,
        cleaning_cut_mode=cleaning_cut_mode,
        theta_percentile_min=theta_percentile_min,
        theta_percentile_max=theta_percentile_max,
        ellipse_peak_fraction=ellipse_peak_fraction,
        angle_percentile_min=angle_percentile_min,
        angle_percentile_max=angle_percentile_max,

    )

    

    # ============================================================
    # ANALYZE AIR DATASET
    # ============================================================

    (
        results_original_air,
        results_filtered_air,
        results_masked_air,
        df_filtered_air,
        df_masked_air,
        surface_data_original_air,
        surface_data_filtered_air,
        surface_data_masked_air,
        stored_surface_plots_air,
        stored_distribution_plots_air,
        surface_data_masked_variations_air,
        surface_data_filtered_variations_air
    ) = analyze_dataset(
        df_original_air,
        df_filtered_air,
        "Air",
        positions_scoring,
        ripple_filters=ripple_filters,
        particle_type=particle_type,
        cleaning_cut_mode=cleaning_cut_mode,
        theta_percentile_min=theta_percentile_min,
        theta_percentile_max=theta_percentile_max,
        ellipse_peak_fraction=ellipse_peak_fraction,
        angle_percentile_min=angle_percentile_min,
        angle_percentile_max=angle_percentile_max,
    )

    # ============================================================
    # KDE-BASED ELLIPTICAL-CUT CONTROL
    #
    # This is a separate diagnostic study. It does not replace
    # results_original, results_filtered or results_masked.
    #
    # The function starts from the original datasets, creates
    # one elliptical selection for each KDE density level, and
    # computes beam_parameters on every selected subset.
    # ============================================================

    analysis_dataframes = [
        df_original_vacuum,
        df_original_air,
        df_filtered_vacuum,
        df_filtered_air,
    ]

    xbin = make_global_analysis_grid(
        analysis_dataframes,
        columns=(
            "x - coordinate",
            "y - coordinate",
        ),
        n_points=4097,
        low_percentile=0.1,
        high_percentile=99.9,
        padding_fraction=0.10,
        minimum_half_width=1.0,
    )

    xbin = refine_uniform_grid(
        xbin,
        maximum_step=40.0 / 2047.0,
    )

    xpbin = make_global_analysis_grid(
        analysis_dataframes,
        columns=(
            "x_prime",
            "y_prime",
        ),
        n_points=4097,
        low_percentile=0.1,
        high_percentile=99.9,
        padding_fraction=0.10,
        minimum_half_width=0.1,
    )

    # Diagnostic tests are separate from the real-data analysis.
    wiener_synthetic_test = None
    synthetic_test_rows = []

    dx_test = float(np.mean(np.diff(xbin)))
    n_test = len(xbin)

    if n_test % 2 == 0:
        raise ValueError(
            "The synthetic comparison requires an odd number of grid points."
        )

    xbin_centered_test = (
        np.arange(n_test) - n_test // 2
    ) * dx_test

    print("\n" + "=" * 78)
    print("WIENER COMPARISON: ORIGINAL AND CENTERED GRIDS")
    print("=" * 78)
    print(
        f"Original grid center = "
        f"{xbin[n_test // 2]:.8f} mm"
    )
    print(
        f"Centered grid center = "
        f"{xbin_centered_test[n_test // 2]:.8f} mm"
    )


    print("\n" + "=" * 78)
    print("EXPLICIT SYNTHETIC FUNCTION TEST")
    print("=" * 78)

    for kernel_sigma in (7.794, 16.301):
        print(f"\nKernel = {kernel_sigma:.3f} mm")

        run_wiener_synthetic_test(
            xgrid=xbin_centered_test,
            sigma_intrinsic=6.30,
            sigma_kernel=kernel_sigma,
            lambd=1.0e-10,
        )

    for grid_name, test_grid in (
        ("Original", xbin),
        ("Centered", xbin_centered_test),
    ):
        for kernel_sigma in (7.794, 16.301):
            for lambda_test in (1.0e-10, 0.1):

                pdf_true = normalize_pdf(
                    np.exp(-0.5 * (test_grid / 6.30) ** 2),
                    test_grid,
                )

                pdf_kernel = normalize_pdf(
                    np.exp(
                        -0.5 * (test_grid / kernel_sigma) ** 2
                    ),
                    test_grid,
                )

                pdf_measured = reconvolve_same_grid(
                    pdf_true,
                    pdf_kernel,
                    test_grid,
                )

                pdf_recovered, raw_info = (
                    wiener_deconvolution_fixed_lambda(
                        signal=pdf_measured,
                        kernel=pdf_kernel,
                        xgrid=test_grid,
                        lambd=lambda_test,
                        return_raw=True,
                    )
                )

                pdf_raw = raw_info["raw_pdf"]

                raw_mean = np.trapezoid(
                    test_grid * pdf_raw,
                    test_grid,
                )

                raw_second_moment = np.trapezoid(
                    (test_grid - raw_mean) ** 2 * pdf_raw,
                    test_grid,
                )

                pdf_reconvolved = reconvolve_same_grid(
                    pdf_recovered,
                    pdf_kernel,
                    test_grid,
                )

                sigma_recovered = measure_sigma(
                    test_grid,
                    pdf_recovered,
                    method="fit",
                    fit_window=None,
                )

                sigma_reconvolved = measure_sigma(
                    test_grid,
                    pdf_reconvolved,
                    method="fit",
                    fit_window=None,
                )

                forward_error = relative_forward_error(
                    measured_pdf=pdf_measured,
                    reconvolved_pdf=pdf_reconvolved,
                    xgrid=test_grid,
                )

                sigma_relative_error = abs(
                    sigma_recovered / 6.30 - 1.0
                )

                synthetic_test_rows.append({
                    "Grid": grid_name,
                    "Kernel [mm]": kernel_sigma,
                    "Lambda": lambda_test,
                    "Raw second moment [mm2]": raw_second_moment,
                    "Raw negative mass": raw_info["negative_mass"],
                    "Recovered sigma [mm]": sigma_recovered,
                    "Reconvolved sigma [mm]": sigma_reconvolved,
                    "Forward error": forward_error,
                    "Sigma error [%]": 100.0 * sigma_relative_error,
                    "Sigma within 1%": sigma_relative_error < 0.01,
                })

    synthetic_test_table = pd.DataFrame(synthetic_test_rows)

    print("\nSYNTHETIC COMPARISON RESULTS")
    print(
        synthetic_test_table.to_string(
            index=False,
            float_format=lambda value: f"{value:.8g}",
        )
    )
    print("=" * 78)


    surface_slider_vacuum_hist = (
        show_surface_plots_slider(
            stored_surface_plots_vacuum,
            surface_data_masked_vacuum,
            surface_data_masked_vacuum,
            surface_data_masked_variations_vacuum,
            ripple_filters=ripple_filters,
            particle_type=particle_type,
            positions_scoring=positions_scoring,
            show=False,
        )
    )

    surface_slider_air_hist = (
        show_surface_plots_slider(
            stored_surface_plots_air,
            surface_data_masked_air,
            surface_data_masked_air,
            surface_data_masked_variations_air,
            ripple_filters=ripple_filters,
            particle_type=particle_type,
            positions_scoring=positions_scoring,
            show=False,
        )
    )

    # ============================================================
    # DISTRIBUTION, PHASE-SPACE AND TWISS PLOTS
    # ============================================================

    surface_slider_vacuum_distr = (
        show_distribution_slider(
            stored_distribution_plots_vacuum,
            results_masked_vacuum,
            show=False,
        )
    )

    surface_slider_air_distr = (
        show_distribution_slider(
            stored_distribution_plots_air,
            results_masked_air,
            show=False,
        )
    )

    phase_space_3d_vacuum = (
        show_phase_space_3d_plotly_slider(
            stored_distribution_plots_vacuum,
            show=False,
        )
    )

    phase_space_3d_air = (
        show_phase_space_3d_plotly_slider(
            stored_distribution_plots_air,
            show=False,
        )
    )

    evolution_plot_vacuum = plot_evolution_fit(
        results_original_vacuum,
        results_masked_vacuum,
        show=False,
    )

    evolution_plot_air = plot_evolution_fit(
        results_original_air,
        results_masked_air,
        show=False,
    )


    plot_comparisons = plot_comparison(
        results_masked_vacuum,
        results_masked_air,
        results_original_vacuum,
        results_original_air,
        show=False,
    )

    # ============================================================
    # SCATTERER STATISTICS
    # ============================================================

    dataframe_std = generate_comparison_dataframe(
        results_masked_vacuum,
        results_masked_air,
        positions_scoring,
    )

    contribution_stats = compute_contribution_stats(
        dataframe_std,
        surface_setup,
        verbose=True,
    )

    if full_methods:
        stats_angle = compute_all_stats(
            dataframe_std,
            ripple_filters=ripple_filters,
        )
    else:
        stats_angle = None

    # ============================================================
    # VACUUM DIRECT/INVERSE RECONSTRUCTION METHODS
    # ============================================================
    if full_methods:

        (
            scatterers_comparison,
            direct_methods_comparison,
            inverse_methods_comparison,
            sigma_meas_xp_vacuum,
            sigma_meas_yp_vacuum,
            sigma_meas_x_vacuum,
            sigma_meas_y_vacuum,
            sigma_meas_theta_vacuum,
            sigma_meas_xp_air,
            sigma_meas_yp_air,
            sigma_meas_x_air,
            sigma_meas_y_air,
            sigma_meas_theta_air,
        ) = run_analysis(
            results_masked_vacuum,
            results_masked_air,
            df_masked_vacuum,
            stats_angle,
            xbin,
            xpbin,
            z0,
            sigma_0_angle,
            sigma_0_space,
            sigma_0_theta,
            z_nozzle_start,
            z_nozzle_end,
            ripple_filters=ripple_filters,
            covariance0_x=covariance0_x,
            covariance0_y=covariance0_y,
            profile_pdf_store=spatial_profile_data_vacuum,
        )
    elif methods_available:
        general = run_analysis_general(
            results_masked_vacuum,
            results_masked_air,
            surface_setup,
            contribution_stats,
            xbin,
            z0,
            sigma_0_angle,
            sigma_0_space,
            sigma_0_theta,
            covariance0_x,
            covariance0_y,
            profile_pdf_store_vacuum=spatial_profile_data_vacuum,
            profile_pdf_store_air=spatial_profile_data_air,
        )
        scatterers_comparison = general["scatterers_comparison"]
        direct_methods_comparison = general["direct_methods_comparison"]
        inverse_methods_comparison = general["inverse_methods_comparison"]
        sigma_meas_xp_vacuum = general["sigma_meas_xp_vacuum"]
        sigma_meas_yp_vacuum = general["sigma_meas_yp_vacuum"]
        sigma_meas_x_vacuum = general["sigma_meas_x_vacuum"]
        sigma_meas_y_vacuum = general["sigma_meas_y_vacuum"]
        sigma_meas_theta_vacuum = general["sigma_meas_theta_vacuum"]
        sigma_meas_xp_air = general["sigma_meas_xp_air"]
        sigma_meas_yp_air = general["sigma_meas_yp_air"]
        sigma_meas_x_air = general["sigma_meas_x_air"]
        sigma_meas_y_air = general["sigma_meas_y_air"]
        sigma_meas_theta_air = general["sigma_meas_theta_air"]
        direct_methods_comparison_withair = general["direct_methods_comparison_withair"]
        direct_methods_comparison_withair_angle = general["direct_methods_comparison_withair_angle"]
        inverse_methods_comparison_withair = general["inverse_methods_comparison_withair"]
        sigma_scatter_attr_withair = general["sigma_scatter_attr_withair"]
    else:
        print("Reconstruction and prediction methods skipped: " + methods_note)
        scatterers_comparison = direct_methods_comparison = inverse_methods_comparison = sigma_meas_xp_vacuum = sigma_meas_yp_vacuum = sigma_meas_x_vacuum = sigma_meas_y_vacuum = sigma_meas_theta_vacuum = sigma_meas_xp_air = sigma_meas_yp_air = sigma_meas_x_air = sigma_meas_y_air = sigma_meas_theta_air = direct_methods_comparison_withair = direct_methods_comparison_withair_angle = inverse_methods_comparison_withair = sigma_scatter_attr_withair = None

    # ============================================================
    # MASKED-DATA SUMMARY
    # ============================================================

    masked_summary = pd.DataFrame(
        {
            "z [cm]": positions_scoring,

            "STD(xp) Vacuum": [
                r["sigma_xp"]
                for r in results_masked_vacuum
            ],

            "STD(yp) Vacuum": [
                r["sigma_yp"]
                for r in results_masked_vacuum
            ],

            "STD(xp) Air": [
                r["sigma_xp"]
                for r in results_masked_air
            ],

            "STD(yp) Air": [
                r["sigma_yp"]
                for r in results_masked_air
            ],

            "STD(x) Vacuum": [
                r["sigma_x"]
                for r in results_masked_vacuum
            ],

            "STD(y) Vacuum": [
                r["sigma_y"]
                for r in results_masked_vacuum
            ],

            "STD(x) Air": [
                r["sigma_x"]
                for r in results_masked_air
            ],

            "STD(y) Air": [
                r["sigma_y"]
                for r in results_masked_air
            ],

            "STD(delta energy) Vacuum": [
                r["sigma_delta_energy"]
                for r in results_masked_vacuum
            ],

            "STD(delta energy) Air": [
                r["sigma_delta_energy"]
                for r in results_masked_air
            ],

            "STD(theta) Vacuum": [
                r["sigma_theta"]
                for r in results_masked_vacuum
            ],

            "STD(theta) Air": [
                r["sigma_theta"]
                for r in results_masked_air
            ],

            "STD(delta xp) Vacuum": [
                r["sigma_var_xp"]
                for r in results_masked_vacuum
            ],

            "STD(delta yp) Vacuum": [
                r["sigma_var_yp"]
                for r in results_masked_vacuum
            ],

            "STD(delta xp) Air": [
                r["sigma_var_xp"]
                for r in results_masked_air
            ],

            "STD(delta yp) Air": [
                r["sigma_var_yp"]
                for r in results_masked_air
            ],

            "MPV(mode energy) Vacuum": [
                r["mpv"]
                for r in results_masked_vacuum
            ],

            "MPV(mode energy) Air": [
                r["mpv"]
                for r in results_masked_air
            ],

            "STD(variation delta energy) Vacuum": [
                r["sigma_var_delta_energy"]
                for r in results_masked_vacuum
            ],

            "STD(variation delta energy) Air": [
                r["sigma_var_delta_energy"]
                for r in results_masked_air
            ],

            "STD(variation theta) Vacuum": [
                r["sigma_var_theta"]
                for r in results_masked_vacuum
            ],

            "STD(variation theta) Air": [
                r["sigma_var_theta"]
                for r in results_masked_air
            ],
        }
    )

    # ============================================================
    # AIR SCATTERING COEFFICIENTS
    # ============================================================
    if full_methods:

        sigma_air_permm_xp = float(
            stats_angle["xp"]["air_1000_delta"]
        ) / np.sqrt(1000.0)

        sigma_air_permm_yp = float(
            stats_angle["yp"]["air_1000_delta"]
        ) / np.sqrt(1000.0)

        # ============================================================
        # AIR ANALYSIS: UNIQUE CONTINUOUS BLOCK
        # ============================================================


        (
            direct_methods_comparison_withair,
            direct_methods_comparison_withair_angle,
            inverse_methods_comparison_withair,
            sigma_scatter_attr_withair,
        ) = run_analysis_with_air_unique_block(
            stats_angle,
            sigma_air_permm_xp,
            sigma_air_permm_yp,
            xbin,
            xpbin,
            z0,
            sigma_0_space,
            sigma_0_angle,
            sigma_meas_xp_air,
            sigma_meas_yp_air,
            sigma_meas_x_air,
            sigma_meas_y_air,
            positions_scoring_mm,
            results_masked_air,
            ripple_filters=ripple_filters,
            covariance0_x=covariance0_x,
            covariance0_y=covariance0_y,
            profile_pdf_store=spatial_profile_data_air,
        )

        # ============================================================
        # AIR ANALYSIS: 1 mm AND 10 mm DISCRETIZATION
        # ============================================================

        (
            direct_methods_comparison_withair_total,
            direct_methods_comparison_withair_angle_total,
            inverse_methods_comparison_withair_total,
            comparison_convolution,
        ) = run_analysis_with_air_small_components(
            positions_scoring_mm,
            sigma_air_permm_xp,
            sigma_air_permm_yp,
            stats_angle,
            sigma_scatter_attr_withair,
            sigma_0_space,
            sigma_0_angle,
            sigma_meas_xp_air,
            sigma_meas_yp_air,
            sigma_meas_x_air,
            sigma_meas_y_air,
            xbin,
            xpbin,
            z0,
            direct_methods_comparison_withair,
            direct_methods_comparison_withair_angle,
            ripple_filters=ripple_filters,
            covariance0_x=covariance0_x,
            covariance0_y=covariance0_y
        )

        # ============================================================
        # GLOBAL COMPARISON PLOT
        # ============================================================

        plot_comparisons_of_dataframes = (
            plot_comparison_of_dataframes(
                direct_methods_comparison,
                inverse_methods_comparison,
                inverse_methods_comparison_withair,
                inverse_methods_comparison_withair_total,
                direct_methods_comparison_withair,
                direct_methods_comparison_withair_total,
            )
        )

        plots_final_comparison_all_methods = plot_final_comparison_all_methods(
                direct_methods_comparison,
                inverse_methods_comparison,
                inverse_methods_comparison_withair,
                inverse_methods_comparison_withair_total,
                direct_methods_comparison_withair,
                direct_methods_comparison_withair_total,
            )
    else:
        # The air methods of the general analysis were computed above.
        sigma_air_permm_xp = sigma_air_permm_yp = direct_methods_comparison_withair_total = direct_methods_comparison_withair_angle_total = inverse_methods_comparison_withair_total = comparison_convolution = plot_comparisons_of_dataframes = plots_final_comparison_all_methods = None

    # ============================================================
    # EQUIVALENT THICKNESS OF EVERY CONTRIBUTION
    #
    # Contribution k is the material between surface k-1 and surface k
    # (contribution 1: before surface 1). It is measured in the run given
    # by its source ("vacuum" or "air"): the variation of the angles and of
    # the energy at surface k in that run.
    # ============================================================

    contribution_names = list(surface_setup["names"])
    contribution_sources = list(surface_setup["sources"])
    if surface_setup["ripple_contribution"] is not None:
        k_ripple = surface_setup["ripple_contribution"] - 1
        if "ripple" not in contribution_names[k_ripple].lower():
            contribution_names[k_ripple] += " + ripple filters"

    frames_full = {
        "vacuum": surface_data_filtered_variations_vacuum,
        "air": surface_data_filtered_variations_air,
    }
    frames_selected = {
        "vacuum": surface_data_masked_variations_vacuum,
        "air": surface_data_masked_variations_air,
    }
    mpv_energy = {
        "vacuum": dataframe_std["MPV (mode energy) Vacuum"].to_numpy(dtype=float),
        "air": dataframe_std["MPV (mode energy) Air"].to_numpy(dtype=float),
    }

    mean_energy_by_contribution = []
    print("\n========== BETHE INPUT: POPULATION CHECK ==========")
    for k, source in enumerate(contribution_sources):
        position = positions_scoring[k]
        mean_energy_by_contribution.append(
            mean_energy_loss_at_surface(
                frames_selected[source],
                position,
                column="delta_energy",
            )
        )
        means = []
        counts = []
        for frame in (frames_full[source], frames_selected[source]):
            positions = pd.to_numeric(frame["scoring_surface"], errors="coerce").to_numpy(float)
            values = pd.to_numeric(frame["delta_energy"], errors="coerce").to_numpy(float)
            mask = np.isclose(positions, float(position), rtol=0, atol=1e-9) & np.isfinite(values)
            counts.append(int(np.count_nonzero(mask)))
            means.append(float(np.mean(values[mask])) if counts[-1] else np.nan)
        print(
            f"{contribution_names[k]}: full-history population N={counts[0]}, "
            f"mean={means[0]:.8g} MeV; selected-energy population N={counts[1]}, "
            f"mean={means[1]:.8g} MeV. Bethe uses the selected mean."
        )
    print("==================================================")

    print("\n========== MEAN ENERGY LOSSES ==========")
    for name, value in zip(contribution_names, mean_energy_by_contribution):
        print(f"{name}: {value:.6g} MeV")
    print("========================================\n")

    equivalent_rows = []
    equivalent_thicknesses = {}
    energy_by_contribution = []
    for k, source in enumerate(contribution_sources):
        angle_xp = float(contribution_stats["xp"]["contributions"][k]["angle_variation_std"])
        angle_yp = float(contribution_stats["yp"]["contributions"][k]["angle_variation_std"])
        angle_theta = float(contribution_stats["xp"]["contributions"][k]["theta_variation_std"])
        energy_mpv = float(mpv_energy[source][k])
        energy_by_contribution.append(energy_mpv)
        (
            mcs_xp,
            mcs_yp,
            mcs_theta,
            landau_energy,
            bethe_energy,
        ) = calc_equivalent_x(
            angle_xp,
            angle_yp,
            angle_theta,
            pc,
            beta,
            z,
            X0,
            energy_mpv,
            K,
            Z_A_water,
            rest_energy_electron,
            I,
            j,
            gamma,
            mean_delta_energy=mean_energy_by_contribution[k],
        )
        equivalent_rows.append({
            "Scatterers": contribution_names[k],
            "Contribution in x' [mrad]": angle_xp,
            "Contribution in y' [mrad]": angle_yp,
            "Contribution in theta [mrad]": angle_theta,
            "Contribution in energy (Landau - MPV) [MeV]": energy_mpv,
            "Contribution in energy (Bethe--Bloch - mean value) [MeV]": mean_energy_by_contribution[k],
            "Equivalent x (MCS) in x' [mm]": mcs_xp,
            "Equivalent x (MCS) in y' [mm]": mcs_yp,
            "Equivalent x (MCS) in theta [mm]": mcs_theta,
            "Equivalent x (Landau) in energy [mm]": landau_energy,
            "Equivalent x (Bethe) in energy [mm]": bethe_energy,
        })
        equivalent_thicknesses[contribution_names[k]] = {
            "source": source,
            "mcs_xp_mm": mcs_xp,
            "mcs_yp_mm": mcs_yp,
            "mcs_theta_mm": mcs_theta,
            "landau_energy_mm": landau_energy,
            "bethe_energy_mm": bethe_energy,
        }

    export_table_scatterers = pd.DataFrame(equivalent_rows)
    delta_energy_nozzle = (
        energy_by_contribution[1] if len(energy_by_contribution) > 1 else None
    )

    air_check_rows = []
    for attr in ("xp", "yp"):
        for item in contribution_stats[attr]["air_ranges"]:
            air_check_rows.append({
                "Plane": attr,
                "Contributions": item["label"],
                "Air length [mm]": item["length_mm"],
                "Air-only scattering [mrad] (fit)": item["value"],
                "Air-only scattering [mrad] (variations)": item["value_delta"],
                "Check [mrad/sqrt(mm)] (fit)": item["check"],
                "Check [mrad/sqrt(mm)] (variations)": item["check_delta"],
            })
    contribution_air_checks = pd.DataFrame(air_check_rows)

    # ============================================================
    # CONSOLE SUMMARY
    # ============================================================

    print("\n" + "=" * 72)
    print("EQUIVALENT SCATTERER THICKNESS SUMMARY")
    print("=" * 72)
    print(export_table_scatterers.to_string(index=False))
    print("=" * 72 + "\n")

    # ============================================================
    # SPATIAL VALIDATION: SIX ERROR CURVES ONLY
    # ============================================================

    spatial_validation_vacuum = None
    spatial_validation_air = None

    validation_enabled = bool(
        constant_parameters.get(
            "enable_spatial_validation",
            True,
        )
    )

    if validation_enabled and methods_available:
        validation_z_mm = np.concatenate(
            (
                np.array(
                    [float(z0)],
                    dtype=float,
                ),
                np.asarray(
                    positions_scoring_mm,
                    dtype=float,
                ),
            )
        )

        validation_z_cm = validation_z_mm / 10.0

        validation_absolute = bool(
            constant_parameters.get(
                "spatial_validation_absolute_error",
                False,
            )
        )

        validation_plane = constant_parameters.get(
            "spatial_validation_error_plane",
            "x",
        )

        validation_threshold_mm = float(
            constant_parameters.get(
                "spatial_validation_small_change_threshold_mm",
                0.1,
            )
        )

        spatial_validation_vacuum = svp_build_validation(
            surface_data=surface_data_masked_vacuum,
            z_cm=validation_z_cm,
            direct_table=direct_methods_comparison,
            inverse_table=inverse_methods_comparison,
            label="Vacuum",
            absolute_error=validation_absolute,
            error_plane=validation_plane,
            small_change_threshold_mm=validation_threshold_mm,
        )

        spatial_validation_air = svp_build_validation(
            surface_data=surface_data_masked_air,
            z_cm=validation_z_cm,
            direct_table=direct_methods_comparison_withair,
            inverse_table=inverse_methods_comparison_withair,
            label="Air",
            absolute_error=validation_absolute,
            error_plane=validation_plane,
            small_change_threshold_mm=validation_threshold_mm,
        )


    spatial_validation_profiles_vacuum = []
    spatial_validation_profiles_air = []
    if validation_enabled and methods_available:
        spatial_validation_profiles_vacuum = svp_build_profile_figures(
            surface_data_masked_vacuum, validation_z_cm, direct_methods_comparison,
            inverse_table=inverse_methods_comparison, label="Vacuum",
            profile_pdf_store=spatial_profile_data_vacuum,
        )
        spatial_validation_profiles_air = svp_build_profile_figures(
            surface_data_masked_air, validation_z_cm, direct_methods_comparison_withair,
            inverse_table=inverse_methods_comparison_withair, label="Air",
            profile_pdf_store=spatial_profile_data_air,
        )

    return {
        "spatial_validation_profiles_vacuum": spatial_validation_profiles_vacuum,
        "spatial_validation_profiles_air": spatial_validation_profiles_air,
        "spatial_validation_vacuum": spatial_validation_vacuum,
        "spatial_validation_air": spatial_validation_air,
        "results_original_vacuum": (
            results_original_vacuum
        ),

        "results_filtered_vacuum": (
            results_filtered_vacuum
        ),

        "results_masked_vacuum": (
            results_masked_vacuum
        ),

        "results_original_air": (
            results_original_air
        ),

        "results_filtered_air": (
            results_filtered_air
        ),

        "results_masked_air": (
            results_masked_air
        ),

        "df_filtered_vacuum": (
            df_filtered_vacuum
        ),

        "df_masked_vacuum": (
            df_masked_vacuum
        ),

        "df_filtered_air": (
            df_filtered_air
        ),

        "df_masked_air": (
            df_masked_air
        ),

        "surface_data_original_vacuum": (
            surface_data_original_vacuum
        ),

        "surface_data_filtered_vacuum": (
            surface_data_filtered_vacuum
        ),

        "surface_data_masked_vacuum": (
            surface_data_masked_vacuum
        ),

        "surface_data_masked_variations_vacuum": (
            surface_data_masked_variations_vacuum
        ),

        "surface_data_original_air": (
            surface_data_original_air
        ),

        "surface_data_filtered_air": (
            surface_data_filtered_air
        ),

        "surface_data_masked_air": (
            surface_data_masked_air
        ),

        "surface_data_masked_variations_air": (
            surface_data_masked_variations_air
        ),

        "surface_slider_vacuum_hist": (
            surface_slider_vacuum_hist
        ),

        "surface_slider_air_hist": (
            surface_slider_air_hist
        ),

        "surface_slider_vacuum_distr": (
            surface_slider_vacuum_distr
        ),

        "surface_slider_air_distr": (
            surface_slider_air_distr
        ),

        "phase_space_3d_vacuum": (
            phase_space_3d_vacuum
        ),

        "phase_space_3d_air": (
            phase_space_3d_air
        ),

        "evolution_plot_vacuum": (
            evolution_plot_vacuum
        ),

        "evolution_plot_air": (
            evolution_plot_air
        ),


        "plot_comparisons": (
            plot_comparisons
        ),


        "plot_comparisons_of_dataframes": (
            plot_comparisons_of_dataframes
        ),

        "plots_final_comparison_all_methods": (
            plots_final_comparison_all_methods
        ),

        "dataframe_std": dataframe_std,

        "masked_summary": masked_summary,

        "stats_angle": stats_angle,

        "scatterers_comparison": (
            scatterers_comparison
        ),

        "export_table_scatterers": (
            export_table_scatterers
        ),

        "direct_methods_comparison": (
            direct_methods_comparison
        ),

        "inverse_methods_comparison": (
            inverse_methods_comparison
        ),

        "direct_methods_comparison_withair": (
            direct_methods_comparison_withair
        ),

        "inverse_methods_comparison_withair": (
            inverse_methods_comparison_withair
        ),

        "direct_methods_comparison_withair_angle": (
            direct_methods_comparison_withair_angle
        ),

        "direct_methods_comparison_withair_total": (
            direct_methods_comparison_withair_total
        ),

        "inverse_methods_comparison_withair_total": (
            inverse_methods_comparison_withair_total
        ),

        "direct_methods_comparison_withair_angle_total": (
            direct_methods_comparison_withair_angle_total
        ),

        "comparison_convolution": (
            comparison_convolution
        ),

        "sigma_meas_xp_vacuum": (
            sigma_meas_xp_vacuum
        ),

        "sigma_meas_yp_vacuum": (
            sigma_meas_yp_vacuum
        ),

        "sigma_meas_x_vacuum": (
            sigma_meas_x_vacuum
        ),

        "sigma_meas_y_vacuum": (
            sigma_meas_y_vacuum
        ),

        "sigma_meas_theta_vacuum": (
            sigma_meas_theta_vacuum
        ),

        "sigma_meas_xp_air": (
            sigma_meas_xp_air
        ),

        "sigma_meas_yp_air": (
            sigma_meas_yp_air
        ),

        "sigma_meas_x_air": (
            sigma_meas_x_air
        ),

        "sigma_meas_y_air": (
            sigma_meas_y_air
        ),

        "sigma_meas_theta_air": (
            sigma_meas_theta_air
        ),

        "sigma_air_permm_xp": (
            sigma_air_permm_xp
        ),

        "sigma_air_permm_yp": (
            sigma_air_permm_yp
        ),

        "delta_energy_nozzle_with_or_without_ripple": (
            delta_energy_nozzle
        ),
        "surface_setup": surface_setup,
        "contribution_stats": contribution_stats,
        "contribution_air_checks": contribution_air_checks,
        "full_reconstruction_methods": full_methods,
        "reconstruction_methods_available": methods_available,
        "reconstruction_methods_note": methods_note,
        "equivalent_thicknesses": equivalent_thicknesses,
    }

def run_whole_simulations(file, constant_parameters):
    """
    Complete matched-beam analysis pipeline with optics reconstruction.

    Args:
        file: Path of the input file.
        constant_parameters: Dict of analysis parameters (see `get_default_parameters` in the matching streamlit module).

    Returns:
        Dict with results and tables.
    """
    positions_scoring = list(constant_parameters["positions_scoring"])

    if not positions_scoring:
        raise ValueError("positions_scoring cannot be empty.")

    ripple_filters = bool(constant_parameters["ripple_filters"])
    particle_type = constant_parameters["particle_type"]
    column_names = constant_parameters["column_names"]
    tolerance = float(constant_parameters["tolerance"])
    rest_energy = float(constant_parameters["rest_energy"])
    kinetic_energy = float(constant_parameters["kinetic_energy"])
    sigma_0_theta = float(constant_parameters["sigma_0_theta"])
    z0 = float(constant_parameters["z0"])

    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive.")

    required_twiss_keys = [
        "twiss_reference_z_mm",
        "twiss_alpha_x",
        "twiss_beta_x",
        "twiss_emittance_x",
        "twiss_alpha_y",
        "twiss_beta_y",
        "twiss_emittance_y",
    ]
    missing_twiss_keys = [
        key for key in required_twiss_keys
        if key not in constant_parameters
    ]
    if missing_twiss_keys:
        raise KeyError(
            "Missing upstream Twiss parameter(s): "
            f"{missing_twiss_keys}"
        )

    if "scatterer_table" not in constant_parameters:
        raise KeyError("Missing 'scatterer_table' in constant_parameters.")
    if "selected_scatterers" not in constant_parameters:
        raise KeyError("Missing 'selected_scatterers' in constant_parameters.")

    E_0 = rest_energy + kinetic_energy

    positions_scoring_mm = 10.0 * np.asarray(
        positions_scoring,
        dtype=float,
    )

    twiss_reference_z_mm = float(
        constant_parameters["twiss_reference_z_mm"]
    )
    alpha_x_ref = float(constant_parameters["twiss_alpha_x"])
    beta_x_ref = float(constant_parameters["twiss_beta_x"])
    emittance_x_ref = float(
        constant_parameters["twiss_emittance_x"]
    )
    alpha_y_ref = float(constant_parameters["twiss_alpha_y"])
    beta_y_ref = float(constant_parameters["twiss_beta_y"])
    emittance_y_ref = float(
        constant_parameters["twiss_emittance_y"]
    )

    if beta_x_ref <= 0.0 or beta_y_ref <= 0.0:
        raise ValueError("Reference beta_x and beta_y must be positive.")
    if emittance_x_ref <= 0.0 or emittance_y_ref <= 0.0:
        raise ValueError("Reference emittance_x and emittance_y must be positive.")
    
    #sigma_0_space = float(
    #    twiss_drift_sigma(
    #        z_mm=np.array([z0]),
    #        alpha_ref=alpha_x_ref,
    #        beta_ref=beta_x_ref,
    #        emittance=emittance_x_ref,
    #        z_ref_mm=twiss_reference_z_mm,
    #    )[0]
    #)

    gaussian_covariance_x_ref = emittance_x_ref * np.array([
        [beta_x_ref, -alpha_x_ref],
        [
            -alpha_x_ref,
            (1.0 + alpha_x_ref**2) / beta_x_ref,
        ],
    ], dtype=float)

    gaussian_covariance_y_ref = emittance_y_ref * np.array([
        [beta_y_ref, -alpha_y_ref],
        [
            -alpha_y_ref,
            (1.0 + alpha_y_ref**2) / beta_y_ref,
        ],
    ], dtype=float)

    L = (float(z0) - float(twiss_reference_z_mm)) * 1.0e-3

    transport_to_z0 = np.array([
        [1.0, L],
        [0.0, 1.0],
    ], dtype=float)

    gaussian_covariance_x_z0 = (
        transport_to_z0
        @ gaussian_covariance_x_ref
        @ transport_to_z0.T
    )

    gaussian_covariance_y_z0 = (
        transport_to_z0
        @ gaussian_covariance_y_ref
        @ transport_to_z0.T
    )
    
    sigma_0_space_x = float(np.sqrt(gaussian_covariance_x_z0[0, 0]))
    sigma_0_space_y = float(np.sqrt(gaussian_covariance_y_z0[0, 0]))
    sigma_0_angle_x = float(np.sqrt(gaussian_covariance_x_z0[1, 1]))
    sigma_0_angle_y = float(np.sqrt(gaussian_covariance_y_z0[1, 1]))

    sigma_0_angle = sigma_0_angle_x
    source_initial_conditions = {
        "z0_mm": float(z0),
        "covariance_x": gaussian_covariance_x_z0.copy(),
        "covariance_y": gaussian_covariance_y_z0.copy(),
        "sigma_space_x_mm": sigma_0_space_x,
        "sigma_space_y_mm": sigma_0_space_y,
        "sigma_angle_x_mrad": sigma_0_angle_x,
        "sigma_angle_y_mrad": sigma_0_angle_y,
    }
    print("\nINITIAL CONDITIONS FROM GAUSSIAN TWISS AT z0:", z0)
    print("P0 x [mm2, mm*mrad; mm*mrad, mrad2]:")
    print(gaussian_covariance_x_z0)
    print("P0 y [mm2, mm*mrad; mm*mrad, mrad2]:")
    print(gaussian_covariance_y_z0)
    print("sigma0_angle x, y [mrad]:", sigma_0_angle_x, sigma_0_angle_y)

    scatterer_table = validate_scatterer_table(
        constant_parameters["scatterer_table"]
    )
    selected_scatterers = list(
        constant_parameters["selected_scatterers"]
    )
    scatterer_models = build_models_for_both_planes(
        scatterer_table,
        selected_scatterers,
    )

    print("\n" + "=" * 70)
    print("SIMULATION SCATTERER CONFIGURATION")
    print("Selected components:", selected_scatterers)
    print("=" * 70)
    print(scatterers_comparison if False else scatterer_table.loc[
        scatterer_table["component"].isin(selected_scatterers)
    ].to_string(index=False))

    setup = setup_dataset(
        file,
        "Simulation",
        E_0,
        positions_scoring,
        tolerance,
        column_names,
    )
    if setup is None or setup.empty:
        raise ValueError("Simulation dataset is missing or empty.")
    df_original = setup.copy()

    df_filtered, idx_dropped = build_sequential_particles(
        df_original,
        label="Simulation",
        positions_scoring=positions_scoring,
    )
    print("Indexes dropped rows:", idx_dropped.tolist()[:20], "...")

    cleaning_cut_mode = str(
        constant_parameters.get(
            "cleaning_cut_mode",
            "ellipse",
        )
    ).strip().lower()

    theta_percentile_min = float(
        constant_parameters.get(
            "theta_percentile_min",
            0.0,
        )
    )

    theta_percentile_max = float(
        constant_parameters.get(
            "theta_percentile_max",
            100.0,
        )
    )

    ellipse_peak_fraction = float(
        constant_parameters.get(
            "ellipse_peak_fraction",
            0.001,
        )
    )
    angle_percentile_min = float(constant_parameters.get(
        "angle_percentile_min",
        1.0,
    ))
    angle_percentile_max = float(constant_parameters.get(
        "angle_percentile_man",
        99.0,
    ))

    (
        results_original,
        results_filtered,
        results_masked,
        df_filtered,
        df_masked,
        surface_data_original,
        surface_data_filtered,
        surface_data_masked,
        stored_surface_plots,
        stored_distribution_plots,
        surface_data_masked_cut,
        surface_data_filtered_variations,
    ) = analyze_dataset(
        df_original,
        df_filtered,
        "Simulation",
        positions_scoring,
        ripple_filters=ripple_filters,
        particle_type=particle_type,
        cleaning_cut_mode=cleaning_cut_mode,
        theta_percentile_min=theta_percentile_min,
        theta_percentile_max=theta_percentile_max,
        ellipse_peak_fraction=ellipse_peak_fraction,
        angle_percentile_min=angle_percentile_min,
        angle_percentile_max=angle_percentile_max,

    )
    # ============================================================
    # KDE ELLIPTICAL-CUT STUDY
    #
    # The study starts from the sequentially filtered dataset,
    # before the standard ellipse_cut used to construct df_masked.
    # ============================================================

    kde_cut_levels = (
        0.90,
        0.75,
        0.6065,
        0.50,
        0.10,
    )

    twiss_cuts_dataframe, twiss_cuts = (
        twiss_from_different_cuts(
            df_original=df_filtered,

            cut_levels=kde_cut_levels,

            positions_scoring=positions_scoring,

            label="Filtered dataset",

            lim=(-50.0, 50.0),

            gridsize=250,
        )
    )

    print("\n========== KDE TWISS-CUT STUDY ==========")

    print(
        "Dataframe shape:",
        twiss_cuts_dataframe.shape,
    )

    print(
        "Columns:",
        twiss_cuts_dataframe.columns.tolist(),
    )

    print(
        twiss_cuts_dataframe.to_string(
            index=False
        )
    )

    print("==========================================\n")

    surface_slider_hist = show_surface_plots_slider(
        stored_surface_plots,
        surface_data_masked,
        surface_data_filtered,
        surface_data_masked_cut,
        ripple_filters=ripple_filters,
        particle_type=particle_type,
        positions_scoring=positions_scoring,
        show=False,
    )

    surface_slider_distr = show_distribution_slider(
        stored_distribution_plots,
        results_masked,
        show=False,
    )

    phase_space_3d = show_phase_space_3d_plotly_slider(
        stored_distribution_plots,
        show=False,
    )
    twiss_results_xxp = phase_space_3d["twiss_results_xxp"]
    twiss_results_yyp = phase_space_3d["twiss_results_yyp"]

    ellipse_comparison = show_twiss_ellipse_comparison_slider(
        results_filtered,
        twiss_results_xxp,
        twiss_results_yyp,
        target_label="60.65% peak density",
        center_stat_ellipse_on_fit=True,
        show=False,
    )

    evolution_plot = plot_evolution_fit(
        results_original,
        results_masked,
        show=False,
    )

    plots_evolution_twiss_fit = plot_evolution_twiss_fit(
        results_masked,
        twiss_cuts_dataframe,
        show=False,
    )
    twiss_cuts_dataframe, twiss_cuts = (
        twiss_from_different_cuts(
            df_original=df_filtered,
            cut_levels=(
                0.90,
                0.75,
                0.6065,
                0.50,
                0.10,
            ),
            positions_scoring=positions_scoring,
            label="Filtered dataset",
            lim=(-50.0, 50.0),
            gridsize=250,
        )
    )

    plots_comparison_twiss_parameters = (
        plot_comparison_twiss_parameters(
            statistics_reference=results_filtered,
            twiss_cuts_dataframe=twiss_cuts_dataframe,
            target_suffix="6065",
            target_label="60.65% peak density",
            dataset_label="Filtered dataset",
            show=False,
        )
    )
    analysis_dataframes = [df_original,
        df_filtered]
    xbin = make_global_analysis_grid(
        analysis_dataframes,
        columns=(
            "x - coordinate",
            "y - coordinate",
        ),
        n_points=4097,
        low_percentile=0.1,
        high_percentile=99.9,
        padding_fraction=0.10,
        minimum_half_width=1.0,
    )
    xbin = refine_uniform_grid(
        xbin,
        maximum_step=40.0 / 2047.0,
    )

    xpbin = make_global_analysis_grid(
        analysis_dataframes,
        columns=(
            "x_prime",
            "y_prime",
        ),
        n_points=4097,
        low_percentile=0.1,
        high_percentile=99.9,
        padding_fraction=0.10,
        minimum_half_width=0.1,
    )

    covariance_measured_x = np.concatenate((
        [float(gaussian_covariance_x_z0[0, 1])],
        np.asarray(
            [row["cov_x"] for row in results_masked],
            dtype=float,
        ),
    ))

    covariance_measured_y = np.concatenate((
        [float(gaussian_covariance_y_z0[0, 1])],
        np.asarray(
            [row["cov_y"] for row in results_masked],
            dtype=float,
        ),
    ))


    (
        scatterers_comparison,
        direct_methods_comparison,
        inverse_methods_comparison,
        sigma_meas_xp,
        sigma_meas_yp,
        sigma_meas_x,
        sigma_meas_y,
        sigma_meas_theta,
    ) = run_analysis_simulations(
        results_filtered=results_masked,
        xbin=xbin,
        xpbin=xpbin,
        z0=z0,

        sigma_0_angle=sigma_0_angle,

        sigma_0_space_x=sigma_0_space_x,
        sigma_0_space_y=sigma_0_space_y,
        sigma_0_theta=sigma_0_theta,

        positions_scoring_mm=positions_scoring_mm,
        scatterer_models=scatterer_models,
        deconvolution_verbose=True,

        covariance_measured_x=covariance_measured_x,
        covariance_measured_y=covariance_measured_y,

        sigma_0_angle_x=sigma_0_angle_x,
        sigma_0_angle_y=sigma_0_angle_y,
    )


    sigma_difference_squares_x = read_multilevel_column(
        inverse_methods_comparison,
        "FROM DIFFERENCE OF SQUARES",
        "STD in x (mm)",
    )

    sigma_difference_squares_y = read_multilevel_column(
        inverse_methods_comparison,
        "FROM DIFFERENCE OF SQUARES",
        "STD in y (mm)",
    )

    sigma_deconvolution_x = read_multilevel_column(
        inverse_methods_comparison,
        "FROM DECONVOLUTION",
        "STD in x (mm)",
    )

    sigma_deconvolution_y = read_multilevel_column(
        inverse_methods_comparison,
        "FROM DECONVOLUTION",
        "STD in y (mm)",
    )

    sigma_state_space_x = read_multilevel_column(
        inverse_methods_comparison,
        "FROM STATE SPACE",
        "STD in x (mm)",
    )

    sigma_state_space_y = read_multilevel_column(
        inverse_methods_comparison,
        "FROM STATE SPACE",
        "STD in y (mm)",
    )


    # Le serie inverse includono il punto iniziale z0.
    # Per il fit Twiss usiamo soltanto le quattro superfici
    # presenti in positions_scoring_mm.
    sigma_difference_squares_x = (
        sigma_difference_squares_x[1:]
    )

    sigma_difference_squares_y = (
        sigma_difference_squares_y[1:]
    )

    sigma_deconvolution_x = (
        sigma_deconvolution_x[1:]
    )

    sigma_deconvolution_y = (
        sigma_deconvolution_y[1:]
    )

    sigma_state_space_x = (
        sigma_state_space_x[1:]
    )

    sigma_state_space_y = (
        sigma_state_space_y[1:]
    )

    emittance_reconstruction = (
        build_emittance_reconstruction_comparison(
            z_origin_mm=twiss_reference_z_mm,

            positions_scoring_mm=positions_scoring_mm,

            # Caso "misurato": sono le sigma spaziali finali
            # ottenute dalla simulazione.
            sigma_measured_x_mm=sigma_meas_x[1:],
            sigma_measured_y_mm=sigma_meas_y[1:],

            sigma_difference_squares_x_mm=(
                sigma_difference_squares_x
            ),
            sigma_difference_squares_y_mm=(
                sigma_difference_squares_y
            ),

            sigma_deconvolution_x_mm=(
                sigma_deconvolution_x
            ),
            sigma_deconvolution_y_mm=(
                sigma_deconvolution_y
            ),

            sigma_state_space_x_mm=(
                sigma_state_space_x
            ),
            sigma_state_space_y_mm=(
                sigma_state_space_y
            ),

            theoretical_alpha_x=alpha_x_ref,
            theoretical_beta_x=beta_x_ref,
            theoretical_emittance_x=emittance_x_ref,

            theoretical_alpha_y=alpha_y_ref,
            theoretical_beta_y=beta_y_ref,
            theoretical_emittance_y=emittance_y_ref,
        )
    )

    emittance_reconstruction_table = (
        emittance_reconstruction[
            "comparison_table"
        ]
    )

    print("\n" + "=" * 80)
    print("TWISS / EMITTANCE RECONSTRUCTION COMPARISON")
    print("=" * 80)
    print(
        emittance_reconstruction_table.to_string(
            index=False
        )
    )
    print("=" * 80)

    inverse_beam_geometry_air = plot_inverse_beam_geometry(
        z_results_mm=np.concatenate(([z0], positions_scoring_mm)),
        sigma_sim_x=sigma_meas_x,
        sigma_sim_y=sigma_meas_y,
        sigma_diffquad_x=inverse_methods_comparison[
            ("FROM DIFFERENCE OF SQUARES", "STD in x (mm)")
        ].to_numpy(dtype=float),
        sigma_diffquad_y=inverse_methods_comparison[
            ("FROM DIFFERENCE OF SQUARES", "STD in y (mm)")
        ].to_numpy(dtype=float),
        sigma_statespace_x=inverse_methods_comparison[
            ("FROM STATE SPACE", "STD in x (mm)")
        ].to_numpy(dtype=float),
        sigma_statespace_y=inverse_methods_comparison[
            ("FROM STATE SPACE", "STD in y (mm)")
        ].to_numpy(dtype=float),
        sigma_deconvolution_x=inverse_methods_comparison[
            ("FROM DECONVOLUTION", "STD in x (mm)")
        ].to_numpy(dtype=float),
        sigma_deconvolution_y=inverse_methods_comparison[
            ("FROM DECONVOLUTION", "STD in y (mm)")
        ].to_numpy(dtype=float),
        alpha_x_ref=alpha_x_ref,
        beta_x_ref=beta_x_ref,
        emittance_x_ref=emittance_x_ref,
        alpha_y_ref=alpha_y_ref,
        beta_y_ref=beta_y_ref,
        emittance_y_ref=emittance_y_ref,
        z_ref_mm=twiss_reference_z_mm,
        z_min_mm=z0,
        z_max_mm=1600.0,
        n_theory=281,
        selected_scatterers=selected_scatterers,
        ripple_filters=ripple_filters,
        simulation_label="Simulation",
    )

    full_covariance_reconstruction = (
        reconstruct_optics_from_full_covariance(
            df=df_original,
            positions_scoring_mm=positions_scoring_mm,
            scatterer_models=scatterer_models,
            z_reference_mm=twiss_reference_z_mm,
        )
    )

    print("\n" + "=" * 80)
    print("OTTICA DA MATRICE COMPLETA — DATI SENZA TAGLIO THETA")
    print("=" * 80)

    print(
        full_covariance_reconstruction["table"].to_string(
            index=False,
        )
    )



    return {
        "source_initial_conditions": source_initial_conditions,
        "results_original": results_original,
        "results_filtered": results_filtered,
        "results_masked": results_masked,
        "df_filtered": df_filtered,
        "df_masked": df_masked,
        "full_covariance_reconstruction": full_covariance_reconstruction,
        "surface_slider_hist": surface_slider_hist,
        "surface_slider_distr": surface_slider_distr,
        "phase_space_3d": phase_space_3d,
        "evolution_plot": evolution_plot,
        "plots_evolution_twiss_fit": plots_evolution_twiss_fit,
        "plots_comparison_twiss_parameters": plots_comparison_twiss_parameters,
        "ellipse_comparison": ellipse_comparison,
        "scatterers_comparison": scatterers_comparison,
        "direct_methods_comparison": direct_methods_comparison,
        "inverse_methods_comparison": inverse_methods_comparison,
        "selected_scatterers": selected_scatterers,
        "selected_scatterer_table": scatterers_comparison,
        "inverse_beam_geometry_air": inverse_beam_geometry_air,
        "emittance_reconstruction": emittance_reconstruction,
        "emittance_reconstruction_table": (emittance_reconstruction_table),
    }

def run_whole_bar_of_charge(file, constant_parameters):
    """
    Complete analysis for the bar-of-charge source.

    Args:
        file: Path of the input file.
        constant_parameters: Dict of analysis parameters (see `get_default_parameters` in the matching streamlit module).

    Returns:
        Dict of results.
    """
    positions_scoring = list(constant_parameters["positions_scoring"])

    if not positions_scoring:
        raise ValueError("positions_scoring cannot be empty.")

    ripple_filters = bool(constant_parameters["ripple_filters"])
    particle_type = constant_parameters["particle_type"]
    column_names = constant_parameters["column_names"]
    tolerance = float(constant_parameters["tolerance"])
    rest_energy = float(constant_parameters["rest_energy"])
    kinetic_energy = float(constant_parameters["kinetic_energy"])
    FWHM_0_x= float(constant_parameters["FWHM_0_x"])
    FWHM_0_y= float(constant_parameters["FWHM_0_y"])
    sigma_0_angle = float(constant_parameters["sigma_0_angle"])
    sigma_0_theta = float(constant_parameters["sigma_0_theta"])
    z0 = float(constant_parameters["z0"])

    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive.")

    required_twiss_keys = [
        "twiss_reference_z_mm",
        "twiss_alpha_x",
        "twiss_beta_x",
        "twiss_emittance_x",
        "twiss_alpha_y",
        "twiss_beta_y",
        "twiss_emittance_y",
    ]
    missing_twiss_keys = [
        key for key in required_twiss_keys
        if key not in constant_parameters
    ]
    if missing_twiss_keys:
        raise KeyError(
            "Missing upstream Twiss parameter(s): "
            f"{missing_twiss_keys}"
        )

    if "scatterer_table" not in constant_parameters:
        raise KeyError("Missing 'scatterer_table' in constant_parameters.")
    if "selected_scatterers" not in constant_parameters:
        raise KeyError("Missing 'selected_scatterers' in constant_parameters.")

    E_0 = rest_energy + kinetic_energy

    positions_scoring_mm = 10.0 * np.asarray(
        positions_scoring,
        dtype=float,
    )

    twiss_reference_z_mm = float(
        constant_parameters["twiss_reference_z_mm"]
    )
    alpha_x_ref = float(constant_parameters["twiss_alpha_x"])
    beta_x_ref = float(constant_parameters["twiss_beta_x"])
    emittance_x_ref = float(
        constant_parameters["twiss_emittance_x"]
    )
    alpha_y_ref = float(constant_parameters["twiss_alpha_y"])
    beta_y_ref = float(constant_parameters["twiss_beta_y"])
    emittance_y_ref = float(
        constant_parameters["twiss_emittance_y"]
    )

    if beta_x_ref <= 0.0 or beta_y_ref <= 0.0:
        raise ValueError("Reference beta_x and beta_y must be positive.")
    if emittance_x_ref <= 0.0 or emittance_y_ref <= 0.0:
        raise ValueError("Reference emittance_x and emittance_y must be positive.")
    
    #sigma_0_space = float(
    #    twiss_drift_sigma(
    #        z_mm=np.array([z0]),
    #        alpha_ref=alpha_x_ref,
    #        beta_ref=beta_x_ref,
    #        emittance=emittance_x_ref,
    #        z_ref_mm=twiss_reference_z_mm,
    #    )[0]
    #)


    required_bar_keys = [
        "bar_full_width_x",
        "bar_full_height_x",
        "bar_phase_x_deg",
        "bar_full_width_y",
        "bar_full_height_y",
        "bar_phase_y_deg",
    ]

    missing_bar_keys = [
        key
        for key in required_bar_keys
        if key not in constant_parameters
    ]

    if missing_bar_keys:
        raise KeyError(
            "Missing normalized bar source parameters: "
            f"{missing_bar_keys}"
        )

    # Preserve the input transformation parameters.
    bar_transform_parameters = {
        "x": {
            "alpha": alpha_x_ref,
            "beta": beta_x_ref,
            "emittance_scale": emittance_x_ref,
        },
        "y": {
            "alpha": alpha_y_ref,
            "beta": beta_y_ref,
            "emittance_scale": emittance_y_ref,
        },
    }

    bar_covariance_x_ref = bar_source_covariance(
        alpha=alpha_x_ref,
        beta=beta_x_ref,
        emittance_scale=emittance_x_ref,
        full_width=float(
            constant_parameters["bar_full_width_x"]
        ),
        full_height=float(
            constant_parameters["bar_full_height_x"]
        ),
        phase_deg=float(
            constant_parameters["bar_phase_x_deg"]
        ),
    )

    bar_covariance_y_ref = bar_source_covariance(
        alpha=alpha_y_ref,
        beta=beta_y_ref,
        emittance_scale=emittance_y_ref,
        full_width=float(
            constant_parameters["bar_full_width_y"]
        ),
        full_height=float(
            constant_parameters["bar_full_height_y"]
        ),
        phase_deg=float(
            constant_parameters["bar_phase_y_deg"]
        ),
    )
    

    bar_twiss_x_ref = twiss_from_bar_covariance(
        bar_covariance_x_ref
    )

    bar_twiss_y_ref = twiss_from_bar_covariance(
        bar_covariance_y_ref
    )

    # These local variables now describe the actual RMS bar.
    alpha_x_ref = bar_twiss_x_ref["alpha"]
    beta_x_ref = bar_twiss_x_ref["beta"]
    emittance_x_ref = bar_twiss_x_ref["emittance"]

    alpha_y_ref = bar_twiss_y_ref["alpha"]
    beta_y_ref = bar_twiss_y_ref["beta"]
    emittance_y_ref = bar_twiss_y_ref["emittance"]


    def covariance_at_z(covariance_ref, z_mm):
        L = (
            float(z_mm) - twiss_reference_z_mm
        ) * 1e-3

        transport = np.array(
            [
                [1.0, L],
                [0.0, 1.0],
            ],
            dtype=float,
        )

        return (
            transport
            @ covariance_ref
            @ transport.T
        )

    bar_covariance_x_z0 = covariance_at_z(
        bar_covariance_x_ref,
        z0,
    )

    bar_covariance_y_z0 = covariance_at_z(
        bar_covariance_y_ref,
        z0,
    )

    sigma_0_space_x = float(
        np.sqrt(bar_covariance_x_z0[0, 0])
    )

    sigma_0_space_y = float(
        np.sqrt(bar_covariance_y_z0[0, 0])
    )
    
    sigma_0_angle_x = float(
        np.sqrt(bar_covariance_x_z0[1, 1])
    )

    sigma_0_angle_y = float(
        np.sqrt(bar_covariance_y_z0[1, 1])
    )

    scatterer_table = validate_scatterer_table(
        constant_parameters["scatterer_table"]
    )
    selected_scatterers = list(
        constant_parameters["selected_scatterers"]
    )
    scatterer_models = build_models_for_both_planes(
        scatterer_table,
        selected_scatterers,
    )

    print("\n" + "=" * 70)
    print("SIMULATION SCATTERER CONFIGURATION")
    print("Selected components:", selected_scatterers)
    print("=" * 70)
    print(scatterers_comparison if False else scatterer_table.loc[
        scatterer_table["component"].isin(selected_scatterers)
    ].to_string(index=False))

    setup = setup_dataset(
        file,
        "Simulation",
        E_0,
        positions_scoring,
        tolerance,
        column_names,
    )
    df_original = setup.copy()

    df_filtered, idx_dropped = build_sequential_particles(
        df_original,
        label="Simulation",
        positions_scoring=positions_scoring,
    )
    print("Indexes dropped rows:", idx_dropped.tolist()[:20], "...")

    cleaning_cut_mode = str(
        constant_parameters.get(
            "cleaning_cut_mode",
            "ellipse",
        )
    ).strip().lower()

    theta_percentile_min = float(
        constant_parameters.get(
            "theta_percentile_min",
            0.0,
        )
    )

    theta_percentile_max = float(
        constant_parameters.get(
            "theta_percentile_max",
            100.0,
        )
    )

    ellipse_peak_fraction = float(
        constant_parameters.get(
            "ellipse_peak_fraction",
            0.001,
        )
    )


    angle_percentile_min = float(constant_parameters.get(
        "angle_percentile_min",
        1.0,
    ))

    angle_percentile_max = float(constant_parameters.get(
        "angle_percentile_max",
        99.0,
    ))

    bar_rectangular=constant_parameters.get(
        "bar_fit_rectangular",
        False,
    )
    bar_sigma_quantity=constant_parameters.get(
        "bar_sigma_quantity",
        "total_rms",
    )
    bar_quadrature_order=constant_parameters.get(
        "bar_fit_quadrature_order",
        24,
    )

    (
        results_original,
        results_filtered,
        results_masked,
        df_filtered,
        df_masked,
        surface_data_original,
        surface_data_filtered,
        surface_data_masked,
        stored_surface_plots,
        stored_distribution_plots,
        surface_data_masked_cut,
        surface_data_filtered_variations,
    ) = bar(
        df_original,
        df_filtered,
        "Simulation",
        positions_scoring,
        ripple_filters=ripple_filters,
        particle_type=particle_type,
        cleaning_cut_mode=cleaning_cut_mode,
        theta_percentile_min=theta_percentile_min,
        theta_percentile_max=theta_percentile_max,
        ellipse_peak_fraction=ellipse_peak_fraction,
        angle_percentile_max=angle_percentile_max,
        angle_percentile_min=angle_percentile_min,
        bar_rectangular=bar_rectangular, 
        bar_sigma_quantity=bar_sigma_quantity,
        bar_quadrature_order=bar_quadrature_order,

    )
    # ============================================================
    # KDE ELLIPTICAL-CUT STUDY
    #
    # The study starts from the sequentially filtered dataset,
    # before the standard ellipse_cut used to construct df_masked.
    # ============================================================

    kde_cut_levels = (
        0.90,
        0.75,
        0.6065,
        0.50,
        0.10,
    )

    twiss_cuts_dataframe, twiss_cuts = (
        twiss_from_different_cuts(
            df_original=df_filtered,

            cut_levels=kde_cut_levels,

            positions_scoring=positions_scoring,

            label="Filtered dataset",

            lim=(-50.0, 50.0),

            gridsize=250,
        )
    )

    print("\n========== KDE TWISS-CUT STUDY ==========")

    print(
        "Dataframe shape:",
        twiss_cuts_dataframe.shape,
    )

    print(
        "Columns:",
        twiss_cuts_dataframe.columns.tolist(),
    )

    print(
        twiss_cuts_dataframe.to_string(
            index=False
        )
    )

    print("==========================================\n")

    surface_slider_hist = show_surface_plots_slider(
        stored_surface_plots,
        surface_data_masked,
        surface_data_filtered,
        surface_data_masked_cut,
        ripple_filters=ripple_filters,
        particle_type=particle_type,
        positions_scoring=positions_scoring,
        show=False,
    )

    surface_slider_distr = show_distribution_slider(
        stored_distribution_plots,
        results_masked,
        show=False,
    )

    #phase_space_3d = show_phase_space_3d_plotly_slider(
    #    stored_distribution_plots,
    #    show=False,
    #)
    #twiss_results_xxp = phase_space_3d["twiss_results_xxp"]
    #twiss_results_yyp = phase_space_3d["twiss_results_yyp"]

    #ellipse_comparison = show_twiss_ellipse_comparison_slider(
    #    results_filtered,
    #    twiss_results_xxp,
    #    twiss_results_yyp,
    #    target_label="60.65% peak density",
    #    center_stat_ellipse_on_fit=True,
    #    show=False,
    #)

    evolution_plot = plot_evolution_fit(
        results_original,
        results_masked,
        show=False,
    )

    plots_evolution_twiss_fit = plot_evolution_twiss_fit(
        results_masked,
        twiss_cuts_dataframe,
        show=False,
    )
    twiss_cuts_dataframe, twiss_cuts = (
        twiss_from_different_cuts(
            df_original=df_filtered,
            cut_levels=(
                0.90,
                0.75,
                0.6065,
                0.50,
                0.10,
            ),
            positions_scoring=positions_scoring,
            label="Filtered dataset",
            lim=(-50.0, 50.0),
            gridsize=250,
        )
    )

    plots_comparison_twiss_parameters = (
        plot_comparison_twiss_parameters(
            statistics_reference=results_filtered,
            twiss_cuts_dataframe=twiss_cuts_dataframe,
            target_suffix="6065",
            target_label="60.65% peak density",
            dataset_label="Filtered dataset",
            show=False,
        )
    )
    analysis_dataframes = [df_original,
        df_filtered]
    xbin = make_global_analysis_grid(
        analysis_dataframes,
        columns=(
            "x - coordinate",
            "y - coordinate",
        ),
        n_points=4097,
        low_percentile=0.1,
        high_percentile=99.9,
        padding_fraction=0.10,
        minimum_half_width=1.0,
    )
    xbin = refine_uniform_grid(
        xbin,
        maximum_step=40.0 / 2047.0,
    )

    xpbin = make_global_analysis_grid(
        analysis_dataframes,
        columns=(
            "x_prime",
            "y_prime",
        ),
        n_points=4097,
        low_percentile=0.1,
        high_percentile=99.9,
        padding_fraction=0.10,
        minimum_half_width=0.1,
    )

    covariance_measured_x = np.concatenate((
        [float(bar_covariance_x_z0[0, 1])],
        np.asarray(
            [row["cov_x"] for row in results_masked],
            dtype=float,
        ),
    ))

    covariance_measured_y = np.concatenate((
        [float(bar_covariance_y_z0[0, 1])],
        np.asarray(
            [row["cov_y"] for row in results_masked],
            dtype=float,
        ),
    ))

    (
        scatterers_comparison,
        direct_methods_comparison,
        inverse_methods_comparison,
        sigma_meas_xp,
        sigma_meas_yp,
        sigma_meas_x,
        sigma_meas_y,
        sigma_meas_theta,
    ) = run_analysis_simulations(
        results_filtered=results_masked,
        xbin=xbin,
        xpbin=xpbin,
        z0=z0,

        sigma_0_angle=sigma_0_angle,

        sigma_0_space_x=sigma_0_space_x,
        sigma_0_space_y=sigma_0_space_y,
        sigma_0_theta=sigma_0_theta,

        positions_scoring_mm=positions_scoring_mm,
        scatterer_models=scatterer_models,
        deconvolution_verbose=True,

        covariance_measured_x=covariance_measured_x,
        covariance_measured_y=covariance_measured_y,

        sigma_0_angle_x=sigma_0_angle_x,
        sigma_0_angle_y=sigma_0_angle_y,
    )


    sigma_difference_squares_x = read_multilevel_column(
        inverse_methods_comparison,
        "FROM DIFFERENCE OF SQUARES",
        "STD in x (mm)",
    )

    sigma_difference_squares_y = read_multilevel_column(
        inverse_methods_comparison,
        "FROM DIFFERENCE OF SQUARES",
        "STD in y (mm)",
    )

    sigma_deconvolution_x = read_multilevel_column(
        inverse_methods_comparison,
        "FROM DECONVOLUTION",
        "STD in x (mm)",
    )

    sigma_deconvolution_y = read_multilevel_column(
        inverse_methods_comparison,
        "FROM DECONVOLUTION",
        "STD in y (mm)",
    )

    sigma_state_space_x = read_multilevel_column(
        inverse_methods_comparison,
        "FROM STATE SPACE",
        "STD in x (mm)",
    )

    sigma_state_space_y = read_multilevel_column(
        inverse_methods_comparison,
        "FROM STATE SPACE",
        "STD in y (mm)",
    )


    # Le serie inverse includono il punto iniziale z0.
    # Per il fit Twiss usiamo soltanto le quattro superfici
    # presenti in positions_scoring_mm.
    sigma_difference_squares_x = (
        sigma_difference_squares_x[1:]
    )

    sigma_difference_squares_y = (
        sigma_difference_squares_y[1:]
    )

    sigma_deconvolution_x = (
        sigma_deconvolution_x[1:]
    )

    sigma_deconvolution_y = (
        sigma_deconvolution_y[1:]
    )

    sigma_state_space_x = (
        sigma_state_space_x[1:]
    )

    sigma_state_space_y = (
        sigma_state_space_y[1:]
    )

    emittance_reconstruction = (
        build_emittance_reconstruction_comparison(
            z_origin_mm=twiss_reference_z_mm,

            positions_scoring_mm=positions_scoring_mm,

            # Caso "misurato": sono le sigma spaziali finali
            # ottenute dalla simulazione.
            sigma_measured_x_mm=sigma_meas_x[1:],
            sigma_measured_y_mm=sigma_meas_y[1:],

            sigma_difference_squares_x_mm=(
                sigma_difference_squares_x
            ),
            sigma_difference_squares_y_mm=(
                sigma_difference_squares_y
            ),

            sigma_deconvolution_x_mm=(
                sigma_deconvolution_x
            ),
            sigma_deconvolution_y_mm=(
                sigma_deconvolution_y
            ),

            sigma_state_space_x_mm=(
                sigma_state_space_x
            ),
            sigma_state_space_y_mm=(
                sigma_state_space_y
            ),

            theoretical_alpha_x=alpha_x_ref,
            theoretical_beta_x=beta_x_ref,
            theoretical_emittance_x=emittance_x_ref,

            theoretical_alpha_y=alpha_y_ref,
            theoretical_beta_y=beta_y_ref,
            theoretical_emittance_y=emittance_y_ref,
        )
    )

    emittance_reconstruction_table = (
        emittance_reconstruction[
            "comparison_table"
        ]
    )

    print("\n" + "=" * 80)
    print("TWISS / EMITTANCE RECONSTRUCTION COMPARISON")
    print("=" * 80)
    print(
        emittance_reconstruction_table.to_string(
            index=False
        )
    )
    print("=" * 80)

    inverse_beam_geometry_air = plot_inverse_beam_geometry(
        z_results_mm=np.concatenate(([z0], positions_scoring_mm)),
        sigma_sim_x=sigma_meas_x,
        sigma_sim_y=sigma_meas_y,
        sigma_diffquad_x=inverse_methods_comparison[
            ("FROM DIFFERENCE OF SQUARES", "STD in x (mm)")
        ].to_numpy(dtype=float),
        sigma_diffquad_y=inverse_methods_comparison[
            ("FROM DIFFERENCE OF SQUARES", "STD in y (mm)")
        ].to_numpy(dtype=float),
        sigma_statespace_x=inverse_methods_comparison[
            ("FROM STATE SPACE", "STD in x (mm)")
        ].to_numpy(dtype=float),
        sigma_statespace_y=inverse_methods_comparison[
            ("FROM STATE SPACE", "STD in y (mm)")
        ].to_numpy(dtype=float),
        sigma_deconvolution_x=inverse_methods_comparison[
            ("FROM DECONVOLUTION", "STD in x (mm)")
        ].to_numpy(dtype=float),
        sigma_deconvolution_y=inverse_methods_comparison[
            ("FROM DECONVOLUTION", "STD in y (mm)")
        ].to_numpy(dtype=float),
        alpha_x_ref=alpha_x_ref,
        beta_x_ref=beta_x_ref,
        emittance_x_ref=emittance_x_ref,
        alpha_y_ref=alpha_y_ref,
        beta_y_ref=beta_y_ref,
        emittance_y_ref=emittance_y_ref,
        z_ref_mm=twiss_reference_z_mm,
        z_min_mm=z0,
        z_max_mm=1600.0,
        n_theory=281,
        selected_scatterers=selected_scatterers,
        ripple_filters=ripple_filters,
        simulation_label="Simulation",
    )

    full_covariance_reconstruction = (
        reconstruct_optics_from_full_covariance(
            df=df_original,
            positions_scoring_mm=positions_scoring_mm,
            scatterer_models=scatterer_models,
            z_reference_mm=twiss_reference_z_mm,
        )
    )

    print("\n" + "=" * 80)
    print("OTTICA DA MATRICE COMPLETA — DATI SENZA TAGLIO THETA")
    print("=" * 80)

    print(
        full_covariance_reconstruction["table"].to_string(
            index=False,
        )
    )


    return {
        "results_original": results_original,
        "results_filtered": results_filtered,
        "results_masked": results_masked,
        "df_filtered": df_filtered,
        "df_masked": df_masked,
        "full_covariance_reconstruction": full_covariance_reconstruction,
        "surface_slider_hist": surface_slider_hist,
        "surface_slider_distr": surface_slider_distr,
        #"phase_space_3d": phase_space_3d,
        "evolution_plot": evolution_plot,
        "plots_evolution_twiss_fit": plots_evolution_twiss_fit,
        "plots_comparison_twiss_parameters": plots_comparison_twiss_parameters,
        #"ellipse_comparison": ellipse_comparison,
        "scatterers_comparison": scatterers_comparison,
        "direct_methods_comparison": direct_methods_comparison,
        "inverse_methods_comparison": inverse_methods_comparison,
        "selected_scatterers": selected_scatterers,
        "selected_scatterer_table": scatterers_comparison,
        "inverse_beam_geometry_air": inverse_beam_geometry_air,
        "emittance_reconstruction": emittance_reconstruction,
        "emittance_reconstruction_table": (emittance_reconstruction_table),
    }


def run_CT(folder, runs, params, progress_callback=None, library_module=None):
    """
    Tomography in both planes for bar or Gaussian sources: measured, configured-scattering and fitted-Gaussian branches.

    Args:
        folder: Folder with the CT simulation files.
        runs: CT run table (files and phases).
        params: Parameter dict.
        progress_callback: Optional function called with progress updates. Default: None.
        library_module: Library module (normally `libreriaberetta`). Default: None.

    Returns:
        Dict of results.
    """
    from pathlib import Path
    lib = library(params, library_module)
    p = copy.deepcopy(params)
    p.pop("ct_gaussian_population", None)
    # Disable pooled/reflected/repeated radial profiles for this reconstruction mode.
    p["ct_radial_symmetry_x"] = False
    p["ct_radial_symmetry_y"] = False
    if p.get("ct_quality", "standard") not in QUALITY:
        raise ValueError("Unknown ct_quality")
    root = Path(folder).expanduser().resolve()
    table = ct_prepare_projection_phases(runs, p)
    if table.empty or "file" not in table:
        raise ValueError("Manifest requires a file column")
    p["scatterer_table"] = lib.ct_scatterer_records(p.get("scatterer_table", []))
    for plane in ("x", "y"):
        if p.get(f"ct_source_model_{plane}", "bar") not in ("bar", "gaussian"):
            raise ValueError("Source models must be bar or gaussian")
        col = f"phase_{plane}_reconstruction_deg"
        if col not in table:
            raise ValueError(f"Missing {col}: both planes require their actual simulated phases")
        phases = pd.to_numeric(table[col], errors="coerce").to_numpy(float)
        if not np.all(np.isfinite(phases)):
            raise ValueError(f"Invalid source phases in {col}")
        table[col] = phases
        angles = np.unique(np.round([lib.ct_geometry(p, plane, a)[1] for a in phases], 8))
        if len(angles) < 3:
            raise ValueError(f"Plane {plane}: fewer than three distinct tomographic orientations")
        gap = float(np.diff(np.r_[angles, angles[0] + 180.]).max())
        if gap > float(p.get("ct_max_angular_gap_deg", 15.)):
            raise ValueError(f"Plane {plane}: angular coverage insufficient, maximum gap={gap:.6g} deg")

    def notify(current, text):
        if progress_callback is not None:
            progress_callback({"current": current, "total": len(table), "file": text, "status": text})

    records, diagnostics = [], []
    caches = {plane: [] for plane in ("x", "y")}
    ranges = {plane: [] for plane in ("x", "y")}
    scales = {}
    paths = [(root / str(value)).resolve() for value in table.file]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate files in manifest")
    with tempfile.TemporaryDirectory(prefix="ct_selected_") as temp:
        notify(0, "Preprocessing selected profiles in both planes")
        for i, ((_, row), path) in enumerate(zip(table.iterrows(), paths)):
            if not path.is_file():
                raise FileNotFoundError(path)
            frame = read_surface(path, p)
            for plane in ("x", "y"):
                _, kept, info = selection(frame, p, plane, lib)
                actual_phase = float(row[f"phase_{plane}_deg"])
                phase = float(row[f"phase_{plane}_reconstruction_deg"])
                scale, angle, sign = lib.ct_geometry(p, plane, phase)
                if plane in scales and not np.isclose(scales[plane], scale, rtol=1e-12, atol=0):
                    raise ValueError("Fixed source/transport scale must be shared across a sinogram")
                scales[plane] = float(scale)
                position = kept[f"{plane} - coordinate"].to_numpy(float)
                position = position - float(p.get(f"ct_offset_{plane}_mm", 0.))
                coordinate = sign * position / scale
                weights = kept.weight.to_numpy(float)
                rng = np.random.default_rng(int(p.get("ct_random_seed", 1729)) + i*2 + (plane == "y"))
                train = rng.random(len(coordinate)) < .5
                filename = Path(temp) / f"{plane}_{i:06d}.npz"
                np.savez(filename, t=coordinate, w=weights, train=train, angle=float(angle))
                caches[plane].append(filename)
                ranges[plane].append(float(np.max(np.abs(coordinate))))
                diagnostics.append({"file": str(path), "plane": plane,
                                    "source_model": p.get(f"ct_source_model_{plane}", "bar"),
                                    "phase_deg": phase,
                                    "actual_source_phase_deg": actual_phase,
                                    "reconstruction_phase_deg": phase,
                                    "phase_assignment": row[f"phase_{plane}_assignment"],
                                    "effective_angle_deg": float(angle),
                                    "scale_mm": float(scale), **info})
            records.append({"file": str(path), **{k: row[k] for k in row.index if k != "file"}})
            del frame
            notify(i+1, path.name)
        result = {"diagnostics": pd.DataFrame(diagnostics), "parameters": p, "runs": pd.DataFrame(records),
                  "pipeline_version": "ct_three_branch_v1"}
        for plane in ("x", "y"):
            notify(len(table), f"Three-branch CT in plane {plane}")
            result[plane] = tomography(caches[plane], ranges[plane], scales[plane], p, plane, lib)
            assigned = table[f"phase_{plane}_assignment"].ne("actual_source_phase").any()
            if assigned:
                actual_angles = np.unique(np.round([
                    lib.ct_geometry(p, plane, float(value))[1]
                    for value in table[f"phase_{plane}_deg"]
                ], 8))
                result[plane]["projection_mode"] = "per_file_shared_horizontal_schedule"
                result[plane]["actual_observed_angles_deg"] = actual_angles
                result[plane]["assigned_angles_deg"] = result[plane]["angles_deg"].copy()
                result[plane]["real_view_count"] = len(actual_angles)
                result[plane]["assigned_view_count"] = len(result[plane]["angles_deg"])


        # Confronto delle sigma: entrambi i piani sono già in result.
        from pathlib import Path
        import matplotlib.pyplot as plt

        fit_records = [
            row
            for plane in ("x", "y")
            for row in result[plane].get("fit_diagnostics", [])
        ]

        if fit_records:
            sigma_table, sigma_summary, sigma_figure = (
                build_scattering_sigma_comparison(
                    result,
                    make_figure=True,
                )
            )

            # Il percorso viene dai parametri della CT:
            # non serve una variabile separata chiamata output_dir.
            sigma_output = Path(p["ct_output_dir"]).expanduser()
            sigma_output.mkdir(parents=True, exist_ok=True)

            sigma_table.to_csv(
                sigma_output / "ct_sigma_comparison.csv",
                index=False,
            )
            sigma_summary.to_csv(
                sigma_output / "ct_sigma_summary.csv",
                index=False,
            )

            if sigma_figure is not None:
                try:
                    sigma_figure.savefig(
                        sigma_output / "ct_sigma_comparison.png",
                        dpi=300,
                        bbox_inches="tight",
                    )
                finally:
                    plt.close(sigma_figure)

            result["ct_sigma_comparison"] = sigma_table
            result["ct_sigma_summary"] = sigma_summary


    result["view_diagnostics"] = pd.DataFrame([
        row for plane in ("x", "y") for row in result[plane]["deconvolution_diagnostics"]])
    result["lambda_history"] = pd.DataFrame([
        {**row, "plane": plane} for plane in ("x", "y") for row in result[plane]["lambda_history"]])
    result["fit_diagnostics"] = pd.DataFrame([
        row for plane in ("x", "y") for row in result[plane]["fit_diagnostics"]])
    # Confronto delle sigma utilizzando i valori
    # salvati nella ricostruzione appena completata.
    (
        sigma_comparison,
        sigma_summary,
        _,
    ) = build_scattering_sigma_comparison(
        result,
        make_figure=False,
    )

    result["scattering_sigma_comparison"] = (
        sigma_comparison
    )

    result["scattering_sigma_summary"] = (
        sigma_summary
    )
    result["warnings"] = [f"{plane}: {warning}" for plane in ("x", "y") for warning in result[plane]["warnings"]]
    result["warnings"].append(
        "Before/after uses the SAME selected population. Before means before Wiener, not before particle cuts.")
    result["warnings"].append(
        "Angular/elliptical selection can invalidate a full-population scattering kernel; validate cut sensitivity.")
    result["warnings"].append(
        "Profiles are processed per assigned view: no radial pooling, reflection averaging or np.repeat is used.")
    if (table["phase_y_assignment"] == "shared_horizontal_schedule_not_measured_rotation").any():
        result["warnings"].append(
            "Y views use each file's vertical profile with the horizontal phase schedule. "
            "If y was not physically rotated, these assigned angles are not independent measured orientations. "
            "Validity still requires assumptions such as an unchanged centered isotropic normalized Gaussian; "
            "cuts and scattering can violate them. This is not a general nonparametric y tomography measurement.")
    if p["scatterer_table"] and any(p.get(f"ct_transfer_{q}") is not None for q in ("x", "y")):
        result["warnings"].append("Custom transport configured, but scattering propagation still assumes drift after kicks.")
    out = Path(p.get("ct_output_dir", "CT_results")).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    result["output_dir"] = str(out)
    for key in (
        "diagnostics",
        "view_diagnostics",
        "lambda_history",
        "fit_diagnostics",
        "runs",
    ):
        result[key].to_csv(
            out / f"{key}.csv",
            index=False,
        )
    for plane in ("x", "y"):
        arrays = {key: value for key, value in result[plane].items() if isinstance(value, np.ndarray)}
        np.savez_compressed(out / f"{plane}_reconstruction.npz", **arrays)
    (out / "parameters_used.json").write_text(json.dumps(p, indent=2, default=str), encoding="utf-8")
    (out / "warnings.txt").write_text("\n".join(result["warnings"]), encoding="utf-8")
    summary = {plane: {
        "sigma_scattering_mm": result[plane]["sigma_scattering_mm"],
        "lambda_scattering": result[plane]["lambda_after"],
        "lambda_fit": result[plane]["lambda_fit"],
        "fit_branch_available": result[plane]["fit_branch_available"],
        "fit_branch_reason": result[plane]["fit_branch_reason"],
        "grid_refinement_relative_l2": result[plane]["grid_refinement_relative_l2"],
    } for plane in ("x", "y")}
    (out / "three_branch_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    notify(len(table), "Completed")
    return result

import re
import sys

HISTOGRAM_N_BINS = None   # set by configure_histogram_binning(parameters)


def configure_histogram_binning(constant_parameters):
    """
    Set the common number of histogram bins (module variable `HISTOGRAM_N_BINS`) from the parameters. It must be called before `make_auto_binning_from_dataframe_light`.

    Args:
        constant_parameters: Parameter dict containing the integer `histogram_n_bins` (>= 2).

    Returns:
        None. Raises KeyError if `histogram_n_bins` is missing and ValueError if it is not an integer >= 2; prints the chosen value.
    """
    global HISTOGRAM_N_BINS

    if "histogram_n_bins" not in constant_parameters:
        raise KeyError(
            "Manca 'histogram_n_bins' nei constant_parameters."
        )

    n_bins = constant_parameters["histogram_n_bins"]

    if (
        isinstance(n_bins, bool)
        or not isinstance(n_bins, int)
        or n_bins < 2
    ):
        raise ValueError(
            "'histogram_n_bins' deve essere "
            "un numero intero maggiore o uguale a 2."
        )

    HISTOGRAM_N_BINS = n_bins

    print(
        "[INFO] Numero comune di bin degli istogrammi: "
        f"{HISTOGRAM_N_BINS}"
    )



def load_data_light(filepath, column_names, nRows=None):
    """
    Light-analysis version of `load_data`: reads a whitespace-separated simulation output file (.23 or .23.gz) into a DataFrame, optionally only the first rows. It prints [DEBUG] lines with the path and the result.

    Args:
        filepath: Path of the file (.23 or .23.gz).
        column_names: Column names of the file, in file order.
        nRows: Number of rows to read; None reads all rows. Default: None.

    Returns:
        DataFrame, or None if the file cannot be read (the error is printed).
    """
    path = Path(filepath)

    print(f"\n[DEBUG] Percorso ricevuto: {filepath}")
    print(f"[DEBUG] Percorso assoluto: {path.resolve()}")
    print(f"[DEBUG] File esistente: {path.is_file()}")

    try:
        df = pd.read_csv(
            path,
            sep=r"\s+",
            header=None,
            names=column_names,
            nrows=nRows,
        )
        print(f"[DEBUG] File caricato: {df.shape}")
        return df

    except Exception as e:
        print(f"[DEBUG] Tipo di errore: {type(e).__name__}")
        print(f"[DEBUG] Dettaglio: {e!r}")
        return None



def make_auto_binning_from_dataframe_light(
    df,
    column,
    *,
    low_percentile=0.1,
    high_percentile=99.9,
    padding_fraction=0.10,
    fine_grid_size=2048,
):
    """
    Light-analysis version of `make_auto_binning_from_dataframe`: the number of bins is the common `HISTOGRAM_N_BINS` (set by `configure_histogram_binning`); the range is the robust percentile range plus padding, always widened to contain all finite data.

    Args:
        df: DataFrame of particle rows or variations.
        column: Name of the column to bin.
        low_percentile: Lower percentile of the robust range, in [0, 100). Default: 0.1.
        high_percentile: Upper percentile of the robust range, in (0, 100]. Default: 99.9.
        padding_fraction: Padding added on both sides, as a fraction of the robust width. Default: 0.1.
        fine_grid_size: Number of points of the fine grid (integer >= 2). Default: 2048.

    Returns:
        Dict with column, range, nbins, edges, centers, bin_width, finegrid, finedx, data_min, data_max and protocol. Raises RuntimeError if the binning was not configured.
    """
    if HISTOGRAM_N_BINS is None:
        raise RuntimeError(
            "Binning non configurato. Chiamare "
            "configure_histogram_binning(constant_parameters) "
            "prima dell'analisi."
        )

    if not (
        0.0 <= low_percentile
        < high_percentile
        <= 100.0
    ):
        raise ValueError(
            "Percentiles must satisfy "
            "0 <= low_percentile < high_percentile <= 100."
        )

    if (
        not np.isfinite(padding_fraction)
        or padding_fraction < 0.0
    ):
        raise ValueError(
            "padding_fraction must be finite and non-negative."
        )

    if (
        isinstance(fine_grid_size, bool)
        or not isinstance(fine_grid_size, (int, np.integer))
        or fine_grid_size < 2
    ):
        raise ValueError(
            "fine_grid_size must be an integer of at least 2."
        )

    data = get_clean_data(
        df,
        column,
    )

    if data.size == 0:
        raise ValueError(
            f"Column {column!r} contains no finite values."
        )

    data_min = float(np.min(data))
    data_max = float(np.max(data))

    robust_min, robust_max = np.percentile(
        data,
        [low_percentile, high_percentile],
    )

    robust_min = float(robust_min)
    robust_max = float(robust_max)
    robust_width = robust_max - robust_min

    if (
        not np.isfinite(robust_width)
        or robust_width <= 1.0e-14
    ):
        centre = float(np.mean(data))

        half_width = max(
            abs(centre) * 0.05,
            1.0e-6,
        )

        robust_min = centre - half_width
        robust_max = centre + half_width
        robust_width = robust_max - robust_min

    padding = max(
        float(padding_fraction) * robust_width,
        1.0e-9,
    )

    xmin = min(
        data_min,
        robust_min - padding,
    )

    xmax = max(
        data_max,
        robust_max + padding,
    )

    if not np.isfinite(xmin) or not np.isfinite(xmax):
        raise ValueError(
            f"Non-finite binning range for column {column!r}."
        )

    if xmax <= xmin:
        centre = 0.5 * (xmin + xmax)

        half_width = max(
            abs(centre) * 0.05,
            1.0e-6,
        )

        xmin = centre - half_width
        xmax = centre + half_width

    nbins = HISTOGRAM_N_BINS

    edges = np.linspace(
        xmin,
        xmax,
        nbins + 1,
        dtype=float,
    )

    centers = 0.5 * (
        edges[:-1] + edges[1:]
    )

    finegrid = np.linspace(
        xmin,
        xmax,
        fine_grid_size,
        dtype=float,
    )

    return {
        "column": column,
        "range": (
            float(xmin),
            float(xmax),
        ),
        "nbins": nbins,
        "edges": edges,
        "centers": centers,
        "bin_width": float(
            edges[1] - edges[0]
        ),
        "finegrid": finegrid,
        "finedx": float(
            finegrid[1] - finegrid[0]
        ),
        "data_min": data_min,
        "data_max": data_max,
        "protocol": (
            "fixed_nbins_dynamic_range"
        ),
    }



def histogram_from_df_light(
    df,
    column,
    binning=None,
    **binning_params,
):
    """
    Build the binning (if not supplied) and the histogram of one DataFrame column; the same data are used for range, histogram and every later fit.

    Light-analysis copy of `histogram_from_df` (same code as the complete version). It is renamed because it depends on functions whose light versions differ from the complete ones.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe_light`; built automatically if None. Default: None.
        **binning_params: See the function body; the default is shown below.

    Returns:
        Dict from `histogram_from_data` plus `data` and `binning`.
    """

    if binning is None:
        binning = make_auto_binning_from_dataframe_light(
            df,
            column,
            **binning_params,
        )

    data = get_clean_data(
        df,
        column,
    )

    result = histogram_from_data(
        data,
        binning,
    )

    result["data"] = data
    result["binning"] = binning

    return result


def gaussian_model_light(
    df,
    column,
    binning=None,
    n_points=2048,
    withbaseline=False,
):
    """
    Fit a Gaussian (optionally with a constant baseline) to the histogram of a column by least squares on the counts.

    Light-analysis copy of `gaussian_model` (same code as the complete version). It is renamed because it depends on functions whose light versions differ from the complete ones.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe_light`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.
        withbaseline: Include a constant baseline in the fit. Default: False.

    Returns:
        (x_fit, y_fit, n_events, mu, sigma, baseline).
    """

    if binning is None:
        binning = make_auto_binning_from_dataframe_light(
            df,
            column,
        )

    histogram = histogram_from_df_light(
        df=df,
        column=column,
        binning=binning,
    )

    data = histogram["data"]
    hist = histogram["hist"]
    edges = histogram["edges"]
    centers = histogram["centers"]
    bin_width = histogram["bin_width"]

    xfit = np.linspace(
        edges[0],
        edges[-1],
        int(n_points),
    )

    if data.size < 5 or np.sum(hist) <= 0:
        mu = float(
            np.mean(data)
        ) if data.size else 0.0

        sigma = max(
            float(
                np.std(
                    data,
                    ddof=1,
                )
            )
            if data.size > 1
            else 0.0,
            1.0e-6,
        )

        yfit = np.zeros_like(
            xfit
        )

        return (
            xfit,
            yfit,
            float(data.size),
            mu,
            sigma,
            0.0,
        )

    n0 = float(
        np.sum(hist)
    )

    mu0 = float(
        np.mean(data)
    )

    sigma0 = max(
        float(
            np.std(
                data,
                ddof=1,
            )
        ),
        1.0e-6,
    )

    baseline0 = (
        float(np.min(hist))
        if withbaseline
        else 0.0
    )

    if withbaseline:

        def model(
            x,
            n_events,
            mu,
            sigma,
            baseline,
        ):
            return gaussian_model_counts(
                x,
                n_events,
                mu,
                sigma,
                baseline,
                bin_width,
            )

        p0 = (
            n0,
            mu0,
            sigma0,
            baseline0,
        )

        lower_bounds = (
            0.0,
            float(edges[0]),
            1.0e-9,
            0.0,
        )

        upper_bounds = (
            np.inf,
            float(edges[-1]),
            np.inf,
            np.inf,
        )

    else:

        def model(
            x,
            n_events,
            mu,
            sigma,
        ):
            return gaussian_model_counts(
                x,
                n_events,
                mu,
                sigma,
                0.0,
                bin_width,
            )

        p0 = (
            n0,
            mu0,
            sigma0,
        )

        lower_bounds = (
            0.0,
            float(edges[0]),
            1.0e-9,
        )

        upper_bounds = (
            np.inf,
            float(edges[-1]),
            np.inf,
        )

    margin = max(
        1.0e-12,
        1.0e-9
        * (
            edges[-1] - edges[0]
        ),
    )

    p0 = list(p0)

    p0[1] = float(
        np.clip(
            p0[1],
            edges[0] + margin,
            edges[-1] - margin,
        )
    )

    p0[2] = max(
        float(p0[2]),
        1.0e-9,
    )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore",
                OptimizeWarning,
            )

            popt, _ = curve_fit(
                model,
                centers,
                hist,
                p0=p0,
                bounds=(
                    lower_bounds,
                    upper_bounds,
                ),
                maxfev=50000,
            )

    except (
        RuntimeError,
        ValueError,
    ):
        popt = p0

    if withbaseline:
        n_fit, mu_fit, sigma_fit, baseline_fit = (
            map(float, popt)
        )
    else:
        n_fit, mu_fit, sigma_fit = map(
            float,
            popt,
        )
        baseline_fit = 0.0

    sigma_fit = max(
        abs(sigma_fit),
        1.0e-9,
    )

    yfit = gaussian_model_counts(
        xfit,
        n_fit,
        mu_fit,
        sigma_fit,
        baseline_fit,
        bin_width,
    )

    return (
        xfit,
        yfit,
        n_fit,
        mu_fit,
        sigma_fit,
        baseline_fit,
    )


def gaussian_curve_light(
    df,
    column,
    binning=None,
    n_points=2048,
    withbaseline=False,
):
    """
    Public wrapper of `gaussian_model`.

    Light-analysis copy of `gaussian_curve` (same code as the complete version). It is renamed because it depends on functions whose light versions differ from the complete ones.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe_light`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.
        withbaseline: Include a constant baseline in the fit. Default: False.

    Returns:
        Same tuple as `gaussian_model_light`.
    """

    return gaussian_model_light(
        df=df,
        column=column,
        binning=binning,
        n_points=n_points,
        withbaseline=withbaseline,
    )


def langau_curve_light(
    df,
    column,
    x_scale_factor=1.0,
    binning=None,
    n_points=2048,
):
    """
    Fit a Landau-Gaussian convolution (Langau) to the histogram of a column; the fit works in a scaled coordinate and results are converted back to physical units.

    Light-analysis copy of `langau_curve` (same code as the complete version). It is renamed because it depends on functions whose light versions differ from the complete ones.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        x_scale_factor: See the function body; the default is shown below. Default: 1.0.
        binning: Binning dict from `make_auto_binning_from_dataframe_light`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.

    Returns:
        (x_fit, y_fit, amplitude, mpv, xi, sigma).
    """

    if x_scale_factor <= 0.0:
        raise ValueError(
            "x_scale_factor must be positive."
        )

    if binning is None:
        binning = make_auto_binning_from_dataframe_light(
            df,
            column,
        )

    histogram = histogram_from_df_light(
        df=df,
        column=column,
        binning=binning,
    )

    data = histogram["data"]
    hist = histogram["hist"]
    edges = histogram["edges"]
    centers = histogram["centers"]
    bin_width = histogram["bin_width"]

    xfit = np.linspace(
        edges[0],
        edges[-1],
        int(n_points),
    )

    if data.size < 10 or np.sum(hist) <= 0:
        mpv = float(
            np.median(data)
        ) if data.size else 0.0

        sigma = max(
            float(
                np.std(
                    data,
                    ddof=1,
                )
            )
            if data.size > 1
            else 0.0,
            1.0e-6,
        )

        xi = max(
            0.30 * sigma,
            1.0e-6,
        )

        return (
            xfit,
            np.zeros_like(xfit),
            float(data.size),
            mpv,
            xi,
            sigma,
        )

    nonzero_mask = hist > 0.0

    xhist_physical = centers[
        nonzero_mask
    ]

    yhist = hist[
        nonzero_mask
    ]

    if xhist_physical.size < 5:
        mpv = float(
            np.median(data)
        )

        sigma = max(
            float(
                np.std(
                    data,
                    ddof=1,
                )
            ),
            1.0e-6,
        )

        xi = max(
            0.30 * sigma,
            1.0e-6,
        )

        return (
            xfit,
            np.zeros_like(xfit),
            float(np.sum(hist)),
            mpv,
            xi,
            sigma,
        )

    # Everything below is represented in scaled coordinates.
    xhist = (
        xhist_physical
        / float(x_scale_factor)
    )

    bin_width_scaled = (
        float(bin_width)
        / float(x_scale_factor)
    )

    xmin = float(
        edges[0]
        / float(x_scale_factor)
    )

    xmax = float(
        edges[-1]
        / float(x_scale_factor)
    )

    a0 = float(
        np.sum(yhist)
    )

    mpv0 = float(
        np.median(data)
        / float(x_scale_factor)
    )

    std0 = max(
        float(
            np.std(
                data,
                ddof=1,
            )
        )
        / float(x_scale_factor),
        1.0e-6,
    )

    xi0 = max(
        0.30 * std0,
        1.0e-6,
    )

    sigma0 = max(
        0.20 * std0,
        1.0e-6,
    )

    # Prevent initial MPV from landing on/outside a finite bound.
    margin = max(
        1.0e-9,
        1.0e-9
        * abs(xmax - xmin),
    )

    mpv0 = float(
        np.clip(
            mpv0,
            xmin + margin,
            xmax - margin,
        )
    )

    def langau_model(
        x,
        amplitude,
        mpv,
        xi,
        sigma,
    ):
        xi = max(
            abs(float(xi)),
            1.0e-12,
        )

        sigma = max(
            abs(float(sigma)),
            1.0e-12,
        )

        return (
            amplitude
            * langauss.pdf(
                x,
                landau_x_mpv=mpv,
                landau_xi=xi,
                gauss_sigma=sigma,
            )
            * bin_width_scaled
        )

    lower_bounds = np.array(
        [
            0.0,
            xmin,
            1.0e-9,
            1.0e-9,
        ],
        dtype=float,
    )

    upper_bounds = np.array(
        [
            np.inf,
            xmax,
            np.inf,
            np.inf,
        ],
        dtype=float,
    )

    p0 = np.array(
        [
            a0,
            mpv0,
            xi0,
            sigma0,
        ],
        dtype=float,
    )

    # Guarantee that all starting values lie in their valid bounds.
    p0[0] = max(
        p0[0],
        1.0e-12,
    )

    p0[1] = float(
        np.clip(
            p0[1],
            xmin + margin,
            xmax - margin,
        )
    )

    p0[2] = max(
        p0[2],
        1.0e-9,
    )

    p0[3] = max(
        p0[3],
        1.0e-9,
    )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore",
                OptimizeWarning,
            )

            popt, _ = curve_fit(
                langau_model,
                xhist,
                yhist,
                p0=p0,
                bounds=(
                    lower_bounds,
                    upper_bounds,
                ),
                maxfev=50000,
            )

    except (
        RuntimeError,
        ValueError,
    ):
        # A controlled fallback is preferable to interrupting
        # the whole simulation due to a single unstable fit.
        popt = p0

    amplitude_scaled, mpv_scaled, xi_scaled, sigma_scaled = map(
        float,
        popt,
    )

    amplitude = amplitude_scaled

    mpv = (
        mpv_scaled
        * float(x_scale_factor)
    )

    xi = (
        xi_scaled
        * float(x_scale_factor)
    )

    sigma = (
        sigma_scaled
        * float(x_scale_factor)
    )

    xfit_scaled = (
        xfit
        / float(x_scale_factor)
    )

    yfit = langau_model(
        xfit_scaled,
        amplitude_scaled,
        mpv_scaled,
        xi_scaled,
        sigma_scaled,
    )

    return (
        xfit,
        yfit,
        amplitude,
        mpv,
        xi,
        sigma,
    )


def theta_model_light(
    df,
    column,
    binning=None,
    n_points=2048,
):
    """
    Fit the theta distribution with a core plus a Rutherford-like tail.

    Light-analysis copy of `theta_model` (same code as the complete version). It is renamed because it depends on functions whose light versions differ from the complete ones.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe_light`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.

    Returns:
        (x_fit, y_fit, theta_peak, amplitude, tail_amplitude, sigma, cut1, cut2).
    """

    if binning is None:
        binning = make_auto_binning_from_dataframe_light(
            df,
            column,
        )

    histogram = histogram_from_df_light(
        df=df,
        column=column,
        binning=binning,
    )

    data = histogram["data"]
    hist = histogram["hist"]
    edges = histogram["edges"]
    centers = histogram["centers"]

    xfit = np.linspace(
        edges[0],
        edges[-1],
        int(n_points),
    )

    if data.size < 5 or np.sum(hist) <= 0:
        sigma = max(
            float(
                np.std(
                    data,
                    ddof=1,
                )
            )
            if data.size > 1
            else 0.0,
            1.0e-6,
        )

        return (
            xfit,
            np.zeros_like(xfit),
            0.0,
            0.0,
            0.0,
            sigma,
            0.0,
            0.0,
        )

    peak_index = int(
        np.argmax(hist)
    )

    theta_peak = float(
        centers[peak_index]
    )

    if theta_peak <= 0.0:
        positive_centers = centers[
            centers > 0.0
        ]

        theta_peak = (
            float(positive_centers[0])
            if positive_centers.size
            else 1.0e-6
        )

    cut1 = 1.8 * theta_peak
    cut2 = 2.5 * theta_peak

    mask = hist > 0.0

    xhist = centers[mask]
    yhist = hist[mask].astype(float)

    if xhist.size < 5:
        sigma = max(
            float(
                np.std(
                    data,
                    ddof=1,
                )
            )
            if data.size > 1
            else theta_peak,
            1.0e-6,
        )

        return (
            xfit,
            np.zeros_like(xfit),
            theta_peak,
            float(np.max(hist)),
            0.0,
            sigma,
            cut1,
            cut2,
        )

    a0 = max(
        float(np.max(yhist)),
        1.0,
    )

    sigma0 = max(
        theta_peak,
        1.0e-6,
    )

    positive_x = xhist[
        xhist > 0.0
    ]

    if positive_x.size:
        xlast = float(
            positive_x[-1]
        )

        ylast = float(
            yhist[
                xhist > 0.0
            ][-1]
        )

        b0 = max(
            ylast
            * xlast**4,
            1.0e-12,
        )
    else:
        b0 = 1.0e-12

    def model(
        theta,
        amplitude,
        tail_amplitude,
        sigma,
    ):
        return mask_theta(
            theta,
            amplitude,
            tail_amplitude,
            sigma,
            cut1,
            cut2,
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore",
                OptimizeWarning,
            )

            popt, _ = curve_fit(
                model,
                xhist,
                yhist,
                p0=(
                    a0,
                    b0,
                    sigma0,
                ),
                bounds=(
                    (
                        0.0,
                        0.0,
                        1.0e-9,
                    ),
                    (
                        np.inf,
                        np.inf,
                        np.inf,
                    ),
                ),
                maxfev=100000,
            )

    except (
        RuntimeError,
        ValueError,
    ):
        popt = (
            a0,
            b0,
            sigma0,
        )

    amplitude, tail_amplitude, sigma = map(
        float,
        popt,
    )

    sigma = max(
        abs(sigma),
        1.0e-9,
    )

    yfit = mask_theta(
        xfit,
        amplitude,
        tail_amplitude,
        sigma,
        cut1,
        cut2,
    )

    return (
        xfit,
        yfit,
        theta_peak,
        amplitude,
        tail_amplitude,
        sigma,
        cut1,
        cut2,
    )


def fit_theta_light(
    df,
    column,
    binning=None,
    n_points=2048,
):
    """
    Public wrapper of `theta_model`.

    Light-analysis copy of `fit_theta` (same code as the complete version). It is renamed because it depends on functions whose light versions differ from the complete ones.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe_light`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.

    Returns:
        Same tuple as `theta_model_light`.
    """

    return theta_model_light(
        df=df,
        column=column,
        binning=binning,
        n_points=n_points,
    )


def triangular_symmetric_curve_light(
    df,
    column,
    binning=None,
    n_points=2048,
):
    """
    Fit a symmetric triangular model to the histogram of a column.

    Light-analysis copy of `triangular_symmetric_curve` (same code as the complete version). It is renamed because it depends on functions whose light versions differ from the complete ones.

    Args:
        df: DataFrame of particle rows (columns such as `x - coordinate`, `x_prime`, `y_prime`, `theta`, `delta energy`, `scoring_surface`).
        column: Name of the DataFrame column to use.
        binning: Binning dict from `make_auto_binning_from_dataframe_light`; built automatically if None. Default: None.
        n_points: Number of points of the returned fit curve. Default: 2048.

    Returns:
        (x_fit, y_fit, n_events, centre, half-width, sigma).
    """

    if binning is None:
        binning = make_auto_binning_from_dataframe_light(
            df,
            column,
        )

    histogram = histogram_from_df_light(
        df=df,
        column=column,
        binning=binning,
    )

    data = histogram["data"]
    hist = histogram["hist"]
    edges = histogram["edges"]
    centers = histogram["centers"]
    bin_width = histogram["bin_width"]

    xfit = np.linspace(
        edges[0],
        edges[-1],
        int(n_points),
    )

    if data.size < 10 or np.sum(hist) <= 0:
        mpv = float(
            np.median(data)
        ) if data.size else 0.0

        xi = max(
            0.5 * (
                edges[-1] - edges[0]
            ),
            bin_width,
            1.0e-6,
        )

        sigma = max(
            xi / np.sqrt(6.0),
            1.0e-6,
        )

        return (
            xfit,
            np.zeros_like(xfit),
            float(data.size),
            mpv,
            xi,
            sigma,
        )

    mask = hist > 0.0

    xhist = centers[mask]
    yhist = hist[mask].astype(float)

    peak_index = int(
        np.argmax(yhist)
    )

    a0 = max(
        float(yhist[peak_index]),
        1.0e-12,
    )

    mpv0 = float(
        xhist[peak_index]
    )

    xi0 = max(
        0.5
        * (
            float(xhist.max())
            - float(xhist.min())
        ),
        bin_width,
        1.0e-6,
    )

    def model(
        x,
        amplitude,
        mpv,
        xi,
    ):
        xi = max(
            abs(float(xi)),
            1.0e-12,
        )

        distance = np.abs(
            x - mpv
        )

        return np.where(
            distance <= xi,
            amplitude
            * (
                1.0
                - distance / xi
            ),
            0.0,
        )

    margin = max(
        1.0e-9,
        1.0e-9
        * (
            edges[-1] - edges[0]
        ),
    )

    mpv0 = float(
        np.clip(
            mpv0,
            edges[0] + margin,
            edges[-1] - margin,
        )
    )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore",
                OptimizeWarning,
            )

            popt, _ = curve_fit(
                model,
                xhist,
                yhist,
                p0=(
                    a0,
                    mpv0,
                    xi0,
                ),
                bounds=(
                    (
                        0.0,
                        edges[0],
                        1.0e-9,
                    ),
                    (
                        np.inf,
                        edges[-1],
                        np.inf,
                    ),
                ),
                maxfev=20000,
            )

    except (
        RuntimeError,
        ValueError,
    ):
        popt = (
            a0,
            mpv0,
            xi0,
        )

    amplitude, mpv, xi = map(
        float,
        popt,
    )

    sigma = max(
        xi / np.sqrt(6.0),
        1.0e-9,
    )

    yfit = model(
        xfit,
        amplitude,
        mpv,
        xi,
    )

    return (
        xfit,
        yfit,
        amplitude,
        mpv,
        xi,
        sigma,
    )


def energy_fit_function_for_surface_diff_light(z_position, positions_scoring, ripple_filters):
    """
    Same choice as `energy_fit_function_for_surface_diff`, used for the energy-loss variation between surfaces.

    Light-analysis copy of `energy_fit_function_for_surface_diff` (same code as the complete version). It is renamed because it depends on functions whose light versions differ from the complete ones.

    Args:
        z_position: Scoring-surface position (same units as `positions_scoring`).
        positions_scoring: Scoring-surface positions [cm], in beam order.
        ripple_filters: False/None for no ripple filters; True for ripple filters in the second contribution; an integer k >= 1 for ripple filters in contribution k.

    Returns:
        Fit function (callable).
    """
    contribution = ripple_contribution_from_flag(ripple_filters)
    if contribution is None:
        return langau_curve_light
    if _surface_index(z_position, positions_scoring) == contribution - 1:
        return triangular_symmetric_curve_light
    return langau_curve_light


def apply_dataset_cleaning_cut_light(
    df,
    cut_mode="ellipse",
    theta_percentile_min=None,
    theta_percentile_max=None,
    ellipse_peak_fraction=None,
    angle_percentile_min=None,
    angle_percentile_max=None
):
    """
    Light-analysis version of `apply_dataset_cleaning_cut`: applies exactly one cleaning cut. 'ellipse' = phase-space ellipses in x-x' and y-y' (`ellipse_cut`); 'theta' = percentile cut on theta; 'angle_percentile' = one common population cut between percentiles in x_prime and y_prime (the complete version has independent populations and energy percentiles).

    Args:
        df: DataFrame of particle rows.
        cut_mode: 'ellipse', 'theta' or 'angle_percentile'. Default: 'ellipse'.
        theta_percentile_min: Mode 'theta': lower percentile in [0, 100). Default: None.
        theta_percentile_max: Mode 'theta': upper percentile in (0, 100]. Default: None.
        ellipse_peak_fraction: Mode 'ellipse': peak-density fraction, 0 < value < 1. Default: None.
        angle_percentile_min: Mode 'angle_percentile': lower percentile in [0, 100). Default: None.
        angle_percentile_max: Mode 'angle_percentile': upper percentile in (0, 100]. Default: None.

    Returns:
        Filtered DataFrame (copy). Raises ValueError/KeyError if the parameters of the chosen mode are missing or invalid.
    """
    if df is None:
        raise ValueError(
            "Input dataframe cannot be None."
        )

    if df.empty:
        return df.copy()

    cut_mode = str(
        cut_mode
    ).strip().lower()

    if cut_mode == "ellipse":
        if ellipse_peak_fraction is None:
            raise ValueError(
                "ellipse_peak_fraction is required when "
                "cut_mode='ellipse'."
            )

        ellipse_peak_fraction = float(
            ellipse_peak_fraction
        )

        if (
            ellipse_peak_fraction <= 0.0
            or ellipse_peak_fraction >= 1.0
        ):
            raise ValueError(
                "ellipse_peak_fraction must satisfy "
                "0 < ellipse_peak_fraction < 1."
            )

        return ellipse_cut(
            df,
            pairs=[
                ("x - coordinate", "x_prime"),
                ("y - coordinate", "y_prime"),
            ],
            peak_fraction=ellipse_peak_fraction,
            robust=True,
        )

    if cut_mode == "theta":
        if "theta" not in df.columns:
            raise KeyError(
                "Column 'theta' is required when cut_mode='theta'."
            )

        if theta_percentile_min is None:
            raise ValueError(
                "theta_percentile_min is required when "
                "cut_mode='theta'."
            )

        if theta_percentile_max is None:
            raise ValueError(
                "theta_percentile_max is required when "
                "cut_mode='theta'."
            )

        theta_percentile_min = float(theta_percentile_min)
        theta_percentile_max = float(theta_percentile_max)

        if (
            theta_percentile_min < 0.0
            or theta_percentile_max > 100.0
            or theta_percentile_min >= theta_percentile_max
        ):
            raise ValueError(
                "Theta percentiles must satisfy "
                "0 <= min < max <= 100."
            )

        theta_values = pd.to_numeric(
            df["theta"],
            errors="coerce",
        ).to_numpy(
            dtype=float
        )

        finite_mask = np.isfinite(
            theta_values
        )

        if np.count_nonzero(finite_mask) == 0:
            return df.iloc[0:0].copy()

        theta_values_finite = theta_values[
            finite_mask
        ]

        theta_lower = float(
            np.percentile(
                theta_values_finite,
                theta_percentile_min,
            )
        )

        theta_upper = float(
            np.percentile(
                theta_values_finite,
                theta_percentile_max,
            )
        )

        keep_mask = (
            finite_mask
            & (theta_values >= theta_lower)
            & (theta_values <= theta_upper)
        )

        df_theta_cleaned = df.loc[
            keep_mask
        ].copy()

        print(
            f"Theta cut: "
            f"[{theta_percentile_min:.3f}%, "
            f"{theta_percentile_max:.3f}%] | "
            f"theta range: "
            f"[{theta_lower:.6g}, {theta_upper:.6g}] | "
            f"kept {len(df_theta_cleaned)}/{len(df)} rows."
        )
        return df_theta_cleaned

    if cut_mode == "angle_percentile":

        missing_columns = [
            column
            for column in ("x_prime", "y_prime")
            if column not in df.columns
        ]

        if missing_columns:
            raise KeyError(
                "Missing columns required when "
                "cut_mode='angle_percentile': "
                f"{missing_columns}."
            )

        if angle_percentile_min is None:
            raise ValueError(
                "angle_percentile_min is required when "
                "cut_mode='angle_percentile'."
            )

        if angle_percentile_max is None:
            raise ValueError(
                "angle_percentile_max is required when "
                "cut_mode='angle_percentile'."
            )

        angle_percentile_min = float(
            angle_percentile_min
        )

        angle_percentile_max = float(
            angle_percentile_max
        )

        if (
            not np.isfinite(angle_percentile_min)
            or not np.isfinite(angle_percentile_max)
            or not (
                0.0
                <= angle_percentile_min
                < angle_percentile_max
                <= 100.0
            )
        ):
            raise ValueError(
                "Angle percentiles must be finite and satisfy "
                "0 <= min < max <= 100."
            )

        xp_values = pd.to_numeric(
            df["x_prime"],
            errors="coerce",
        ).to_numpy(dtype=float)

        yp_values = pd.to_numeric(
            df["y_prime"],
            errors="coerce",
        ).to_numpy(dtype=float)

        finite_mask = (
            np.isfinite(xp_values)
            & np.isfinite(yp_values)
        )

        if not np.any(finite_mask):
            return df.iloc[0:0].copy()

        xp_lower, xp_upper = np.percentile(
            xp_values[finite_mask],
            [
                angle_percentile_min,
                angle_percentile_max,
            ],
        )

        yp_lower, yp_upper = np.percentile(
            yp_values[finite_mask],
            [
                angle_percentile_min,
                angle_percentile_max,
            ],
        )

        keep_mask = (
            finite_mask
            & (xp_values >= xp_lower)
            & (xp_values <= xp_upper)
            & (yp_values >= yp_lower)
            & (yp_values <= yp_upper)
        )

        df_angle_cleaned = df.loc[
            keep_mask
        ].copy()

        print(
            f"Angular percentile cut: "
            f"[{angle_percentile_min:.3f}%, "
            f"{angle_percentile_max:.3f}%] | "
            f"x_prime range: "
            f"[{xp_lower:.6g}, {xp_upper:.6g}] mrad | "
            f"y_prime range: "
            f"[{yp_lower:.6g}, {yp_upper:.6g}] mrad | "
            f"kept {len(df_angle_cleaned)}/{len(df)} rows."
        )

        return df_angle_cleaned

    raise ValueError(
        f"Unsupported cut_mode={cut_mode!r}. "
        "Use 'ellipse' or 'theta' or 'angle_percentile'."
    )



def _discover_outputs(
    case_dir,
    particle,
    *,
    file_classifier=None,
    overwrite_gz=False,
):
    """
    Find the FLUKA output files (.23 or .23.gz) of one case folder without decompressing them and classify each as vacuum/air with/without ripple filter. If both the .23 and the .23.gz exist, the .gz is used.

    Args:
        case_dir: Folder of one energy case.
        particle: 'proton' or 'carbon'.
        file_classifier: Optional function path -> (medium, has_ripple_filter) replacing the default classification by file name. Default: None.
        overwrite_gz: Kept for compatibility with the older batch code; not used. Default: False.

    Returns:
        Dict mapping `vacuum_no_rf`, `vacuum_rf`, `air_no_rf`, `air_rf` (only those found) to the real file Path. Raises NotADirectoryError, FileNotFoundError, or RuntimeError if two files get the same key.
    """
    case_dir = Path(case_dir)

    if not case_dir.is_dir():
        raise NotADirectoryError(
            f"Case directory does not exist: {case_dir}"
        )

    candidates = (
        sorted(case_dir.glob("*.23"))
        + sorted(case_dir.glob("*.23.gz"))
    )

    candidates = [
        path
        for path in candidates
        if path.is_file()
    ]

    if not candidates:
        raise FileNotFoundError(
            f"No .23/.23.gz files found in {case_dir}."
        )

    selected_files = {}

    for candidate in candidates:
        # Serve soltanto per identificare due versioni
        # dello stesso file. Non crea nulla su disco.
        logical_path = (
            candidate.with_suffix("")
            if candidate.suffix.lower() == ".gz"
            else candidate
        )

        # I .gz vengono elaborati dopo i .23:
        # quindi hanno la precedenza.
        selected_files[logical_path] = candidate

    output_map = {}

    for logical_path, actual_path in sorted(
        selected_files.items(),
        key=lambda item: item[0].name,
    ):
        if file_classifier is None:
            # Il classificatore predefinito riceve il nome
            # senza .gz, come nel precedente percorso.
            medium, has_rf = _classify_output_file(
                logical_path,
                particle,
            )
        else:
            # Un classificatore custom riceve il file reale.
            medium, has_rf = file_classifier(actual_path)

        key = f"{medium}_{'rf' if has_rf else 'no_rf'}"

        if key in output_map and output_map[key] != actual_path:
            raise RuntimeError(
                f"Multiple files classified as {key} in {case_dir}: "
                f"{output_map[key].name!r} and "
                f"{actual_path.name!r}."
            )

        # Restituisce il percorso del file realmente esistente,
        # incluso il suffisso .gz quando presente.
        output_map[key] = actual_path

        print(
            f"[INFO] Selected {key}: {actual_path.name}"
        )

    return output_map


def _parse_case_folder(folder_name):
    """
    Parse a case folder name such as p030mm or c270mm (case-insensitive) into particle type and range.

    Args:
        folder_name: Folder name.

    Returns:
        (particle, range_mm): 'proton' or 'carbon', and the range as float. Raises ValueError if the name does not match p***mm / c***mm.
    """
    match = re.fullmatch(
        r"([pcPC])(\d+(?:\.\d+)?)mm",
        folder_name.strip(),
    )

    if match is None:
        raise ValueError(
            f"Folder {folder_name!r} does not follow the expected "
            "p***mm or c***mm convention."
        )

    particle = "proton" if match.group(1).lower() == "p" else "carbon"
    return particle, float(match.group(2))


def _classify_input_file(input_path, particle):
    """
    Infer (medium, has_ripple_filter) from the name of a FLUKA input file: 'air' or 'vac' in the name gives the medium; protons never have ripple filters; carbon has them unless the name contains 'noRippFilters' (or similar).

    Args:
        input_path: Path of the .inp file.
        particle: 'proton' or 'carbon'.

    Returns:
        (medium, has_ripple_filter) with medium 'air' or 'vacuum'. Raises ValueError if the medium or particle is not recognised.
    """
    name = input_path.name.lower()

    if "air" in name:
        medium = "air"

    elif "vac" in name:
        medium = "vacuum"

    else:
        raise ValueError(
            f"Cannot determine medium from input filename: "
            f"{input_path.name}"
        )

    if particle == "proton":
        has_ripple_filter = False

    elif particle == "carbon":
        no_ripple_keywords = (
            "norippfilters",
            "noripplefilters",
            "no_ripple",
            "no-ripple",
        )

        has_no_ripple_keyword = any(
            keyword in name
            for keyword in no_ripple_keywords
        )

        has_ripple_filter = not has_no_ripple_keyword

    else:
        raise ValueError(
            f"Unsupported particle type: {particle!r}"
        )

    return medium, has_ripple_filter


def _find_input_files(case_dir, particle):
    """
    Find the .inp files of a case folder and index them by medium and ripple-filter status.

    Args:
        case_dir: Path of the case folder.
        particle: 'proton' or 'carbon'.

    Returns:
        Dict with keys `vacuum_no_rf`, `air_no_rf`, `vacuum_rf`, `air_rf` (only those present). Raises FileNotFoundError if there is no .inp, RuntimeError if two files get the same key.
    """
    input_files = sorted(case_dir.glob("*.inp"))

    if not input_files:
        raise FileNotFoundError(
            f"No .inp files found in {case_dir}."
        )

    input_map = {}

    for input_path in input_files:
        medium, has_ripple_filter = _classify_input_file(
            input_path,
            particle,
        )

        key = (
            f"{medium}_rf"
            if has_ripple_filter
            else f"{medium}_no_rf"
        )

        if key in input_map:
            raise RuntimeError(
                f"More than one .inp file classified as '{key}' "
                f"in {case_dir}: "
                f"{input_map[key].name} and {input_path.name}"
            )

        input_map[key] = input_path

    return input_map


def _classify_output_file(output_path, particle):
    """
    Infer (medium, has_ripple_filter) from the name of a FLUKA output file (same convention as for the input files).

    Args:
        output_path: Path of the output file (.23, with .gz removed).
        particle: 'proton' or 'carbon'.

    Returns:
        (medium, has_ripple_filter). Raises ValueError if the medium or particle is not recognised.
    """
    name = output_path.name.lower()

    if "air" in name:
        medium = "air"

    elif "vac" in name:
        medium = "vacuum"

    else:
        raise ValueError(
            f"Cannot determine medium from output filename: "
            f"{output_path.name}"
        )

    if particle == "proton":
        has_ripple_filter = False

    elif particle == "carbon":
        has_ripple_filter = (
            "norippfilters" not in name
            and "noripplefilters" not in name
            and "no_ripple" not in name
            and "no-ripple" not in name
        )

    else:
        raise ValueError(
            f"Unsupported particle type: {particle!r}"
        )

    return medium, has_ripple_filter


def _beam_parameters_from_input(
    input_path,
    particle,
):
    """
    Read the first numeric value of the BEAM card of a FLUKA .inp file and build the beam parameters of the case. The value is taken in GeV (GeV per nucleon for carbon), by absolute value, and converted to MeV.

    Args:
        input_path: Path of the FLUKA input file.
        particle: 'proton' or 'carbon' (carbon = 12C, Z=6, A=12).

    Returns:
        Dict with `rest_energy` [MeV], `kinetic_energy` [MeV, total per particle], `z`, `mass_number` and `energy_per_u_mev` (None for protons). Raises ValueError if no BEAM card or unsupported particle.
    """
    input_path = Path(input_path)

    particle = str(particle).strip().lower()

    beam_value_gev = None

    with input_path.open(
        "r",
        encoding="utf-8",
        errors="ignore",
    ) as handle:

        for raw_line in handle:
            line = raw_line.strip()

            if not line:
                continue

            if line.startswith("*"):
                continue

            tokens = line.split()

            if not tokens:
                continue

            if tokens[0].upper() != "BEAM":
                continue

            for token in tokens[1:]:
                try:
                    beam_value_gev = float(token)
                    break
                except ValueError:
                    continue

            if beam_value_gev is not None:
                break

    if beam_value_gev is None:
        raise ValueError(
            f"No numeric BEAM card found in {input_path}."
        )

    beam_energy_mev = abs(
        float(beam_value_gev)
    ) * 1000.0

    if particle == "proton":
        return {
            "rest_energy": 938.2720813,
            "kinetic_energy": beam_energy_mev,
            "z": 1.0,
            "mass_number": 1,
            "energy_per_u_mev": None,
        }

    if particle == "carbon":
        # All datasets under the CARBON root are 12C.
        z = 6
        a = 12

        return {
            "rest_energy": a * 931.49410242,
            "kinetic_energy": a * beam_energy_mev,
            "z": float(z),
            "mass_number": int(a),
            "energy_per_u_mev": beam_energy_mev,
        }

    raise ValueError(
        f"Unsupported particle type: {particle!r}."
    )


def _copy_base_parameters(base_parameters):
    """
    Shallow copy of the user parameter dict so the original is not modified.

    Args:
        base_parameters: Parameter dict common to all cases.

    Returns:
        New dict. Raises ValueError if the input is None.
    """
    if base_parameters is None:
        raise ValueError("base_parameters cannot be None.")
    return dict(base_parameters)


def _required_output_keys(particle):
    """
    List the analysis configurations required for a particle and the output-map keys they need: protons only without ripple filters, carbon with and without.

    Args:
        particle: 'proton' or 'carbon'.

    Returns:
        List of (configuration label, vacuum key, air key). Raises ValueError for an unsupported particle.
    """
    if particle == "proton":
        return [
            (
                "No ripple filter",
                "vacuum_no_rf",
                "air_no_rf",
            ),
        ]

    if particle == "carbon":
        return [
            (
                "No ripple filter",
                "vacuum_no_rf",
                "air_no_rf",
            ),
            (
                "With ripple filter",
                "vacuum_rf",
                "air_rf",
            ),
        ]

    raise ValueError(f"Unsupported particle type: {particle!r}")


def _prepare_parameters_for_case(base_parameters, particle, beam_parameters, ripple_filters):
    """
    Insert the case-specific beam settings into a copy of the base parameters.

    Args:
        base_parameters: Parameter dict common to all cases.
        particle: 'proton' or 'carbon'.
        beam_parameters: Dict from `_beam_parameters_from_input`.
        ripple_filters: True for the with-ripple-filter configuration.

    Returns:
        New parameter dict with `particle_type`, `rest_energy`, `kinetic_energy`, `z` and `ripple_filters` set.
    """
    params = _copy_base_parameters(base_parameters)
    params.update({
        "particle_type": particle,
        "rest_energy": float(beam_parameters["rest_energy"]),
        "kinetic_energy": float(beam_parameters["kinetic_energy"]),
        "z": float(beam_parameters["z"]),
        "ripple_filters": bool(ripple_filters),
    })
    return params


def _get_library(library_module=None):
    """
    Return the module that provides the analysis functions: the module passed by the caller, or this module itself.

    Args:
        library_module: Module to use; None means this module. Default: None.

    Returns:
        Module object.
    """
    return sys.modules[__name__] if library_module is None else library_module


def _sequential_particles_fast(frame, positions):
    """
    Keep only the particles that cross all the scoring surfaces in order: a particle is a run of N consecutive rows with the N surfaces in the order of `positions`. Adds a `particle_id` column.

    Args:
        frame: DataFrame with a `scoring_surface` column, in file order.
        positions: The N >= 1 distinct surface positions, in crossing order.

    Returns:
        Copy of the selected rows with `particle_id` (1, 2, ...). Raises ValueError if there is no surface, if the surfaces are not distinct or if no complete sequence is found.
    """
    pattern = np.asarray(positions, dtype=float)
    if len(pattern) < 1 or len(np.unique(pattern)) != len(pattern):
        raise ValueError("At least one scoring surface is required and the surfaces must be distinct.")
    values = frame["scoring_surface"].to_numpy(dtype=float)
    starts = np.flatnonzero(values == pattern[0])
    starts = starts[starts+len(pattern) <= len(values)]
    valid = np.ones(len(starts), dtype=bool)
    for offset, surface in enumerate(pattern):
        valid &= values[starts+offset] == surface
    starts = starts[valid]
    if not len(starts):
        raise ValueError(f"No complete sequence of the {len(pattern)} scoring surfaces survived.")
    indices = (starts[:, None]+np.arange(len(pattern))).ravel()
    selected = frame.iloc[indices].copy()
    selected["particle_id"] = np.repeat(np.arange(1, len(starts)+1), len(pattern))
    return selected


def _validate_parameters(p):
    """
    Check that the parameters of the table-only analysis are complete and valid: required keys present, at least one finite increasing scoring surface (names, sources and ripple-filter contribution are checked by `normalize_surface_setup`), positive finite tolerance, `nRows` None or a positive integer.

    Args:
        p: Parameter dict.

    Returns:
        List with the scoring-surface positions. Raises KeyError or ValueError.
    """
    required = ["column_names", "positions_scoring", "tolerance", "rest_energy",
                "kinetic_energy", "z", "X0", "K", "Z_A_water",
                "rest_energy_electron", "I", "j", "histogram_n_bins", "ripple_filters", "particle_type"]
    missing = [key for key in required if key not in p]
    if missing:
        raise KeyError(f"Missing table-only parameters: {missing}")
    setup = normalize_surface_setup(p)
    if not np.isfinite(float(p["tolerance"])) or float(p["tolerance"]) <= 0:
        raise ValueError("tolerance must be positive and finite.")
    nrows = p.get("nRows")
    if nrows is not None and (isinstance(nrows, bool) or not isinstance(nrows, (int, np.integer)) or nrows <= 0):
        raise ValueError("nRows must be a positive integer or None.")
    return list(setup["positions_cm"])


def _read_and_fit(file, label, p, indices, lib):
    """
    Read one dataset (vacuum or air) and compute, for the requested scoring surfaces, the values needed by the scatterers table: sigma of x' and y', sigma of theta, most probable energy loss and mean energy loss. Only particles crossing all four surfaces are used and the cleaning cut is applied per surface. It uses the `_light` versions of the library functions.

    Args:
        file: Path of the dataset (.23 or .23.gz).
        label: 'Vacuum' or 'Air', used in messages and in the variation calculation.
        p: Parameter dict of the case.
        indices: Indices (in `positions_scoring`) of the surfaces to evaluate.
        lib: Module providing the analysis functions (load_data_light, conversion, ...).

    Returns:
        Dict {surface index: (sigma_xp, sigma_yp, sigma_theta, mpv, mean_energy)}. Raises ValueError if the file cannot be loaded, a surface has no particles left or a result is not finite.
    """
    positions = list(p["positions_scoring"])
    frame = lib.load_data_light(file, column_names=p["column_names"], nRows=p.get("nRows"))
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"Cannot load {label} dataset: {file}")
    frame = lib.conversion(frame, E_0=float(p["rest_energy"])+float(p["kinetic_energy"]))
    frame = lib.assign_scoring_surface(frame, positions, float(p["tolerance"]))
    if "scoring position" in frame:
        frame.drop(columns=["scoring position"], inplace=True)
    filtered = _sequential_particles_fast(frame, positions)
    del frame
    # Include preceding surfaces for particle-paired differences after cleaning.
    needed = sorted({j for i in indices for j in (i-1, i) if j >= 0})
    selected_surfaces = []
    for index in needed:
        surface = filtered.loc[filtered["scoring_surface"] == positions[index]].copy()
        cleaned = lib.apply_dataset_cleaning_cut_light(
            surface, cut_mode=p.get("cleaning_cut_mode", "ellipse"),
            theta_percentile_min=p.get("theta_percentile_min", 0.0),
            theta_percentile_max=p.get("theta_percentile_max", 99.0),
            ellipse_peak_fraction=p.get("ellipse_peak_fraction", 0.1),
            angle_percentile_min=p.get("angle_percentile_min", 0.0),
            angle_percentile_max=p.get("angle_percentile_max", 99.0),
        )
        if cleaned.empty:
            raise ValueError(f"{label}: no cleaned particles at {positions[index]} cm")
        selected_surfaces.append(cleaned)
    masked = pd.concat(selected_surfaces, ignore_index=True)
    del selected_surfaces
    results = {}
    for index in indices:
        position = positions[index]
        variations = lib.calculate_variations(masked, position, label)[0]
        variation_surface = variations.loc[variations["scoring_surface"] == position].copy()
        if variation_surface.empty:
            raise ValueError(f"{label}: no paired cleaned variations at {position} cm")
        sigma_xp = float(lib.gaussian_curve_light(variation_surface, "delta_xp")[4])
        sigma_yp = float(lib.gaussian_curve_light(variation_surface, "delta_yp")[4])
        setup = normalize_surface_setup(p)
        fit = lib.energy_fit_function_for_surface_diff_light(
            position, positions, setup["ripple_contribution"] if setup["ripple_filters"] else False)
        binning = lib.make_auto_binning_from_dataframe_light(df=variations, column="delta_energy")
        kwargs = {"binning": binning}
        if fit is lib.langau_curve_light:
            kwargs["x_scale_factor"] = 1.0 if p["particle_type"] == "proton" else 0.05
        mpv = float(fit(variation_surface, "delta_energy", **kwargs)[3])
        sigma_theta = float(lib.fit_theta_light(variation_surface, "delta_theta")[5])
        # Preserve the current run_whole Bethe population and convention.
        # analyze_surface_filt calls calculate_variations on ONE surface;
        # consequently its delta_energy is the cumulative 'delta energy'.
        # Do not silently replace this with cleaned or inter-surface losses.
        mean_energy = float(
            lib.mean_energy_loss(
                variation_surface,
                "delta_energy",
            )
        )
        result = (sigma_xp, sigma_yp, sigma_theta, mpv, mean_energy)
        if not np.isfinite(result).all():
            raise ValueError(f"Non-finite fit/mean at {label}, surface {position}: {result}")
        results[index] = result
    return results


def run_whole_scatterers_only(file_vacuum, file_air, constant_parameters, *, library_module=None):
    """
    Table-only analysis of one case: from the vacuum and air files it returns only the scatterers table (angular contributions, energy contributions and equivalent thicknesses of every material between the scoring surfaces), without plots or the full run_whole pipeline.

    The number of scoring surfaces N (at least 1) is the length of `positions_scoring`; there are N contributions: the material before surface 1 and the material between consecutive surfaces. Each contribution is measured in the run given by `contribution_sources` ('vacuum' by default, or 'air') and is named by `contribution_names` (default 'Material before surface 1', 'Material between surface 1 and 2', ...).

    Args:
        file_vacuum: Path of the vacuum-run dataset (may be None if no contribution has source 'vacuum').
        file_air: Path of the air-run dataset (may be None if no contribution has source 'air').
        constant_parameters: Parameter dict (see `_validate_parameters`); it is copied, not modified.
        library_module: Module providing the analysis functions; None means this module. Default: None.

    Returns:
        Dict {`export_table_scatterers`: DataFrame with the 11 columns of `TABLE_COLUMNS` and N rows, in beam order}.
    """
    lib = _get_library(library_module)
    p = copy.deepcopy(constant_parameters)
    _validate_parameters(p)
    setup = normalize_surface_setup(p)
    lib.configure_histogram_binning(p)
    particle = str(p["particle_type"]).strip().lower()
    if particle in ("proton", "protons"):
        p["particle_type"] = "proton"
    elif particle in ("carbon", "carbon ion", "carbon ions", "12c", "c12"):
        p["particle_type"] = "carbon"
    else:
        raise ValueError(f"Unsupported particle_type: {particle!r}")
    fits = {}
    for source, path, label in (("vacuum", file_vacuum, "Vacuum"), ("air", file_air, "Air")):
        indices = indices_by_source(setup, source)
        if not indices:
            continue
        if path is None or str(path) == "":
            names = [setup["names"][k] for k in indices]
            raise ValueError(f"The file of the {source} run is required: {names} are measured in the {source} run.")
        fits.update(_read_and_fit(path, label, p, tuple(indices), lib))
    kinetic, rest = float(p["kinetic_energy"]), float(p["rest_energy"])
    if not np.isfinite([kinetic, rest]).all() or kinetic <= 0 or rest <= 0:
        raise ValueError("Positive finite kinetic and rest energies required.")
    pc = np.sqrt(kinetic**2+2*kinetic*rest)
    beta = pc/(rest+kinetic)
    gamma = 1/np.sqrt(1-beta**2)
    rows = []
    for k in range(setup["n_surfaces"]):
        name = setup["names"][k]
        xp, yp, theta, mpv, mean = fits[k]
        wet = lib.calc_equivalent_x(
            xp, yp, theta, pc, beta, float(p["z"]), float(p["X0"]), mpv,
            float(p["K"]), float(p["Z_A_water"]), float(p["rest_energy_electron"]),
            float(p["I"]), float(p["j"]), gamma, mean_delta_energy=mean,
        )
        if len(wet) != 5 or not np.isfinite(wet).all():
            raise ValueError(f"Invalid equivalent thicknesses for {name}: {wet}")
        rows.append([name, xp, yp, theta, mpv, mean, *wet])
    return {"export_table_scatterers": pd.DataFrame(rows, columns=TABLE_COLUMNS)}


def run_whole_all_energies(
    root_dir, base_parameters, *, continue_on_error=True, overwrite_gz=False,
    file_classifier=None, run_single_case=None, progress_callback=None,
    library_module=None,
):
    """
    Table-only batch over all energy cases (PROTON/p***mm and CARBON/c***mm folders): for each case and configuration it reads the FLUKA input and the vacuum/air outputs, runs `run_whole_scatterers_only` and concatenates the scatterers tables. It reads the original FLUKA datasets and writes no files or figures.

    Args:
        root_dir: Folder containing PROTON and CARBON, each with the case folders (one .inp and the .23/.23.gz files per case).
        base_parameters: Parameters common to all cases (do not set rest_energy, kinetic_energy, z, particle_type, ripple_filters: they are set per case). The optional key `only` restricts the batch to one case folder name.
        continue_on_error: If True, record the failure and go on with the other cases; if False, raise at the first error. Default: True.
        overwrite_gz: Kept for compatibility; not used. Default: False.
        file_classifier: Optional function path -> (medium, has_ripple_filter) for the output files. Default: None.
        run_single_case: Optional replacement of `run_whole_scatterers_only`, called as (vacuum_file, air_file, params) and returning a dict with `export_table_scatterers` (useful for tests). Default: None.
        progress_callback: Optional function called with a dict (current, total, status, case metadata). Default: None.
        library_module: Module providing the helpers; None means this module. Default: None.

    Returns:
        Dict with `all_scatterer_table` (long table, with Particle, Configuration, Range [mm], Kinetic energy total [MeV], Input energy [MeV/u], Case folder, Input file, Vacuum file, Air file), `cases_table`, `errors`, empty `contribution_plots` and `wet_plots`, `planned_configurations` and `successful_configurations`.
    """
    lib = _get_library(library_module)
    required = ("_parse_case_folder", "_find_input_files", "_discover_outputs",
                "_required_output_keys", "_beam_parameters_from_input", "_prepare_parameters_for_case")
    missing = [key for key in required if not callable(getattr(lib, key, None))]
    if missing:
        raise AttributeError(f"Base library lacks expected helpers: {missing}")
    root = Path(root_dir).expanduser().resolve()

    print(
        f"\n[START] Ricerca delle tabelle in:\n{root}",
        flush=True,
    )
    if not root.is_dir():
        raise NotADirectoryError(root)
    pbase = copy.deepcopy(base_parameters)
    n_expected_rows = normalize_surface_setup(pbase)["n_surfaces"]
    only = pbase.get("only")
    if only is not None and (not isinstance(only, str) or not only.strip() or any(c in only for c in ("/", "\\")) or only.strip() in (".", "..")):
        raise ValueError("only must be one case folder name, or None.")
    def selection_key(name):
        value = name.strip().casefold()
        return value[:-2] if value.endswith("mm") else value
    selected, cases, errors, tables = [], [], [], []
    def error(stage, exc, **metadata):
        errors.append({**metadata, "stage": stage, "error": repr(exc)})
        LOG.error("%s | %s | %s", stage, metadata, exc)
        if not continue_on_error:
            raise exc
    for expected, folder in (("proton", root/"PROTON"), ("carbon", root/"CARBON")):
        if not folder.is_dir():
            if only is None:
                error("discovery", FileNotFoundError(str(folder)), particle=expected)
            continue
        for case in sorted(folder.iterdir()):
            if not case.is_dir() or (only is not None and selection_key(case.name) != selection_key(only)):
                continue
            try:
                particle, range_mm = lib._parse_case_folder(case.name)
            except ValueError:
                continue
            if particle != expected:
                error("discovery", ValueError("Particle prefix disagrees with parent folder"), case_folder=case.name)
                continue
            selected.append((particle, range_mm, case))
    if not selected:
        raise FileNotFoundError(f"No matching p***mm/c***mm cases found under {root}; only={only!r}")
    total = sum(len(tuple(lib._required_output_keys(p))) for p, _, _ in selected)
    completed = 0
    def notify(status, **metadata):
        if progress_callback is not None:
            try:
                progress_callback({"current": completed, "total": total, "status": status, **metadata})
            except Exception:
                LOG.warning("Progress callback failed", exc_info=True)
    notify("Starting")
    for particle, range_mm, case in selected:
        case_info = {"case_folder": case.name, "particle": particle, "range_mm": range_mm}
        try:
            inputs = lib._find_input_files(case, particle)
            outputs = lib._discover_outputs(case, particle, file_classifier=file_classifier, overwrite_gz=overwrite_gz)
        except Exception as exc:
            error("input discovery", exc, **case_info)
            continue
        for configuration, vacuum_key, air_key in lib._required_output_keys(particle):
            info = {**case_info, "configuration": configuration}
            notify("Running", **info)
            try:
                input_key = "vacuum_rf" if configuration == "With ripple filter" else "vacuum_no_rf"
                absent = [key for key in (vacuum_key, air_key) if key not in outputs]
                if input_key not in inputs or absent:
                    raise FileNotFoundError(f"Missing input {input_key!r} or outputs {absent}")
                beam = lib._beam_parameters_from_input(inputs[input_key], particle)
                p = lib._prepare_parameters_for_case(copy.deepcopy(pbase), particle=particle,
                         beam_parameters=beam, ripple_filters=configuration == "With ripple filter")
                p["save_plots"] = False
                if run_single_case is None:
                    result = run_whole_scatterers_only(outputs[vacuum_key], outputs[air_key], p, library_module=lib)
                else:
                    result = run_single_case(outputs[vacuum_key], outputs[air_key], p)
                table = result["export_table_scatterers"].copy()
                if list(table.columns) != TABLE_COLUMNS or len(table) != n_expected_rows:
                    raise ValueError(f"Single-case output must have {n_expected_rows} rows (one per scoring surface) and eleven columns.")
                if not np.isfinite(table.iloc[:, 1:].to_numpy(dtype=float)).all():
                    raise ValueError("Non-finite single-case results")
                table["Particle"] = "Protons" if particle == "proton" else "Carbon ions"
                table["Configuration"] = configuration
                table["Range [mm]"] = float(range_mm)
                table["Kinetic energy total [MeV]"] = float(beam["kinetic_energy"])
                table["Input energy [MeV/u]"] = beam.get("energy_per_u_mev")
                table["Case folder"] = case.name
                table["Input file"] = inputs[input_key].name
                table["Vacuum file"] = outputs[vacuum_key].name
                table["Air file"] = outputs[air_key].name
                tables.append(table)
                cases.append({**info, "status": "completed"})
            except Exception as exc:
                error("table analysis", exc, **info)
                cases.append({**info, "status": "failed"})
            finally:
                completed += 1
            notify("Completed configuration", **info)
    print(
        f"\n[MERGE] Concatenazione di "
        f"{len(tables)} tabelle...",
        flush=True,
    )
    combined = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=TABLE_COLUMNS)
    notify("Finished")
    return {
        "all_scatterer_table": combined,
        "cases_table": pd.DataFrame(cases),
        "errors": pd.DataFrame(errors, columns=["case_folder", "particle", "range_mm", "configuration", "stage", "error"]),
        "contribution_plots": {}, "wet_plots": {},
        "planned_configurations": total, "successful_configurations": len(tables),
    }