"""Streamlit interface for the MATCHED-BEAM analysis (single simulation file, optics reconstruction).

Run it with:  python -m streamlit run streamlit_main_simulations.py

Layout
  * Sidebar (inputs): beam preset (species and energy level), input file, cleaning cut, numeric
    parameters (energies, beam size, source Twiss parameters, z0, charge) and scoring-surface
    positions, then the "Run analysis" button. Every input is explained by a comment just above it.
  * Tabs: Scatterers (which components are present and the editable scatterer table), Run (input
    check and execution), Results (prints, tracebacks and results of
    `MyLib.run_whole_simulations`), Export (result tables as CSV).

Logic lives elsewhere: `StreamlitLib.py` (defaults, validation,
`run_analysis`) and `MyLib.py` (all the scientific code).
"""

# cd /Users/ludovicaberetta/Desktop/TESI_M/codici/FINALE 
# python -m streamlit run streamlit_main_simulations.py  

from __future__ import annotations

import copy
import numpy as np
import pandas as pd
import streamlit as st

from lib import MyLib
from lib.StreamlitLib import (
    get_default_parameters_simulations,
    run_analysis_simulations,
    surface_settings_widgets,
    validate_inputs_simulations,
)

st.set_page_config(page_title="Beam analysis", layout="wide")

PARTICLES = ["carbon ion", "proton"]
ENERGY_LEVELS = ["minimum", "maximum"]
COMPONENTS = ["vacuum_window", "nozzle", "air", "ripple_filters"]
SCATTERER_COLUMNS = [
    "component", "name", "kind", "z_mm", "z_start_mm", "z_end_mm",
    "sigma_xp", "sigma_yp",
]


def _reset_configuration(particle_type, energy_level):
    """
    Reset the whole page state to the defaults of a beam preset.

    Args:
        particle_type: 'proton' or 'carbon ion'.
        energy_level: 'minimum' or 'maximum' calibrated preset.

    Effect: stores the new parameters and scatterer table in `st.session_state`, clears the previous
    run output and increments the configuration revision (which gives fresh widget keys).
    """
    # Requires the corrected adapter accepting both particle and energy level.
    new_params = get_default_parameters_simulations(
        particle_type,
        energy_level,
        library_module=MyLib,
    )
    revision = int(st.session_state.get("sim_configuration_revision", 0)) + 1
    st.session_state.params = new_params
    st.session_state.particle_type = particle_type
    st.session_state.run_output = None
    st.session_state.sim_configuration_revision = revision
    # Keep the editor input fixed; widget edits are applied to this base.
    st.session_state.sim_scatterer_editor_base = copy.deepcopy(
        new_params["scatterer_table"]
    )
    st.session_state.sim_preset_kinetic_energy = float(new_params["kinetic_energy"])


def _view_index(payload, label, key):
    """
    Show the surface selector of one result plot and return the chosen index.

    Args:
        payload: Dict returned by the library for the plot; its `options` list holds (label, frame) pairs.
        label: Label of the slider.
        key: Streamlit widget key (must be unique on the page).

    Returns:
        Index of the selected scoring surface, or None if the plot has no surfaces. With a single
        surface no slider is shown and 0 is returned.
    """
    options = payload.get("options", [])
    labels = [str(item[0]) for item in options]
    if not labels:
        st.info("No scoring surfaces available for this plot.")
        return None
    if len(labels) == 1:
        idx = 0
    else:
        # INPUT: Generic surface selector shared by all result plots: index of the scoring surface
        #        to display (shown only if there is more than one).
        idx = st.slider(label, min_value=0, max_value=len(labels)-1,
                        value=0, key=key)
    st.caption(f"Surface selected: {labels[idx]}")
    return idx


existing = st.session_state.get("params")
needs_initialization = (
    not isinstance(existing, dict)
    or existing.get("particle_type") not in PARTICLES
    or existing.get("energy_level") not in ENERGY_LEVELS
    or existing.get("scatterer_table") is None
)
if needs_initialization:
    particle = st.session_state.get("particle_type", "carbon ion")
    if particle not in PARTICLES:
        particle = "carbon ion"
    try:
        _reset_configuration(particle, "maximum")
    except Exception as exc:
        st.error(f"Cannot initialize the beam preset: {exc}")
        st.info("Use the corrected StreamlitLib.py adapter supplied with get_default_parameters(particle_type, energy_level, library_module=...).")
        st.exception(exc)
        st.stop()
    if isinstance(existing, dict):
        st.warning("The previous configuration lacked valid preset metadata. It has been reset to the maximum-energy preset; review the parameters before running.")

params = st.session_state.params
if "run_output" not in st.session_state:
    st.session_state.run_output = None
if "sim_configuration_revision" not in st.session_state:
    st.session_state.sim_configuration_revision = 0
if "sim_scatterer_editor_base" not in st.session_state:
    st.session_state.sim_scatterer_editor_base = copy.deepcopy(params["scatterer_table"])
if "sim_preset_kinetic_energy" not in st.session_state:
    preset = MyLib.get_beam_preset(params["particle_type"], params["energy_level"])
    st.session_state.sim_preset_kinetic_energy = float(preset["kinetic_energy"])

revision = st.session_state.sim_configuration_revision
prefix = f"sim_config_{revision}_"

st.title(f"{params['particle_type'].capitalize()} beam analysis")
st.caption("Streamlit interface to visualize and run datasets.")

with st.sidebar:
    st.header("Beam preset")
    # INPUT: Beam species of the preset. Changing it (or the energy preset) reloads ALL defaults and
    #        clears previous results.
    selected_particle = st.selectbox(
        "Particle", PARTICLES,
        index=PARTICLES.index(params["particle_type"]),
        key="sim_particle_selector",
    )
    # INPUT: Calibrated energy preset: 'minimum' or 'maximum' energy of the beam.
    selected_level = st.selectbox(
        "Energy preset", ENERGY_LEVELS,
        index=ENERGY_LEVELS.index(params["energy_level"]),
        key="sim_energy_selector",
    )
    changed = (selected_particle, selected_level) != (
        params["particle_type"], params["energy_level"]
    )
    # INPUT: Button: reset every editable parameter and the scatterer table to the selected preset
    #        and clear the results.
    reload_defaults = st.button(
        "Reload selected preset defaults", key="sim_reload_preset",
        use_container_width=True,
    )
    st.caption("Changing preset or reloading defaults resets all editable parameters and clears previous results. Ordinary interactions keep your table edits.")
    if changed or reload_defaults:
        try:
            _reset_configuration(selected_particle, selected_level)
        except Exception as exc:
            st.error(f"Cannot load the selected preset: {exc}")
            st.exception(exc)
            st.stop()
        st.rerun()
    if params.get("beam_preset_case"):
        st.caption(f"Preset case: {params['beam_preset_case']}")
    st.caption(f"Preset kinetic energy: {st.session_state.sim_preset_kinetic_energy:.8g} MeV per nucleon")

    st.header("Input file")
    # INPUT: Path of the simulation output file (matched-beam run, all scoring surfaces in one
    #        file).
    file = st.text_input("File", value="", placeholder="Insert the path to the input file", key="sim_input_file")

    st.header("General parameters")
    # INPUT: Tick if the ripple filters are in the beam line.
    params["ripple_filters"] = st.checkbox(
        "Use ripple filters", value=bool(params.get("ripple_filters", False)),
        key=prefix+"ripple_filters",
    )
    cut_options = ["ellipse", "theta", "angle_percentile"]
    current_cut = params.get("cleaning_cut_mode", "ellipse")
    if current_cut not in cut_options:
        current_cut = "ellipse"
    # INPUT: Particle selection: 'ellipse' = phase-space ellipse cut; 'theta' = percentile cut on
    #        theta; 'angle_percentile' = independent percentile cuts on x', y', theta and energy
    #        loss.
    params["cleaning_cut_mode"] = st.selectbox(
        "Cleaning cut mode", cut_options, index=cut_options.index(current_cut),
        key=prefix+"cleaning_cut_mode",
    )
    if params["cleaning_cut_mode"] == "ellipse":
        # INPUT: Mode 'ellipse': fraction of the peak density that defines the cut ellipse
        #        (0.00001-0.99999).
        params["ellipse_peak_fraction"] = st.number_input(
            "Ellipse cut fraction", value=float(params.get("ellipse_peak_fraction", .001)),
            min_value=.00001, max_value=.99999, step=.0001, format="%.5f",
            key=prefix+"ellipse_peak_fraction",
        )
    else:
        stem = "theta" if params["cleaning_cut_mode"] == "theta" else "angle"
        for suffix, default in (("min", 0.), ("max", 99.)):
            name = f"{stem}_percentile_{suffix}"
            # INPUT: Modes 'theta' and 'angle_percentile': lower/upper percentile (0-100) kept for
            #        theta or for the angular variables.
            params[name] = st.number_input(
                f"{stem.capitalize()} percentile {suffix}",
                value=float(params.get(name, default)), min_value=0., max_value=100.,
                step=.1, key=prefix+name,
            )

    # INPUT: Numeric parameters, in the order listed here: tolerance [cm] to assign rows to a
    #        scoring surface; rest energy [MeV]; kinetic energy (the label says MeV per nucleon, but
    #        `get_default_parameters` says total MeV per particle: check which one the library
    #        expects); initial beam FWHM in x and y [mm]; source Twiss parameters alpha, beta [m]
    #        and emittance [mm mrad] in x and y, defined at `twiss_reference_z_mm`; z0 = source
    #        plane position [mm]; z = charge number.
    fields = [
        ("tolerance", "Tolerance [cm]", .1, None),
        ("rest_energy", "Rest energy [MeV]", 100., None),
        ("kinetic_energy", "Kinetic energy [MeV per nucleon]", 100., None),
        ("FWHM_0_x", "FWHM_0_x [mm]", .5, None),
        ("FWHM_0_y", "FWHM_0_y [mm]", .5, None),
        ("twiss_alpha_x", "twiss_alpha_x", .1, "%.4f"),
        ("twiss_alpha_y", "twiss_alpha_y", .1, "%.4f"),
        ("twiss_beta_x", "twiss_beta_x", .1, "%.4f"),
        ("twiss_beta_y", "twiss_beta_y", .1, "%.4f"),
        ("twiss_emittance_x", "twiss_emittance_x", .1, "%.4f"),
        ("twiss_emittance_y", "twiss_emittance_y", .1, "%.4f"),
        ("z0", "z0 [mm]", 10., None),
        ("z", "z", 1., None),
    ]
    for name, label, step, fmt in fields:
        kwargs = {"format": fmt} if fmt else {}
        # INPUT: One number input per entry of `fields` above; the value is stored in the parameter
        #        with the same name.
        params[name] = st.number_input(
            label, value=float(params[name]), step=step, key=prefix+name, **kwargs,
        )
    if not np.isclose(
        params["kinetic_energy"], st.session_state.sim_preset_kinetic_energy,
        rtol=1e-10, atol=1e-9,
    ):
        st.warning("Kinetic energy differs from the selected preset. Scatterer coefficients have NOT been recalculated or interpolated; check their applicability.")

    st.header("Scoring surfaces and contributions")
    # INPUT: Number of scoring surfaces (at least 1), their positions [cm] in beam order (they must match
    #        the surfaces present in the file) and an optional name for each contribution (the material
    #        before surface 1 and the material between consecutive surfaces; default "Material before
    #        surface 1", "Material between surface 1 and 2", ...). The widgets are drawn by
    #        `StreamlitLib.surface_settings_widgets`; here the run of each contribution is not needed
    #        because the simulation is a single file.
    surface_settings_widgets(st, params, key_prefix=prefix, with_sources=False, with_air_lengths=False)
    scoring_input_error = None  # the surface settings are checked by `validate_inputs_simulations`
    st.header("Execution")
    # INPUT: Button that validates the inputs and launches `run_whole_simulations`.
    run_button = st.button("Run analysis", type="primary", use_container_width=True)

scatterers_tab, run_tab, results_tab, export_tab = st.tabs(
    ["Scatterers", "Run", "Results", "Export"]
)
scatterer_table_is_valid = False
scatterer_table_error = None

with scatterers_tab:
    st.subheader("Scatterer configuration")
    st.write("Select the materials present in the simulation and edit their geometry or angular-scattering contribution directly in the table.")
    st.caption(f"Loaded preset: {params['particle_type']} / {params['energy_level']}")
    st.info("Units: point and distributed_total use sigma_xp/sigma_yp in mrad. distributed_rate uses sigma_xp/sigma_yp in mrad/sqrt(mm).")
    # INPUT: Scatterer components actually present in the simulated geometry (vacuum_window, nozzle,
    #        air, ripple_filters). Only the selected ones are modelled; ripple filters also need
    #        their own row in the table.
    params["selected_scatterers"] = st.multiselect(
        "Scatterers present in this simulation", options=COMPONENTS,
        default=params.get("selected_scatterers", ["vacuum_window", "nozzle", "air"]),
        help="Select only components present in the simulated geometry. Ripple filters require their own table row.",
        key=prefix+"selected_scatterers",
    )
    st.markdown("### Editable scatterer table")
    # Never feed the edited output back as a changing editor input.
    scatterer_table = pd.DataFrame(
        copy.deepcopy(st.session_state.sim_scatterer_editor_base),
        columns=SCATTERER_COLUMNS,
    )
    # INPUT: Editable scatterer table. kind = 'point' or 'distributed_total': sigma_xp / sigma_yp
    #        are angular sigmas in mrad; 'distributed_rate': mrad/sqrt(mm). z_mm = position of a
    #        point scatterer; z_start_mm / z_end_mm = extent of a distributed one.
    edited_scatterer_table = st.data_editor(
        scatterer_table, num_rows="dynamic", use_container_width=True,
        hide_index=True, key=prefix+"scatterer_table_editor",
        column_config={
            "component": st.column_config.SelectboxColumn("component", options=COMPONENTS, required=True),
            "name": st.column_config.TextColumn("name", required=True),
            "kind": st.column_config.SelectboxColumn("kind", options=["point", "distributed_total", "distributed_rate"], required=True),
            "z_mm": st.column_config.NumberColumn("z [mm]", format="%.4f"),
            "z_start_mm": st.column_config.NumberColumn("z start [mm]", format="%.4f"),
            "z_end_mm": st.column_config.NumberColumn("z end [mm]", format="%.4f"),
            "sigma_xp": st.column_config.NumberColumn("sigma x'", format="%.8g"),
            "sigma_yp": st.column_config.NumberColumn("sigma y'", format="%.8g"),
        },
    )
    params["scatterer_table"] = edited_scatterer_table.to_dict(orient="records")
    try:
        validated = MyLib.validate_scatterer_table(edited_scatterer_table)
        scatterer_table_is_valid = True
        st.success("Scatterer table is valid.")
        st.dataframe(validated, use_container_width=True, hide_index=True)
    except ValueError as exc:
        scatterer_table_error = str(exc)
        st.error(f"Scatterer table error: {scatterer_table_error}")
    st.markdown("### Current selected scenario")
    st.code(MyLib.scatterer_scenario_label(params["selected_scatterers"]))
    st.caption("The selected components and edited table are passed to the library when Run analysis is pressed.")

st.session_state.params = params

with run_tab:
    st.subheader("Run")
    errors = validate_inputs_simulations(file, params)
    if scoring_input_error is not None:
        errors.append(scoring_input_error)
    if not scatterer_table_is_valid:
        errors.append(scatterer_table_error or "Scatterer table is invalid.")
    if errors:
        for error in errors:
            st.error(error)
    else:
        st.success("The configuration is valid.")
    if run_button and not errors:
        with st.spinner("Pipeline executing..."):
            st.session_state.run_output = run_analysis_simulations(
                file, copy.deepcopy(params), MyLib,
            )
        if st.session_state.run_output["success"]:
            st.success(f"Completed the analysis in {st.session_state.run_output['elapsed_seconds']:.2f} s")
        else:
            st.error("Analysis completed with error.")

with results_tab:
    st.subheader("Results")
    run_output = st.session_state.run_output
    if not run_output:
        st.info("Please run the analysis.")
    else:
        prints_tab, traceback_tab, returned_tab = st.tabs(
            ["Prints", "Tracebacks", "Returned objects"]
        )
        with prints_tab:
            # INPUT: Read-only: text printed by the analysis (stdout).
            st.text_area("Prints", run_output.get("stdout", ""), height=500)
            if run_output.get("stderr"):
                # INPUT: Read-only: standard error output of the analysis.
                st.text_area("Standard error", run_output["stderr"], height=250)
        with traceback_tab:
            # INPUT: Read-only: Python traceback if the analysis failed.
            st.text_area("Tracebacks", run_output.get("traceback", ""), height=500)
        with returned_tab:
            results_obj = run_output.get("result")
            if not isinstance(results_obj, dict):
                st.write(results_obj)
            else:
                for name, title, label, slider_key, frames in (
                    ("surface_slider_hist", "Surface histograms", "Histogram surface", "hist_surface_slider", ("frames_main", "frames_var")),
                    ("surface_slider_distr", "Distribution plots", "Scoring surface", "distr_surface_slider", ("frames_main",)),
                    ("plots_evolution_twiss_fit", "Twiss evolution: fit versus statistics", "Twiss scoring surface", "twiss_evolution_surface_slider", ("frames",)),
                    ("ellipse_comparison", "Ellipse comparison", "Ellipse scoring surface", "ellipse_comparison_surface_slider", ("frames",)),
                ):
                    payload = results_obj.get(name)
                    if payload is not None:
                        st.markdown(f"### {title}")
                        idx = _view_index(payload, label, prefix+slider_key)
                        if idx is not None:
                            for field in frames:
                                st.image(payload[field][idx], use_container_width=True)
                payload = results_obj.get("phase_space_3d")
                if payload is not None:
                    st.markdown("### 3D distribution plots")
                    idx = _view_index(payload, "3D scoring surface", prefix+"3d_distr_surface_slider")
                    if idx is not None:
                        st.plotly_chart(payload["figures_xxp"][idx], use_container_width=True)
                        st.plotly_chart(payload["figures_yyp"][idx], use_container_width=True)
                evo = results_obj.get("evolution_plot")
                if evo is not None:
                    st.markdown("### Evolution plots")
                    if isinstance(evo, tuple) and len(evo) == 2:
                        for fig in evo:
                            st.pyplot(fig, use_container_width=True)
                    elif isinstance(evo, dict):
                        for name in ("fig_beam_evolution", "fig_twiss_evolution"):
                            if evo.get(name) is not None:
                                st.pyplot(evo[name], use_container_width=True)
                    else:
                        st.pyplot(evo, use_container_width=True)
                for name, title in (
                    ("plots_comparison_twiss_parameters", "Comparison of Twiss parameters"),
                    ("inverse_beam_geometry_air", "Inverse reconstruction of beam geometry"),
                    ("inverse_beam_geometry_air_withair", "Inverse reconstruction of beam geometry with air"),
                ):
                    obj = results_obj.get(name)
                    if obj is not None:
                        st.markdown(f"### {title}")
                        st.pyplot(obj, use_container_width=True)
                st.markdown("### Returned tables")
                for name in (
                    "scatterers_comparison", "direct_methods_comparison", "inverse_methods_comparison",
                    "direct_methods_comparison_withair", "inverse_methods_comparison_withair",
                    "direct_methods_comparison_withair_total", "inverse_methods_comparison_withair_total",
                    "emittance_reconstruction_table",
                ):
                    obj = results_obj.get(name)
                    if obj is not None:
                        st.markdown(f"#### {name}")
                        if isinstance(obj, pd.DataFrame):
                            st.dataframe(obj, use_container_width=True)
                        else:
                            st.write(obj)

with export_tab:
    st.subheader("Export")
    run_output = st.session_state.run_output
    results_obj = run_output.get("result") if run_output else None
    if not isinstance(results_obj, dict):
        st.info("Run the analysis before exporting tables.")
    else:
        keys = [key for key, value in results_obj.items() if isinstance(value, pd.DataFrame)]
        if not keys:
            st.info("No DataFrames are available for export.")
        else:
            # INPUT: Choose which result table to export.
            key = st.selectbox("Table to export", keys)
            export_df = results_obj[key]
            st.dataframe(export_df, use_container_width=True)
            # INPUT: Download the selected table as a CSV file.
            st.download_button("Download CSV", data=export_df.to_csv(index=True).encode("utf-8"),
                               file_name=f"{key}.csv", mime="text/csv")

st.divider()