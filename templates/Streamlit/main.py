"""Streamlit interface for the PARALLEL-BEAM analysis (vacuum run + air run).

Run it with:  python -m streamlit run streamlit_main.py

Layout
  * Sidebar (inputs): particle species, the two input files, cleaning cut, energies, initial beam
    parameters and scoring-surface positions, then the "Run analysis" button. Every input is explained
    by a comment placed just above it in this file.
  * Tabs: Main (description), Run (input check and execution), Results (prints, tracebacks and all
    plots/tables returned by `MyLib.run_whole`), Export (scatterer table as CSV).

Logic lives elsewhere: `StreamlitLib.py` (defaults, validation, `run_analysis`) and
`MyLib.py` (all the scientific code).
"""

# cd /Users/ludovicaberetta/Desktop/TESI_M/codici/FINALE 
# python -m streamlit run streamlit_main.py  

from __future__ import annotations


import pandas as pd
import streamlit as st

from matplotlib.figure import Figure

from lib import MyLib
from lib.StreamlitLib import (
    get_default_parameters,
    run_analysis,
    surface_settings_widgets,
    validate_inputs,
)

if "particle_type" not in st.session_state:
    st.session_state.particle_type = "carbon ion"

if "params" not in st.session_state:
    st.session_state.params = get_default_parameters(st.session_state.particle_type)
if "run_output" not in st.session_state:
    st.session_state.run_output = None

params = st.session_state.params

if st.session_state.particle_type == "carbon ion":
    page_particle_label = "carbon ion"
elif st.session_state.particle_type == "proton":
    page_particle_label = "proton"

st.set_page_config(
    page_title=f"{page_particle_label.capitalize()} beam analysis",
    layout="wide",
)

st.title(f"{page_particle_label.capitalize()} beam analysis")
st.caption("Streamlit interface to visualize and run datasets.")

with st.sidebar:
    st.header("Particle type")

    # INPUT: Beam species. Changing it reloads ALL default parameters (proton or carbon ion) and
    #        restarts the page.
    selected_particle_type = st.selectbox(
        "Particle",
        options=["carbon ion", "proton"],
        index=0 if st.session_state.particle_type == "carbon ion" else 1,
    )

    if selected_particle_type != st.session_state.particle_type:
        st.session_state.particle_type = selected_particle_type
        st.session_state.params = get_default_parameters(selected_particle_type)
        st.rerun()

    st.header("Input files")
    # INPUT: Path of the simulation output file of the VACUUM run (raw columns in the order given by
    #        `column_names`, all scoring surfaces in one file).
    file_vacuum = st.text_input(
        "File Vacuum",
        value="/Users/ludovicaberetta/Desktop/TESI_M/codici/data/c270/senza_ripple/MCS_VacWindow_DDS_exp_C270_Gauss_Vac_All_noRippFilters001_fort.23",
    )
    # INPUT: Path of the matching AIR run file. Vacuum and air are compared to isolate the air
    #        contribution to the scattering.
    file_air = st.text_input(
        "File Air",
        value="/Users/ludovicaberetta/Desktop/TESI_M/codici/data/c270/senza_ripple/MCS_VacWindow_DDS_exp_C270_Gauss_Air_All_noRippFilters001_fort.23",
    )

    st.header("General parameters")
    # INPUT: Tick if the ripple filters are in the beam line. It changes which energy-loss fit is used
    #        (the contribution that contains the filters is chosen in "Scoring surfaces and contributions").
    params["ripple_filters"] = st.checkbox("Use ripple filters",value=bool(params.get("ripple_filters", False)),)
    
    cleaning_cut_options = [
        "ellipse",
        "theta",
        "angle_percentile",
    ]

    current_cleaning_cut = params.get(
        "cleaning_cut_mode",
        "ellipse",
    )

    if current_cleaning_cut not in cleaning_cut_options:
        current_cleaning_cut = "ellipse"

    # INPUT: Particle selection applied before the analysis: 'ellipse' = phase-space ellipse cut;
    #        'theta' = percentile cut on theta; 'angle_percentile' = independent percentile cuts on
    #        x', y', theta and energy loss. Only the parameters of the chosen mode are shown below.
    params["cleaning_cut_mode"] = st.selectbox(
        "Cleaning cut mode",
        options=cleaning_cut_options,
        index=cleaning_cut_options.index(
            current_cleaning_cut
        ),
    )
    if params["cleaning_cut_mode"] == "ellipse":
        # INPUT: Mode 'ellipse': fraction of the peak density that defines the cut ellipse
        #        (0.00001-0.99999). Smaller values keep more particles.
        params["ellipse_peak_fraction"] = st.number_input(
            "Ellipse cut fraction",
            value=float(
                params.get(
                    "ellipse_peak_fraction",
                    0.001,
                )
            ),
            min_value=0.00001,
            max_value=0.99999,
            step=0.0001,
            format="%.5f",
            key="ellipse_peak_fraction_input",
        )
    elif params["cleaning_cut_mode"] == "theta":
        # INPUT: Mode 'theta': lower percentile of theta to keep (0-100).
        params["theta_percentile_min"] = st.number_input(
            "Theta percentile min",
            value=float(params.get("theta_percentile_min", 0.0)),
            step=0.1,
            min_value=0.0,
            max_value=100.0,
        )
        # INPUT: Mode 'theta': upper percentile of theta to keep (0-100).
        params["theta_percentile_max"] = st.number_input(
            "Theta percentile max",
            value=float(params.get("theta_percentile_max", 99.0)),
            step=0.1,
            min_value=0.0,
            max_value=100.0,
        )
    elif params["cleaning_cut_mode"] == "angle_percentile":
        # INPUT: Mode 'angle_percentile': lower percentile kept for each angular variable (0-100).
        params["angle_percentile_min"] = st.number_input(
            "Angle percentile min",
            value=float(params.get("angle_percentile_min", 0.0)),
            step=0.1,
            min_value=0.0,
            max_value=100.0,
        )
        # INPUT: Mode 'angle_percentile': upper percentile kept for each angular variable (0-100).
        params["angle_percentile_max"] = st.number_input(
            "Angle percentile max",
            value=float(params.get("angle_percentile_max", 99.0)),
            step=0.1,
            min_value=0.0,
            max_value=100.0,
        )
    # INPUT: Maximum distance [cm] between a particle row and the nominal scoring position for the
    #        row to be assigned to that surface.
    params["tolerance"] = st.number_input("Tolerance [cm]", value=float(params["tolerance"]), step=0.1)
    #params["n_bins"] = st.number_input("Global n_bins", value=int(params["n_bins"]), step=10)
    # INPUT: Rest energy of the particle [MeV] (proton 938.272, carbon-12 ion 11174.8638).
    params["rest_energy"] = st.number_input("Rest energy [MeV]", value=float(params["rest_energy"]), step=100.0)
    # INPUT: Kinetic energy of the beam [MeV] (total per particle: carbon defaults to about 4786
    #        MeV).
    params["kinetic_energy"] = st.number_input("Kinetic energy [MeV]", value=float(params["kinetic_energy"]), step=100.0)
    # INPUT: FWHM of the beam at the source plane z0 [mm].
    params["FWHM_0"] = st.number_input("FWHM_0 [mm]", value=float(params["FWHM_0"]), step=0.5)
    # INPUT: Initial angular spread (sigma) of x' and y' at the source plane [mrad].
    params["sigma_0_angle"] = st.number_input("sigma_0_angle [mrad]", value=float(params["sigma_0_angle"]), step=0.1)
    # INPUT: Initial spread (sigma) of the polar angle theta at the source plane [mrad].
    params["sigma_0_theta"] = st.number_input("sigma_0_theta [mrad]", value=float(params["sigma_0_theta"]), step=0.1)
    # INPUT: Position of the source plane along the beam axis [mm].
    params["z0"] = st.number_input("z0 [mm]", value=float(params["z0"]), step=10.0)
    # INPUT: Charge number of the projectile (1 for protons, 6 for carbon ions).
    params["z"] = st.number_input("z", value=float(params["z"]), step=1.0)

    st.header("Scoring surfaces and contributions")
    # INPUT: Number of scoring surfaces (at least 1), their positions [cm] in beam order (they must match
    #        the surfaces present in the files, e.g. -96, -60, 0, 100) and, for each contribution (the
    #        material before surface 1 and the material between consecutive surfaces), an optional name
    #        (default "Material before surface 1", "Material between surface 1 and 2", ...), the run in
    #        which it is measured (vacuum by default, or air) and, optionally, its air length [mm].
    #        The widgets are drawn by `StreamlitLib.surface_settings_widgets`.
    surface_settings_widgets(st, params, key_prefix="parallel_")

    st.header("Execution")
    # INPUT: Button that validates the inputs and launches `run_whole` on the vacuum and air files.
    run_button = st.button("Run analysis", type="primary", use_container_width=True)


st.session_state.params = params

params["enable_spatial_validation"] = True

params[
    "spatial_validation_small_change_threshold_mm"
] = 0.1

params[
    "spatial_validation_absolute_error"
] = False

params["spatial_validation_error_plane"] = "x"


main_tab, run_tab, results_tab, export_tab = st.tabs(
    ["Main", "Run", "Results", "Export"]
)

with main_tab:
    st.subheader("Main")
    st.markdown(
        "This interface allows you to run the analysis on a dataset and visualize the results."
    )

with run_tab:
    st.subheader("Run")
    errors = validate_inputs(file_vacuum, file_air, params)
    if errors:
        for error in errors:
            st.error(error)
    else:
        st.success("The configuration is valid.")

    #st.code(
    #    f"import MyLib\n"
    #    f"MyLib.constant_parameters = constant_parameters\n"
    #    f"MyLib.run_whole({file_vacuum!r}, {file_air!r}, constant_parameters)",
    #    language="python",
    #)

    if run_button and not errors:
        with st.spinner("Pipeline executing..."):
            st.session_state.run_output = run_analysis(file_vacuum, file_air, params, MyLib)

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
        result_obj = run_output.get("result")

        #col1, col2, col3 = st.columns(3)
        #col1.metric("Success", "Yes" if run_output["success"] else "No")
        #col2.metric("Elapsed [s]", f"{run_output['elapsed_seconds']:.2f}")
        #col3.metric("stdout lines", len(run_output.get("stdout", "").splitlines()))

        subtab1, subtab2, subtab3 = st.tabs(["Prints", "Tracebacks", "Returnes"])

        with subtab1:
            # INPUT: Read-only: text printed by the analysis (stdout).
            st.text_area("Prints", run_output.get("stdout", ""), height=400)

        with subtab2:
            # INPUT: Read-only: Python traceback if the analysis failed.
            st.text_area("Tracebacks", run_output.get("traceback", ""), height=300)

        with subtab3:
            results_obj = run_output.get("result")

            if isinstance(results_obj, dict):

                # Surface histograms vacuum
                if results_obj.get("surface_slider_vacuum_hist") is not None:
                    st.markdown("### Surface histograms - Vacuum")
                    surf_vac = results_obj["surface_slider_vacuum_hist"]
                    labels = [label for label, _ in surf_vac["options"]]

                    # INPUT: Choose which scoring surface of the VACUUM histograms is displayed.
                    idx = st.slider(
                        "Vacuum histogram surface",
                        min_value=0,
                        max_value=len(labels) - 1,
                        value=0,
                        key="vac_hist_surface_slider",
                    )

                    st.markdown(f"**Surface selected:** {labels[idx]}")
                    st.image(surf_vac["frames_main"][idx], use_container_width=True)
                    st.image(surf_vac["frames_var"][idx], use_container_width=True)

                # Surface histograms air
                if results_obj.get("surface_slider_air_hist") is not None:
                    st.markdown("### Surface histograms - Air")
                    surf_air = results_obj["surface_slider_air_hist"]
                    labels = [label for label, _ in surf_air["options"]]

                    # INPUT: Choose which scoring surface of the AIR histograms is displayed.
                    idx = st.slider(
                        "Air histogram surface",
                        min_value=0,
                        max_value=len(labels) - 1,
                        value=0,
                        key="air_hist_surface_slider",
                    )

                    st.markdown(f"**Surface selected:** {labels[idx]}")
                    st.image(surf_air["frames_main"][idx], use_container_width=True)
                    st.image(surf_air["frames_var"][idx], use_container_width=True)

                # Distribution plots vacuum
                if results_obj.get("surface_slider_vacuum_distr") is not None:
                    st.markdown("### Distribution plots - Vacuum")
                    distr_vac = results_obj["surface_slider_vacuum_distr"]
                    labels = [label for label, _ in distr_vac["options"]]

                    # INPUT: Choose which scoring surface of the VACUUM phase-space distributions is
                    #        displayed.
                    idx = st.slider(
                        "Scoring surface",
                        min_value=0,
                        max_value=len(labels) - 1,
                        value=0,
                        key="vac_distr_surface_slider",
                    )

                    st.markdown(f"**Surface selected:** {labels[idx]}")
                    st.image(distr_vac["frames_main"][idx], use_container_width=True)

                # Distribution plots air
                if results_obj.get("surface_slider_air_distr") is not None:
                    st.markdown("### Distribution plots - Air")
                    distr_air = results_obj["surface_slider_air_distr"]
                    labels = [label for label, _ in distr_air["options"]]

                    # INPUT: Choose which scoring surface of the AIR phase-space distributions is
                    #        displayed.
                    idx = st.slider(
                        "Scoring surface",
                        min_value=0,
                        max_value=len(labels) - 1,
                        value=0,
                        key="air_distr_surface_slider",
                    )

                    st.markdown(f"**Surface selected:** {labels[idx]}")
                    st.image(distr_air["frames_main"][idx], use_container_width=True)


                # 3D Distribution plots vacuum XXP
                if results_obj.get("phase_space_3d_vacuum") is not None:
                    st.markdown("### 3D Distribution plots - Vacuum")
                    distr3d_vac = results_obj["phase_space_3d_vacuum"]
                    labels = [label for label, _ in distr3d_vac["options"]]

                    # INPUT: Choose which scoring surface of the VACUUM 3D phase-space plot is
                    #        displayed.
                    idx = st.slider(
                        "Vacuum 3D scoring surface",
                        min_value=0,
                        max_value=len(labels) - 1,
                        value=0,
                        key="vac_3d_distr_surface_slider",
                    )

                    st.markdown(f"**Surface selected:** {labels[idx]}")
                    st.plotly_chart(distr3d_vac["figures_xxp"][idx], use_container_width=True)
                    st.plotly_chart(distr3d_vac["figures_yyp"][idx], use_container_width=True)

                # 3D Distribution plots air
                if results_obj.get("phase_space_3d_air") is not None:
                    st.markdown("### 3D Distribution plots - Air")
                    distr3d_air = results_obj["phase_space_3d_air"]
                    labels = [label for label, _ in distr3d_air["options"]]

                    # INPUT: Choose which scoring surface of the AIR 3D phase-space plot is
                    #        displayed.
                    idx = st.slider(
                        "Air 3D scoring surface",
                        min_value=0,
                        max_value=len(labels) - 1,
                        value=0,
                        key="air_3d_distr_surface_slider",
                    )

                    st.markdown(f"**Surface selected:** {labels[idx]}")
                    st.plotly_chart(distr3d_air["figures_xxp"][idx], use_container_width=True)
                    st.plotly_chart(distr3d_air["figures_yyp"][idx], use_container_width=True)


                # Evolution vacuum
                if results_obj.get("evolution_plot_vacuum") is not None:
                    st.markdown("### Evolution plots - Vacuum")
                    evo_vac = results_obj["evolution_plot_vacuum"]
                    if isinstance(evo_vac, tuple) and len(evo_vac) == 2:
                        fig1, fig2 = evo_vac
                        st.pyplot(fig1)
                        st.pyplot(fig2)
                    elif isinstance(evo_vac, dict):
                        if evo_vac.get("fig_beam_evolution") is not None:
                            st.pyplot(evo_vac["fig_beam_evolution"])
                        if evo_vac.get("fig_twiss_evolution") is not None:
                            st.pyplot(evo_vac["fig_twiss_evolution"])
                    else:
                        st.pyplot(evo_vac)

                # Evolution air
                if results_obj.get("evolution_plot_air") is not None:
                    st.markdown("### Evolution plots - Air")
                    evo_air = results_obj["evolution_plot_air"]
                    if isinstance(evo_air, tuple) and len(evo_air) == 2:
                        fig1, fig2 = evo_air
                        st.pyplot(fig1)
                        st.pyplot(fig2)
                    elif isinstance(evo_air, dict):
                        if evo_air.get("fig_beam_evolution") is not None:
                            st.pyplot(evo_air["fig_beam_evolution"])
                        if evo_air.get("fig_twiss_evolution") is not None:
                            st.pyplot(evo_air["fig_twiss_evolution"])
                    else:
                        st.pyplot(evo_air)
                
                # Evolution plots Twiss comparison vacuum
                if results_obj.get("plots_evolution_twiss_fit_vacuum") is not None:
                    st.markdown("### Evolution plots in vacuum - Twiss parameters, comparison between fit and analytical calculation")

                    twiss_evol_vac = results_obj["plots_evolution_twiss_fit_vacuum"]
                    labels = [label for label, _ in twiss_evol_vac["options"]]

                    # INPUT: Choose which scoring surface of the VACUUM Twiss-parameter evolution
                    #        (versus KDE cut) is displayed.
                    idx = st.slider(
                        "Scoring surface",
                        min_value=0,
                        max_value=len(labels) - 1,
                        value=0,
                        key="vac_twiss_evolution_surface_slider",
                    )

                    st.markdown(f"**Surface selected:** {labels[idx]}")
                    st.image(twiss_evol_vac["frames"][idx], use_container_width=True)

                # Evolution plots Twiss comparison air
                if results_obj.get("plots_evolution_twiss_fit_air") is not None:
                    st.markdown("### Evolution plots in air - Twiss parameters, comparison between fit and analytical calculation")

                    twiss_evol_air = results_obj["plots_evolution_twiss_fit_air"]
                    labels = [label for label, _ in twiss_evol_air["options"]]
                    # INPUT: Choose which scoring surface of the AIR Twiss-parameter evolution
                    #        (versus KDE cut) is displayed.
                    idx = st.slider(
                        "Scoring surface",
                        min_value=0,
                        max_value=len(labels) - 1,
                        value=0,
                        key="air_twiss_evolution_surface_slider",
                    )

                    st.markdown(f"**Surface selected:** {labels[idx]}")
                    st.image(twiss_evol_air["frames"][idx], use_container_width=True)

                # Comparison plots Twiss parameters vacuum
                if results_obj.get("plots_comparison_twiss_parameters_vacuum") is not None:
                    st.markdown("### Comparison Twiss parameters - Vacuum")
                    twiss_comp_vac = results_obj["plots_comparison_twiss_parameters_vacuum"]
                    fig_x = twiss_comp_vac
                    st.pyplot(fig_x)

                # Comparison plots Twiss parameters air
                if results_obj.get("plots_comparison_twiss_parameters_air") is not None:
                    st.markdown("### Comparison Twiss parameters - Air")
                    twiss_comp_air = results_obj["plots_comparison_twiss_parameters_air"]
                    fig_x = twiss_comp_air
                    st.pyplot(fig_x)

                # Fit ellips vacuum
                if results_obj.get("ellipse_comparison_vacuum") is not None:
                    st.markdown("### Comparison of ellips in vacuum - Statistics vs Fit vs Theoretical")

                    ellips_comparison_vac = results_obj["ellipse_comparison_vacuum"]
                    labels = [label for label, _ in ellips_comparison_vac["options"]]

                    # INPUT: Choose which scoring surface of the VACUUM Twiss-ellipse comparison is
                    #        displayed.
                    idx = st.slider(
                        "Scoring surface",
                        min_value=0,
                        max_value=len(labels) - 1,
                        value=0,
                        key="vac_ellips_comparison_surface_slider",
                    )

                    st.markdown(f"**Surface selected:** {labels[idx]}")
                    st.image(ellips_comparison_vac["frames"][idx], use_container_width=True)

                # Fit ellips air
                if results_obj.get("ellipse_comparison_air") is not None:
                    st.markdown("### Comparison of ellips in air - Statistics vs Fit vs Theoretical")

                    ellips_comparison_air = results_obj["ellipse_comparison_air"]
                    labels = [label for label, _ in ellips_comparison_air["options"]]

                    # INPUT: Choose which scoring surface of the AIR Twiss-ellipse comparison is
                    #        displayed.
                    idx = st.slider(
                        "Scoring surface",
                        min_value=0,
                        max_value=len(labels) - 1,
                        value=0,
                        key="air_ellips_comparison_surface_slider",
                    )

                    st.markdown(f"**Surface selected:** {labels[idx]}")
                    st.image(ellips_comparison_air["frames"][idx], use_container_width=True)


                # Comparison plots
                if results_obj.get("plot_comparisons") is not None:
                    st.markdown("### Vacuum vs Air comparison")
                    comp = results_obj["plot_comparisons"]
                    if isinstance(comp, tuple) and len(comp) ==2:
                        fig1, fig2 = comp
                        st.pyplot(fig1)
                        st.pyplot(fig2)
                    elif isinstance(comp, dict):
                        if comp.get("comparison statistics") is not None:
                            st.pyplot(comp["comparison statistics"])
                        if comp.get("comparison twiss") is not None:
                            st.pyplot(comp["comparison twiss"])
                    else:
                        st.pyplot(comp)


                # Checks
                if results_obj.get("plot_checks_stats") is not None:
                    st.markdown("### Air scattering checks")
                    checks = results_obj["plot_checks_stats"]
                    if isinstance(checks, dict):
                        if checks.get("plot_checks") is not None:
                            st.pyplot(checks["plot_checks"])
                        else:
                            st.write(checks)
                    else:
                        st.pyplot(checks)

                # Percentile comparison
                if results_obj.get("plot_comparison_percentile") is not None:
                    st.markdown("### Percentile comparison")
                    pct = results_obj["plot_comparison_percentile"]
                    if isinstance(pct, dict):
                        if pct.get("plot_comparison_percentile") is not None:
                            st.pyplot(pct["plot_comparison_percentile"])
                        else:
                            st.write(pct)
                    else:
                        st.pyplot(pct)

                # Returned tables
                table_keys = [
                    "scatterers_comparison",
                    "direct_methods_comparison",
                    "inverse_methods_comparison",
                    "direct_methods_comparison_withair",
                    "inverse_methods_comparison_withair",
                    #"direct_methods_comparison_withair_angle",
                    "direct_methods_comparison_withair_total",
                    "inverse_methods_comparison_withair_total",
                    #"direct_methods_comparison_withair_angle_total",
                    #"comparison_convolution",
                ]

                st.markdown("### Returned tables")
                for key in table_keys:
                    obj = results_obj.get(key)
                    if obj is not None:
                        st.markdown(f"#### {key}")
                        if isinstance(obj, pd.DataFrame):
                            st.dataframe(obj, use_container_width=True)
                        elif isinstance(obj, dict):
                            st.write(obj)
                        else:
                            st.write(obj)

                if results_obj.get("plot_comparisons_of_dataframes") is not None:
                    st.markdown("### Methods comparison")
                    pct = results_obj["plot_comparisons_of_dataframes"]
                    if isinstance(pct, dict):
                        if pct.get("plot_comparisons_of_dataframes") is not None:
                            st.pyplot(pct["plot_comparisons_of_dataframes"])
                        else:
                            st.write(pct)
                    else:
                        st.pyplot(pct)


                # ==================================================
                # SPATIAL VALIDATION: ERROR FIGURES ONLY
                # ==================================================

                st.markdown(
                    "## Spatial validation of the methods"
                )

                # ==================================================
                # SPATIAL PROFILES: GAUSSIANS AND WIENER PDF
                # ==================================================

                profile_groups = (
                    (
                        "spatial_validation_profiles_vacuum",
                        "Vacuum",
                        "vacuum",
                    ),
                    (
                        "spatial_validation_profiles_air",
                        "Air",
                        "air",
                    ),
                    (
                        "spatial_validation_profiles_simulation",
                        "Simulation",
                        "simulation",
                    ),
                )

                for result_key, dataset_label, widget_prefix in profile_groups:
                    profiles = results_obj.get(result_key)

                    if not profiles:
                        continue

                    st.markdown(
                        f"## Spatial profiles — {dataset_label}"
                    )

                    # INPUT: Choose which scoring surface of the spatial-profile figures (vacuum or
                    #        air group, depending on the loop) is displayed.
                    selected_index = st.selectbox(
                        "Scoring surface",
                        options=list(range(len(profiles))),
                        format_func=lambda index, items=profiles: (
                            f"z = {items[index]['z_cm']:g} cm"
                        ),
                        key=f"{widget_prefix}_spatial_profile_surface",
                    )

                    st.pyplot(
                        profiles[selected_index]["figure"],
                        clear_figure=False,
                    )

                    st.caption(
                        "Selected-particle histograms in the X and Y planes, "
                        "Gaussian fits of the data and Gaussian profiles "
                        "constructed from the forward-method predictions."
                    )

                for validation_key, dataset_label in (
                    (
                        "spatial_validation_vacuum",
                        "Vacuum",
                    ),
                    (
                        "spatial_validation_air",
                        "Air",
                    ),
                ):
                    validation_figure = results_obj.get(
                        validation_key
                    )

                    st.markdown(
                        f"### {dataset_label}"
                    )

                    if validation_figure is None:
                        if results_obj.get("reconstruction_methods_available") is False:
                            st.info(
                                "The prediction and reconstruction methods were not run: "
                                + str(results_obj.get("reconstruction_methods_note") or "")
                            )
                        else:
                            st.info(
                                f"No spatial validation figure is available "
                                f"for {dataset_label}. "
                                "Check that spatial validation is enabled "
                                "and run the analysis again."
                            )
                        continue

                    if not isinstance(
                        validation_figure,
                        Figure,
                    ):
                        st.warning(
                            f"The spatial validation result for "
                            f"{dataset_label} uses an outdated or "
                            f"unexpected format: "
                            f"{type(validation_figure).__name__}. "
                            "Run the analysis again with the updated code."
                        )
                        continue

                    st.pyplot(
                        validation_figure,
                        clear_figure=False,
                    )


            #scalar_df, nested_df = extract_result_objects(run_output.get("result"))
            #if not scalar_df.empty:
            #    st.markdown("#### Returned scalars")
            #    st.dataframe(scalar_df, width="stretch")
            #if not nested_df.empty:
            #    st.markdown("#### Returned complex objects")
            #    st.dataframe(nested_df, width="stretch")
            #if scalar_df.empty and nested_df.empty:
            #    st.info("`run_whole()` returned no structured object, or returned `None`.")

with export_tab:
    st.subheader("Export scatterers table")

    run_output = st.session_state.run_output

    if not run_output or not run_output.get("success", False):
        st.info("Run the analysis before exporting the table.")

    else:
        result_obj = run_output.get("result", {})

        if not isinstance(result_obj, dict):
            st.error("The analysis did not return a valid results dictionary.")

        else:
            export_table = result_obj.get("export_table_scatterers")

            if export_table is None:
                st.warning("The table 'export_table_scatterers' is not available.")

            else:
                st.markdown("### Table preview")

                if isinstance(export_table, pd.DataFrame):
                    st.dataframe(export_table, use_container_width=True)

                elif isinstance(export_table, dict):
                    for table_name, table_value in export_table.items():
                        if isinstance(table_value, pd.DataFrame):
                            st.markdown(f"#### {table_name}")
                            st.dataframe(table_value, use_container_width=True)
                        else:
                            st.write(table_name, table_value)

                else:
                    st.write(export_table)

                csv_bytes = MyLib.build_scatterers_csv_export(export_table)

                # INPUT: Download the scatterers table of the selected export as a CSV file.
                st.download_button(
                    label="Download scatterers table (.csv)",
                    data=csv_bytes,
                    file_name="export_table_scatterers.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

st.divider()