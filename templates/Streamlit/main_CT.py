"""Streamlit interface for the CT / BAR-OF-CHARGE analysis (sinograms, CT, histograms).

Run it from the repository root with:  python -m streamlit run templates/Streamlit/main_CT.py

Four CT branches are shown for each plane: measured profiles, deconvolution with the configured scattering,
deconvolution with the fitted Gaussian, and the intrinsic fitted bar (two uniforms).

Layout
  * Sidebar (inputs): simulation folder, scoring surfaces (any number >= 1, positions in mm), source model per
    plane (rotated bar or Gaussian), particle selection, bar-fit options, physical configuration and file
    format, advanced JSON, Radon filter, then the "Run analysis" button.
  * Tabs: Files (list of runs and their initial phases), Scatterers (scattering table), Run (input check,
    execution and optional histogram analysis), Results (static figures, interactive 3D CT, diagnostics, logs),
    Export (ZIP and JSON downloads).

Logic lives elsewhere: `StreamlitLib.py` (defaults, validation, `run_analysis_surfaces`, exports) and `MyLib.py`
(all the scientific code).
"""



from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from lib import MyLib
import copy





from lib.StreamlitLib import (
    BEAM_ENERGY_DEFAULTS,
    STATIC_FIGURE_TITLES,
    build_CT_export,
    build_CT_surfaces_export,
    build_summary_metrics_CT,
    empty_scatterer_table,
    get_default_parameters_CT,
    get_default_scatterer_records,
    normalize_parameters,
    prepare_scatterer_table,
    render_run_settings,
    run_analysis_surfaces,
    run_histogram_batch,
    scan_output_files,
    validate_inputs_CT,
)



st.set_page_config(page_title="CT: four reconstruction branches",layout="wide")
st.title("CT reconstruction: measured / configured scattering / fitted Gaussian / intrinsic bar")
st.caption("Both planes use inverse-Radon CT. The first three branches start from the same selected measured projections; the fourth uses the intrinsic two-uniform component of the stored per-view bar fits.")
UI_VERSION="ct_four_branch_intrinsic_v1"
if st.session_state.get("ct_ui_version")!=UI_VERSION:
    st.session_state.ct_run_output=None
    st.session_state.pop("ct_download_all",None)
    st.session_state.pop("ct_download",None);st.session_state.pop("ct_used_signature",None)
    st.session_state.ct_ui_version=UI_VERSION
if "ct_params" not in st.session_state:st.session_state.ct_params=get_default_parameters_CT()
if "ct_runs" not in st.session_state:st.session_state.ct_runs=pd.DataFrame(columns=["file","phase_x_deg","phase_y_deg"])
if "ct_run_output" not in st.session_state:st.session_state.ct_run_output=None
if "ct_table_version" not in st.session_state:st.session_state.ct_table_version=0
if "ct_scatterer_editor_version" not in st.session_state:st.session_state.ct_scatterer_editor_version=0
parameters=normalize_parameters(st.session_state.ct_params);parse_errors=[]



with st.sidebar:
    MyLib.render_beam_preset_selector(
        parameters,
        parse_errors,
    )



    st.caption(
        f"Rest energy: "
        f"{parameters['rest_energy']:.6f} MeV — "
        f"Charge number: {parameters['z']}"
    )



    st.header("Data and analysis")



    folder = st.text_input(
        "Simulation folder",
        value=st.session_state.get(
            "ct_folder",
            "",
        ),
    )



    st.session_state.ct_folder = folder



    parameters["ct_output_dir"] = st.text_input(
        "Results folder",
        value=parameters["ct_output_dir"],
    )



    surface_text = st.text_input(
        "Scoring surfaces [mm], JSON list",
        value=json.dumps(parameters.get("ct_surfaces_mm", [-960., -600., 0., 1000.])),
        help="Enter only positions actually present in your files; e.g. [-960, -600, 0, 1000].",
    )
    try:
        values = json.loads(surface_text)
        if not isinstance(values, list) or not values or any(isinstance(v, bool) or not isinstance(v, (int,float)) for v in values):
            raise ValueError("Use a nonempty JSON list of numeric positions in mm.")
        positions = [float(v) for v in values]
        import math
        if not all(math.isfinite(v) for v in positions) or len(set(positions)) != len(positions):
            raise ValueError("Positions must be finite and unique.")
        parameters["ct_surfaces_mm"] = positions
        parameters["ct_z_mm"] = positions[0]
    except Exception as exc:
        parse_errors.append(f"Scoring surfaces: {exc}")
    if len(parameters.get("ct_surfaces_mm", [])) > 1 and any(parameters.get(k) is not None for k in ("ct_transfer_x", "ct_transfer_y", "ct_ab_x", "ct_ab_y")):
        parse_errors.append("Multi-surface mode requires default drift transport (custom ct_transfer/ct_ab unsupported).")
    st.caption("One click runs the surfaces sequentially; source files are reread for each surface. Positions are not auto-detected.")




    st.caption("Accurate mode is fixed. Each deconvolution branch uses its own automatically selected regularization.")
    st.header("Source distribution in each plane")
    options={"Rotated bar: CT":"bar","Gaussian: CT":"gaussian"}
    for plane,label in (("x","Horizontal plane"),("y","Vertical plane")):
        chosen=st.selectbox(label,list(options),index=list(options.values()).index(parameters[f"ct_source_model_{plane}"]))
        parameters[f"ct_source_model_{plane}"]=options[chosen]
    st.caption("Use the actual source model. The fitted-Gaussian removal may be unavailable for a Gaussian source: total beam width is not pure scattering.")
    st.header("Joint particle selection")
    cuts={"None":"none", "angle_percentile":"angle_percentile","theta":"theta","ellipse":"ellipse"}
    chosen=st.selectbox("Cut mode",list(cuts),index=list(cuts.values()).index(parameters["ct_cut_mode"]))
    parameters["ct_cut_mode"]=cuts[chosen]
    if parameters["ct_cut_mode"] in ("theta","angle_percentile"):
        stem="theta" if parameters["ct_cut_mode"]=="theta" else "angle"
        parameters[f"{stem}_percentile_min"]=st.number_input(f"Lower {stem} percentile [%]",min_value=0.,max_value=100.,value=float(parameters[f"{stem}_percentile_min"]),step=.1,format="%.6f")
        parameters[f"{stem}_percentile_max"]=st.number_input(f"Upper {stem} percentile [%]",min_value=0.,max_value=100.,value=float(parameters[f"{stem}_percentile_max"]),step=.1,format="%.6f")
        if stem=="theta":st.caption("Theta is computed from both projected angles.")
    elif parameters["ct_cut_mode"]=="ellipse":
        parameters["ellipse_peak_fraction"]=st.number_input("Ellipse peak fraction (not retained-particle fraction)",min_value=.000001,max_value=.999999,value=float(parameters["ellipse_peak_fraction"]),step=.001,format="%.6f")
        st.caption("Particles must pass the ellipses in BOTH phase-space planes.")
    st.caption("Selection remains joint. All branches use the same selected population.")
    with st.expander("Gaussian component from the bar-profile fit"):
        parameters["ct_fit_rectangular"]=st.checkbox("Impose rectangular intrinsic profile (b = 0)",value=bool(parameters["ct_fit_rectangular"]))
        parameters["ct_fit_quadrature_order"]=int(st.number_input("Fit bin-integration order",min_value=8,max_value=128,value=int(parameters["ct_fit_quadrature_order"]),step=8))
        st.caption("Unchecked: general trapezoid convolved with a Gaussian. The fitted Gaussian is a comparison kernel, not necessarily pure scattering.")
    with st.expander("Physical configuration and file format"):
        st.caption("Fixed source transformation: do not substitute phase-dependent RMS Twiss values.")
        text=st.text_area("Column names in actual file order: one per line",value="\n".join(parameters["column_names"]),height=170)
        parameters["column_names"]=[v.strip() for v in text.splitlines() if v.strip()]
        parameters["ct_position_to_mm"]=st.number_input("Raw-position conversion to mm",min_value=.000001,value=float(parameters["ct_position_to_mm"]))
        parameters["ct_tolerance_mm"]=st.number_input("Scoring tolerance [mm]",min_value=.000001,value=float(parameters["ct_tolerance_mm"]),format="%.6f")
        parameters["twiss_reference_z_mm"]=st.number_input("Source reference position [mm]",value=float(parameters["twiss_reference_z_mm"]))
        for plane in ("x","y"):
            st.markdown(f"Plane {plane}")
            for stem,label in (("alpha","Alpha"),("beta","Beta [m]"),("emittance","Emittance scale [mm mrad]")):
                key=f"twiss_{stem}_{plane}";parameters[key]=st.number_input(f"{label}, plane {plane}",value=float(parameters[key]),format="%.6f")
            if parameters[f"ct_source_model_{plane}"]=="bar":
                key=f"bar_full_height_{plane}"
                parameters[key]=st.number_input(f"Full normalized bar thickness, plane {plane}",min_value=.000001,value=float(parameters[key]),format="%.6f")
                st.caption("Actual source thickness controls grid resolution, not the fitted reconstructed shape.")
    with st.expander("Advanced settings and transport"):
        keys=("ct_surface_column","ct_x_column","ct_y_column","ct_transfer_x","ct_transfer_y","ct_ab_x","ct_ab_y","ct_offset_x_mm","ct_offset_y_mm","ct_equality_filters","ct_weight_column","ct_chunksize","ct_max_angular_gap_deg")
        text=st.text_area("Advanced JSON",value=json.dumps({key:parameters[key] for key in keys},indent=2),height=250)
        try:
            values=json.loads(text)
            if not isinstance(values,dict) or set(values)-set(keys):raise ValueError("Unknown advanced keys.")
            parameters.update(values)
        except Exception as exc:parse_errors.append(f"Advanced JSON: {exc}")
        st.caption("Default transport is drift; scattering propagation assumes drift after each kick.")
        filters=["ramp","shepp-logan","cosine","hamming","hann"]
        parameters["ct_radon_filter"]=st.selectbox("Radon reconstruction filter",filters,index=filters.index(parameters["ct_radon_filter"]))
    st.caption("Nine paired-plane static figures, including sigma vs phase, and a 4x2 interactive CT surface comparison. Up to 128 display samples per axis. No automatic PNG writes.")
    run_button=st.button("Run analysis",type="primary",use_container_width=True)



file_tab,scatterers_tab,run_tab,results_tab,export_tab=st.tabs(["Files","Scatterers","Run","Results","Export"])
with file_tab:
    st.subheader("Simulation files and actual initial phases")
    mode=st.radio("File list",["Scan folder","CSV manifest"],horizontal=True)
    if mode=="Scan folder":
        pattern=st.text_input("File pattern",value="**/*fort.22*")
        phase_regex=st.text_input("Phase regex: named group angle",value=r"phase_(?P<angle>-?\d+(?:\.\d+)?)")
        if st.button("Find files"):
            try:
                st.session_state.ct_runs=scan_output_files(folder,pattern,phase_regex)
                st.session_state.ct_table_version+=1
            except Exception as exc:st.error(str(exc))
    else:
        upload=st.file_uploader("Upload CSV manifest",type=["csv"])
        name=st.text_input("Or enter the CSV path",value="runs.csv")
        if st.button("Load manifest"):
            try:
                st.session_state.ct_runs=pd.read_csv(upload if upload is not None else Path(folder).expanduser()/name)
                st.session_state.ct_table_version+=1
            except Exception as exc:st.error(str(exc))
    runs=st.data_editor(st.session_state.ct_runs,num_rows="dynamic",use_container_width=True,key=f"ct_runs_{st.session_state.ct_table_version}")
    runs=runs.dropna(how="all").copy();st.session_state.ct_runs=runs.copy()
    st.warning("Scanning proposes the filename phase in both columns. Verify the phases actually applied in each source plane; do not infer them from profile shape.")
    if parameters["ct_gaussian_phase_from_x"]:
        st.info("Your existing shared-horizontal schedule for Gaussian y is preserved. The reconstruction schedule can differ from the actual y phase; assigned angles do not establish independent measured vertical rotations.")
    st.download_button("Download manifest",runs.to_csv(index=False).encode(),file_name="runs.csv",mime="text/csv")



with scatterers_tab:
    st.subheader(
        "Scattering contribution table"
    )



    st.info(
        "An empty table gives zero configured scattering: "
        "measured and physical-correction branches coincide "
        "within numerical precision. "
        "The fitted-Gaussian branch is independent and "
        "may still change the profiles."
    )



    st.caption(
        "point/distributed_total: angular sigmas in mrad. "
        "distributed_rate: mrad/sqrt(mm). "
        "Positions in mm."
    )



    load_column, clear_column = st.columns(2)



    with load_column:
        load_defaults = st.button(
            "Load default scatterer table",
            key="ct_load_default_scatterers",
            use_container_width=True,
        )



    with clear_column:
        clear_table = st.button(
            "Clear scatterer table",
            key="ct_clear_scatterers",
            use_container_width=True,
        )



    if load_defaults:
        try:
            default_table = (
                MyLib.default_scatterer_table(
                    particle_type=parameters["particle_type"],
                    energy_level=parameters["energy_level"],
                )
            )



            parameters["scatterer_table"] = (
                MyLib.ct_scatterer_records(
                    default_table
                )
            )



            st.session_state.ct_scatterer_editor_version += 1



        except Exception as exc:
            message = (
                f"Could not load the selected preset: {exc}"
            )



            parse_errors.append(message)
            st.error(message)



    if clear_table:
        parameters["scatterer_table"] = []



        st.session_state.ct_scatterer_editor_version += 1



    table = pd.DataFrame(
        parameters["scatterer_table"]
    )



    if table.empty:
        table = empty_scatterer_table()



    config = {
        "kind": st.column_config.SelectboxColumn(
            "kind",
            options=[
                "point",
                "distributed_total",
                "distributed_rate",
            ],
            required=True,
        ),
    }



    for column in (
        "z_mm",
        "z_start_mm",
        "z_end_mm",
        "sigma_xp",
        "sigma_yp",
    ):
        options = (
            {"min_value": 0.0}
            if column.startswith("sigma")
            else {}
        )



        config[column] = st.column_config.NumberColumn(
            column,
            format="%.8g",
            **options,
        )



    edited = st.data_editor(
        table,
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        column_config=config,
        key=(
            "ct_scatterers_"
            f"{st.session_state.ct_scatterer_editor_version}"
        ),
    )



    parameters["scatterer_table"] = (
        edited
        .astype(object)
        .where(edited.notna(), None)
        .to_dict(orient="records")
    )



    try:
        valid = (
            MyLib.ct_validate_scatterer_table(
                prepare_scatterer_table(edited)
            )
        )



        parameters["scatterer_table"] = (
            MyLib.ct_scatterer_records(valid)
        )



        left, right = st.columns(2)



        left.metric(
            "Spatial scattering sigma x [mm]",
            (
                f"{MyLib.ct_scattering_sigma(
                    parameters, 'x'
                ):.6g}"
            ),
        )



        right.metric(
            "Spatial scattering sigma y [mm]",
            (
                f"{MyLib.ct_scattering_sigma(
                    parameters, 'y'
                ):.6g}"
            ),
        )



    except Exception as exc:
        parse_errors.append(
            f"Scatterer table: {exc}"
        )



        st.error(str(exc))



    st.warning(
        "Default values are an editable starting configuration. "
        "Verify geometry and scattering sigmas for the actual "
        "particle, energy and simulated materials. "
        "Remove components absent from the simulation and avoid "
        "double-counting combined calibrations."
    )





def numerical_signature():
    return json.dumps(parameters,sort_keys=True,default=str)+"\n"+folder+"\n"+runs.to_csv(index=False)




with run_tab:
    errors=list(parse_errors)
    for surface_z in parameters.get("ct_surfaces_mm", [parameters["ct_z_mm"]]):
        checked=copy.deepcopy(parameters)
        checked["ct_z_mm"]=surface_z
        errors.extend(f"z={surface_z:g} mm: {message}" for message in validate_inputs_CT(folder,runs,checked,MyLib))
    if len(parameters.get("ct_surfaces_mm", [])) > 1 and any(parameters.get(k) is not None for k in ("ct_transfer_x", "ct_transfer_y", "ct_ab_x", "ct_ab_y")):
        errors.append("Multi-surface mode requires default drift transport.")
    hist_cfg=render_run_settings(st,parameters,folder,runs)   # NEW
    if hist_cfg["enabled"]:errors.extend(hist_cfg["errors"])                          # NEW
    for error in dict.fromkeys(errors):st.error(error)
    if not errors:st.success("Input checks passed. The backend must return the three CT branches; the intrinsic-bar branch is computed from the stored fits.")
    if run_button:
        if errors:st.warning("Correct the input errors before running.")
        else:
            st.session_state.ct_run_output=None;st.session_state.pop("ct_download",None);st.session_state.pop("ct_download_all",None)
            bar=st.progress(0.);status=st.empty()
            def progress(payload):
                bar.progress(min(1.,payload["current"]/max(payload["total"],1)))
                status.text(payload.get("status",payload.get("file","")))
            with st.spinner("Selecting particles, fitting bar-Gaussian profiles and reconstructing four CT branches..."):
                st.session_state.ct_run_output=run_analysis_surfaces(folder,runs,parameters,MyLib,progress)
            st.session_state.ct_used_signature=numerical_signature()
            st.session_state.ct_hist_output=None;st.session_state.pop("hist_download",None)   # NEW
            if hist_cfg["enabled"]:                                                           # NEW
                with st.spinner("Running histogram analysis (bar of charge)..."):             # NEW
                    st.session_state.ct_hist_output=run_histogram_batch(folder,runs,parameters,hist_cfg,MyLib,progress)   # NEW
            if st.session_state.ct_run_output["success"]:st.success(f"Analysis completed in {st.session_state.ct_run_output['elapsed_seconds']:.1f} s.")
            else:st.warning("One or more surfaces failed. Select each surface in Results to inspect its plots/logs; successful results are retained.")



# The selected stored surface drives both Results and Export (no rerun).
batch_output = st.session_state.ct_run_output
active_output = None
if batch_output is not None:
    items = batch_output.get("surfaces", [])
    if items:
        with results_tab:
            st.subheader("Stored scoring surfaces")
            st.dataframe(pd.DataFrame([
                {"z_mm": item["z_mm"], "success": item["output"]["success"],
                 "elapsed_seconds": item["output"]["elapsed_seconds"]}
                for item in items
            ]), use_container_width=True)
            labels = [f"z = {item['z_mm']:g} mm — " + ("completed" if item['output']['success'] else "FAILED") for item in items]
            chosen_surface = st.selectbox("Surface to display", range(len(items)), format_func=lambda i: labels[i], key="ct_stored_surface")
        active_output = items[chosen_surface]["output"]
        export_token=(items[chosen_surface]["z_mm"], id(batch_output))
        if st.session_state.get("ct_export_surface_token") != export_token:
            st.session_state.pop("ct_download",None)
            st.session_state.ct_export_surface_token=export_token
    else:
        active_output = batch_output


with results_tab:
    output=active_output
    if output is None:st.info("Run the analysis to display the four-branch comparison.")
    else:
        if st.session_state.get("ct_used_signature")!=numerical_signature():st.warning("Showing the last run, not the modified settings.")
        plots_tab,logs_tab=st.tabs(["Plots and diagnostics","Logs"])
        with plots_tab:
            if output["success"]:
                result=output["result"]
                for warning in result.get("warnings",[]):st.warning(warning)
                st.dataframe(build_summary_metrics_CT(result),use_container_width=True)
                with st.expander("Detailed kernel comparison / differences", expanded=False):
                    MyLib.render_scattering_sigma_comparison(result)
                phase_options={"Phase used for reconstruction": "reconstruction_phase_deg", "Actual initial source phase": "source_phase_deg", "Effective projection angle": "effective_angle_deg"}
                phase_choice=st.selectbox("Sigma comparison: horizontal axis", list(phase_options), key="ct_sigma_phase_axis")
                if phase_options[phase_choice] != "reconstruction_phase_deg":
                    import matplotlib.pyplot as plt
                    phase_table,phase_fig=MyLib.ct_plot_sigma_vs_phase(result,phase_options[phase_choice])
                    try: st.pyplot(phase_fig)
                    finally: plt.close(phase_fig)
                st.caption("The default sigma PNG uses the phase schedule used for reconstruction. In Gaussian y this may be assigned from x, not an actual y rotation. All sigmas are spatial widths in mm, at this surface.")
                st.caption("Each static figure contains both planes. Measured, configured-scattering and fitted-Gaussian branches use the same selected profiles; they are independent, not sequential. The intrinsic-bar branch is parametric: it shows the fitted two-uniform component without the Gaussian, with its own color scale.")
                for name,title in STATIC_FIGURE_TITLES.items():
                    st.subheader(title);image=output.get("images",{}).get(name)
                    if image is None:st.error(f"Missing figure {name}; rerun the updated analysis.");continue
                    st.image(image,use_container_width=True)
                    st.download_button(f"Download {title} (PNG)",image,file_name=name+".png",mime="image/png",key="download_"+name)
                st.subheader("Interactive CT: measured / configured scattering / fitted Gaussian / intrinsic bar")
                surface=output.get("surface_3d")
                if surface is None:st.error("Missing interactive comparison; rerun the analysis.")
                else:
                    revision=hashlib.sha256(st.session_state.get("ct_used_signature","").encode()).hexdigest()[:16]
                    surface.update_layout(uirevision=revision)
                    st.plotly_chart(surface,use_container_width=True,key="ct_three_branch_surface",config={"scrollZoom":True,"displaylogo":False,"displayModeBar":True})
                    st.download_button("Download interactive 3D HTML",surface.to_html(include_plotlyjs=True,full_html=True).encode(),file_name="CT_density_four_branches.html",mime="text/html")
                st.caption("Rows: measured, physical correction, fitted-Gaussian correction, intrinsic fitted bar. Surface height is density. An unavailable branch is labeled explicitly, never replaced by a copy of another branch.")
                with st.expander("Selection, fit and regularization diagnostics"):
                    for key in ("diagnostics","fit_diagnostics","intrinsic_bar_diagnostics","lambda_history","view_diagnostics"):
                        st.markdown(f"### {key}");st.dataframe(result.get(key,pd.DataFrame()),use_container_width=True)
            else:st.info("No completed four-branch reconstruction is available.")
        with logs_tab:
            st.text_area("Standard output",output.get("stdout",""),height=200)
            st.text_area("Standard error",output.get("stderr",""),height=150)
            st.text_area("Traceback",output.get("traceback",""),height=250)



with export_tab:
    if batch_output and batch_output.get("multi_surface"):
        st.write("Batch output folder:", batch_output["output_dir"])
        if st.button("Prepare ALL surfaces ZIP"):
            st.session_state.ct_download_all = build_CT_surfaces_export(batch_output)
        if "ct_download_all" in st.session_state:
            st.download_button("Download ALL scoring surfaces", st.session_state.ct_download_all,
                               file_name="CT_all_surfaces.zip", mime="application/zip")
    st.download_button("Download parameters",json.dumps(parameters,indent=2,default=str).encode(),file_name="parameters_CT.json",mime="application/json")
    output=active_output
    if output and output["success"]:
        st.write("Results folder:",output["result"]["output_dir"])
        if st.button("Prepare results ZIP"):st.session_state.ct_download=build_CT_export(output["result"])
        if "ct_download" in st.session_state:
            st.download_button("Download all four branches and diagnostics",st.session_state.ct_download,file_name="CT_four_branches_results.zip",mime="application/zip")
    else:st.info("Complete an analysis before exporting results.")
st.session_state.ct_params=parameters