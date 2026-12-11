"""Run the CT / BAR-OF-CHARGE analysis from the command line and save all the results.

Usage (from the repository root):
    python templates/Jobs/BarOfCharge/job.py templates/Jobs/BarOfCharge/config.json

The input file (`config.json`) says where the simulation files are (`folder`), where to save the results
(`output_dir`), how to list the runs and their initial phases (`runs`), at which scoring surfaces to reconstruct the
CT (`scoring_surfaces_mm`: any number of surfaces, at least one), the scatterer table (free rows: the name of every
component is chosen by the user) and the parameters that differ from the defaults.
For every scoring surface a sub-folder `surface_z_<z>mm` receives what the Streamlit page shows in its Results and
Export tabs: the static figures as .png (e.g. sinograms_before.png), the interactive 3D CT (.html and .png),
tables as .csv, logs and the ZIP of the four branches. In `output_dir` there are also the parameters used, the
status of each surface and an index `saved_files.csv`.
"""
import math
import sys

import matplotlib

matplotlib.use("Agg")  # no windows: figures are only saved

import pandas as pd

from lib import JobLib as JL
from lib import MyLib
from lib import StreamlitLib as SL


def load_runs(config: dict, folder: str) -> pd.DataFrame:
    """Build the table of runs (`file`, `phase_x_deg`, `phase_y_deg`) from the input file.

    Args:
        config: Configuration dict; `runs` is {"mode": "scan", "pattern": ..., "phase_regex": ...} or
            {"mode": "manifest", "path": "runs.csv"}.
        folder: Simulation folder.

    Returns:
        DataFrame of runs.
    """
    settings = config.get("runs", {"mode": "scan"})
    if settings.get("mode", "scan") == "manifest":
        JL.require_keys(settings, ["path"])
        return pd.read_csv(JL.as_path(settings["path"]))
    return SL.scan_output_files(folder, settings.get("pattern", "**/*fort.22*"),
                                settings.get("phase_regex", r"phase_(?P<angle>-?\d+(?:\.\d+)?)"))


def check_surfaces(values) -> list:
    """Check the list of scoring surfaces at which the CT is reconstructed.

    Args:
        values: Value of `scoring_surfaces_mm` in the input file.

    Returns:
        List of error messages (empty if the list is valid): it must contain at least one finite position [mm],
        and the positions must be all different (one CT is made for each surface).
    """
    if not isinstance(values, (list, tuple)) or len(values) == 0:
        return ["scoring_surfaces_mm must be a list with at least one position [mm]."]
    try:
        numbers = [float(value) for value in values]
    except (TypeError, ValueError):
        return ["scoring_surfaces_mm must contain only numbers [mm]."]
    errors = []
    if not all(math.isfinite(value) for value in numbers):
        errors.append("scoring_surfaces_mm must contain only finite numbers.")
    if len(set(numbers)) != len(numbers):
        errors.append("scoring_surfaces_mm must contain different positions (one CT is made for each surface).")
    return errors


def main(config_path: str) -> int:
    """Read the input file, check it, run `SL.run_analysis_surfaces` and save the results of every surface.

    Args:
        config_path: Path of the input .json file.

    Returns:
        Exit code: 0 ok, 1 analysis failed, 2 invalid input.
    """
    config = JL.load_config(config_path)
    JL.require_keys(config, ["folder", "output_dir", "scoring_surfaces_mm"])
    surface_errors = check_surfaces(config["scoring_surfaces_mm"])
    if surface_errors:
        print("Invalid input:\n  " + "\n  ".join(surface_errors))
        return 2
    folder = str(JL.as_path(config["folder"]))
    output_root = JL.as_path(config["output_dir"]).resolve()

    particle_type = config.get("particle_type", "carbon ion")
    params = SL.normalize_parameters(SL.get_default_parameters_CT(particle_type))
    if config.get("energy_level"):
        preset = MyLib.get_beam_preset(particle_type, config["energy_level"])
        params["kinetic_energy"] = float(preset["kinetic_energy"])
    params.update(config.get("parameters", {}))
    surfaces = [float(value) for value in config["scoring_surfaces_mm"]]
    params["ct_surfaces_mm"] = surfaces
    params["ct_z_mm"] = surfaces[0]
    params["ct_output_dir"] = str(output_root / "backend_output")  # folder used by the CT backend itself
    table_setting = config.get("scatterer_table", [])
    if table_setting == "default":
        params["scatterer_table"] = SL.get_default_scatterer_records(particle_type, config.get("energy_level") or "maximum")
    elif table_setting:
        params["scatterer_table"] = JL.table_from_config(table_setting, SL.SCATTERER_COLUMNS_CT)
    params = SL.normalize_parameters(params)

    errors = JL.check_files(folder=folder)
    runs = pd.DataFrame(columns=["file", "phase_x_deg", "phase_y_deg"])
    if not errors:
        try:
            runs = load_runs(config, folder)
        except Exception as exc:
            errors.append(f"Run list: {exc}")
    if not errors:
        for surface in surfaces:
            checked = dict(params, ct_z_mm=surface)
            errors += [f"z={surface:g} mm: {message}" for message in SL.validate_inputs_CT(folder, runs, checked, MyLib)]
        if len(surfaces) > 1 and any(params.get(key) is not None for key in ("ct_transfer_x", "ct_transfer_y", "ct_ab_x", "ct_ab_y")):
            errors.append("Multi-surface mode requires default drift transport (ct_transfer/ct_ab must be null).")
    if errors:
        print("Invalid input:\n  " + "\n  ".join(dict.fromkeys(errors)))
        return 2

    saver = JL.ResultSaver(output_root)
    saver.json({"folder": folder, "parameters": params}, "parameters_CT", description="Parameters used")
    saver.table(runs, "runs", description="Runs and initial phases used")

    def progress(payload):
        print(f"[{payload.get('current', 0)}/{payload.get('total', 1)}] {payload.get('status', payload.get('file', ''))}", flush=True)

    run = JL.run_logged(SL.run_analysis_surfaces, folder, runs, params, MyLib, progress)
    JL.save_run_logs(saver, run)
    if run["success"]:
        batch = run["result"]
        items = batch.get("surfaces") or [{"z_mm": params["ct_z_mm"], "output": batch}]
        status_rows = []
        for item in items:
            output = item["output"]
            summary = zip_bytes = None
            if output.get("success"):
                summary = SL.build_summary_metrics_CT(output["result"])
                zip_bytes = SL.build_CT_export(output["result"])
            JL.save_results_CT_surface(output, saver, JL.surface_folder_name(item["z_mm"]), summary, zip_bytes, MyLib)
            status_rows.append({"z_mm": item["z_mm"], "success": output.get("success"),
                                "elapsed_seconds": output.get("elapsed_seconds")})
        saver.table(pd.DataFrame(status_rows), "scoring_surfaces_status", description="Success and time of each surface")
        if batch.get("multi_surface"):
            saver.file(SL.build_CT_surfaces_export(batch), "CT_all_surfaces.zip", description="Results of all scoring surfaces (ZIP)")
        run["success"] = bool(batch.get("success", all(row["success"] for row in status_rows)))
    return JL.finish_job(saver, run)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "config.json"))