"""Run the MATCHED-BEAM analysis (one simulation file) from the command line and save all the results.

Usage (from the repository root):
    python job_simulations.py input_simulations.json

The input file `input_simulations.json` says where the simulation file is (`file`), where to save the results
(`output_dir`), the beam preset (`particle_type`, `energy_level`), the scatterer table and the parameters that
differ from the defaults. Everything the Streamlit page shows in its Results and Export tabs is written to
`output_dir`: figures as .png, tables as .csv, logs, the parameters used and an index `saved_files.csv`.
"""
import sys

import matplotlib

matplotlib.use("Agg")  # no windows: figures are only saved

import pandas as pd

from lib import JobLib as JL
from lib import MyLib
from lib import StreamlitLib as SL


def main(config_path: str) -> int:
    """Read the input file, check it, run `MyLib.run_whole_simulations` and save the results.

    Args:
        config_path: Path of the input .json file.

    Returns:
        Exit code: 0 ok, 1 analysis failed, 2 invalid input.
    """
    config = JL.load_config(config_path)
    JL.require_keys(config, ["file", "output_dir"])
    file = str(JL.as_path(config["file"]))

    particle_type = config.get("particle_type", "carbon ion")
    energy_level = config.get("energy_level", "maximum")
    params = SL.get_default_parameters_simulations(particle_type, energy_level, library_module=MyLib)
    params.update(config.get("parameters", {}))
    JL.apply_cut_defaults(params)
    surface_errors = JL.check_surface_settings(params, MyLib)  # any number N >= 1 of scoring surfaces
    table_setting = config.get("scatterer_table", "default")
    if table_setting != "default":
        params["scatterer_table"] = JL.table_from_config(table_setting, SL.SCATTERER_COLUMNS_simulations)

    errors = surface_errors + JL.check_files(file=file)
    errors += SL.validate_inputs_simulations(file, params)
    try:
        MyLib.validate_scatterer_table(pd.DataFrame(params["scatterer_table"]))
    except ValueError as exc:
        errors.append(f"Scatterer table error: {exc}")
    if errors:
        print("Invalid input:\n  " + "\n  ".join(errors))
        return 2

    saver = JL.ResultSaver(config["output_dir"])
    saver.json({"file": file, "parameters": params}, "parameters_used", description="Input file and parameters used")
    JL.save_surface_setup(saver, params, MyLib)

    def analysis():
        MyLib.constant_parameters = params  # same as the Streamlit page does before running
        return MyLib.run_whole_simulations(file, params)

    run = JL.run_logged(analysis)
    JL.save_run_logs(saver, run)
    if run["success"] and isinstance(run["result"], dict):
        JL.save_results_simulations(run["result"], saver)
    return JL.finish_job(saver, run)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "input_simulations.json"))