"""Run the PARALLEL-BEAM analysis (vacuum run + air run) from the command line and save all the results.

Usage (from the repository root):
    python job_parallel.py input_parallel.json

The input file `input_parallel.json` says where the two input files are (`file_vacuum`, `file_air`), where to save
the results (`output_dir`) and which parameters differ from the defaults. Everything the Streamlit page shows in
its Results and Export tabs is written to `output_dir`: figures as .png, tables as .csv, logs, the parameters
used and an index `saved_files.csv`.
"""
import sys

import matplotlib

matplotlib.use("Agg")  # no windows: figures are only saved

from lib import JobLib as JL
from lib import MyLib
from lib import StreamlitLib as SL


def main(config_path: str) -> int:
    """Read the input file, check it, run `MyLib.run_whole` and save the results.

    Args:
        config_path: Path of the input .json file.

    Returns:
        Exit code: 0 ok, 1 analysis failed, 2 invalid input.
    """
    config = JL.load_config(config_path)
    JL.require_keys(config, ["file_vacuum", "file_air", "output_dir"])
    file_vacuum = str(JL.as_path(config["file_vacuum"]))
    file_air = str(JL.as_path(config["file_air"]))

    params = SL.get_default_parameters(config.get("particle_type", "carbon ion"))
    params.update(config.get("parameters", {}))
    JL.apply_cut_defaults(params)

    errors = JL.check_files(file_vacuum=file_vacuum, file_air=file_air)
    errors += SL.validate_inputs(file_vacuum, file_air, params)
    if errors:
        print("Invalid input:\n  " + "\n  ".join(errors))
        return 2

    saver = JL.ResultSaver(config["output_dir"])
    saver.json({"file_vacuum": file_vacuum, "file_air": file_air, "parameters": params}, "parameters_used",
               description="Input files and parameters used")

    def analysis():
        MyLib.constant_parameters = params  # same as the Streamlit page does before running
        return MyLib.run_whole(file_vacuum, file_air, params)

    run = JL.run_logged(analysis)
    JL.save_run_logs(saver, run)
    if run["success"]:
        JL.save_results_parallel(run["result"], saver, MyLib)
    return JL.finish_job(saver, run)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "input_parallel.json"))