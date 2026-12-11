"""Run the TABLE-ONLY analysis of the INTERMEDIATE-ENERGY cases and save the scatterers table (.csv).

Usage (from the repository root):
    python job_intermediate_energies.py input_intermediate_energies.json

It scans `root_dir/PROTON/p***mm` and `root_dir/CARBON/c***mm`; for every case it reads the FLUKA input (BEAM card)
and the vacuum/air output files (.23 or .23.gz), runs the light analysis and concatenates the results.
The input file says where the data are (`root_dir`), where to save the results (`output_dir`) and the parameters.
The number of scoring surfaces N (>= 1) is the length of `positions_scoring`; the table has one row per surface,
named by `contribution_names` (default: "Material before surface 1", "Material between surface 1 and 2", ...) and
measured in the run given by `contribution_sources` ("vacuum" by default, or "air").

Saved in `output_dir`:
  * all_scatterer_table.csv        all successful cases, one long table (only if every planned case succeeded)
  * all_scatterer_table.partial.csv  same, but incomplete: written only if `allow_partial` is true
  * cases_table.csv, errors.csv    status of every case/configuration and the errors
  * scoring_surfaces_and_contributions.csv   the surfaces, the named contributions and their source runs
  * parameters_used.json, prints_stdout.txt, traceback.txt (if it failed), saved_files.csv
Exit code: 0 ok, 1 incomplete or failed, 2 invalid input.
"""
import logging
import sys

import matplotlib

matplotlib.use("Agg")  # no windows (the job can run on a cluster)

from lib import JobLib as JL
from lib import MyLib


def positive_int_or_none(config: dict, key: str):
    """Value of an optional key that must be a positive integer.

    Args:
        config: Configuration dict.
        key: Name of the key.

    Returns:
        The integer, or None if the key is missing or null. Exits with a message if the value is not valid.
    """
    value = config.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SystemExit(f"{key} must be a positive integer or null.")
    return value


def main(config_path: str) -> int:
    """Read the input file, check it, run `MyLib.run_whole_all_energies` and save the tables.

    Args:
        config_path: Path of the input .json file.

    Returns:
        Exit code: 0 ok, 1 incomplete or failed, 2 invalid input.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    config = JL.load_config(config_path)
    JL.require_keys(config, ["root_dir", "output_dir", "parameters"])
    root_dir = JL.as_path(config["root_dir"])
    errors = JL.check_files(root_folder=root_dir)
    if errors:
        print("Invalid input:\n  " + "\n  ".join(errors))
        return 2

    only = config.get("only")
    n_rows = positive_int_or_none(config, "nRows")
    expected = positive_int_or_none(config, "expected_configurations")
    stop_on_error = bool(config.get("stop_on_error", False))
    allow_partial = bool(config.get("allow_partial", False))
    params = dict(config["parameters"])
    errors = JL.check_surface_settings(params, MyLib)  # any number N >= 1 of scoring surfaces
    if errors:
        print("Invalid input:\n  " + "\n  ".join(errors))
        return 2
    params["nRows"] = n_rows  # rows to read per file; null = all (use a small number for quick tests)
    params["only"] = only     # one case folder name such as "p030mm" (or "p030"); null = all cases

    saver = JL.ResultSaver(config["output_dir"])
    saver.json({"root_dir": str(root_dir), "only": only, "nRows": n_rows, "stop_on_error": stop_on_error,
                "expected_configurations": expected, "allow_partial": allow_partial, "parameters": params},
               "parameters_used", description="Input folder, options and parameters used")
    JL.save_surface_setup(saver, params, MyLib)

    def progress(payload):
        print(f"[{payload.get('current', 0)}/{payload.get('total', 1)}] {payload.get('status', '')} "
              f"{payload.get('case_folder', '')} {payload.get('configuration', '')}".rstrip(), flush=True)

    run = JL.run_logged(MyLib.run_whole_all_energies, root_dir, params, library_module=MyLib,
                        continue_on_error=not stop_on_error, progress_callback=progress)
    JL.save_run_logs(saver, run)
    if not run["success"]:
        return JL.finish_job(saver, run)

    summary = run["result"]
    saver.table(summary["cases_table"], "cases_table", description="Status of every case and configuration")
    saver.table(summary["errors"], "errors", description="Errors of failed cases or configurations")
    failed = not summary["errors"].empty
    if expected is not None and (summary["planned_configurations"] != expected or summary["successful_configurations"] != expected):
        print(f"Expected {expected} configurations; planned={summary['planned_configurations']}, "
              f"successful={summary['successful_configurations']}")
        failed = True
    table = summary["all_scatterer_table"]
    if table.empty:
        print("No successful table to save.")
        failed = True
    elif failed and not allow_partial:
        print("Incomplete batch: the combined CSV was NOT written (set allow_partial to save a partial one).")
    else:
        name = "all_scatterer_table.partial" if failed else "all_scatterer_table"
        saver.table(table, name, description=f"Scatterers table: {len(table)} rows from "
                                             f"{summary['successful_configurations']} configurations")
    run["success"] = not failed
    return JL.finish_job(saver, run)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "input_intermediate_energies.json"))