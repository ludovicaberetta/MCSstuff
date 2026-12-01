# Beam analysis through scatterers: FLUKA post-processing, Streamlit apps and command-line jobs

This repository contains the code to analyse FLUKA simulation outputs of a proton / carbon-ion beam crossing the
scatterers of a beam line (vacuum window, nozzle, air, ripple filters). From the particle-by-particle output
files it reconstructs the beam (phase-space distributions, Twiss parameters, scattering contributions of each
element, equivalent thicknesses) and, in the CT analysis, reconstructs the transverse beam distribution with
inverse-Radon tomography.

Four analyses are available. Each one can be run **from a Streamlit web page** (interactive) or **from the command
line with a job and a JSON input file** (batch, reproducible, usable on a cluster).

| Analysis | What it does | Input | Streamlit page | Job | Launcher |
|---|---|---|---|---|---|
| Parallel beam | Compares a vacuum run and an air run of a parallel beam; separates the contribution of the air and of the other scatterers | 2 files (vacuum, air) | `streamlit_main.py` | `job_parallel.py` | `RunMe_parallel.sh` |
| Matched beam | Reconstructs the beam optics and the scattering from a single simulation file with a matched (focused) beam, using a scatterer table | 1 file + scatterer table | `streamlit_main_simulations.py` | `job_simulations.py` | `RunMe_simulations.sh` |
| CT / bar of charge | Computes sinograms and CT reconstructions of the source (rotated bar or Gaussian), in four branches: measured, configured scattering, fitted Gaussian, intrinsic bar | folder of runs with different initial phases | `streamlit_main_CT.py` | `job_CT.py` | `RunMe_CT.sh` |
| Intermediate energies | Light, table-only batch: for every energy case (PROTON/p***mm, CARBON/c***mm) it writes the table with the parameters of the scatterers (no plots) | folder with all energy cases | none | `job_intermediate_energies.py` | `RunMe_intermediate.sh` |

---

## 1. Repository structure

```
.
├── README.md
├── lib/
│   ├── MyLib.py            scientific library (all the calculations)
│   ├── StreamlitLib.py     support code for the Streamlit pages (defaults, validation, run wrappers, exports)
│   └── JobLib.py           support code for the jobs (input reading, running, saving of every result)
└── templates/
    ├── StreamlitMains/
    │   ├── streamlit_main.py              parallel-beam page
    │   ├── streamlit_main_simulations.py  matched-beam page
    │   └── streamlit_main_CT.py           CT / bar-of-charge page
    └── JobAndInputs/
        ├── job_parallel.py                  input_parallel.json                  RunMe_parallel.sh
        ├── job_simulations.py               input_simulations.json               RunMe_simulations.sh
        ├── job_CT.py                        input_CT.json                        RunMe_CT.sh
        └── job_intermediate_energies.py     input_intermediate_energies.json     RunMe_intermediate.sh
```

The files in `templates/` are **templates**: copy them (especially the `input_*.json` files) and edit the copy
with your own paths and parameters. Keep your data and your results outside the repository.

All the code is meant to be launched **from the repository root** (the folder that contains `lib/` and `templates/`).
An empty file `lib/__init__.py` is recommended, so that `lib` is always imported as a package.

---

## 2. Requirements

- Python 3.9 or newer.
- Required packages: `numpy`, `pandas`, `scipy`, `matplotlib`, `plotly`, `streamlit` (Streamlit pages) and `landaupy`
  (Landau-Gauss fits of the energy loss).
- Optional: `scikit-learn` (robust ellipse cut; without it a simpler estimator is used) and `kaleido`
  (needed only to save the 3D plots of the jobs as `.png`; the interactive `.html` is always saved).

```bash
pip install numpy pandas scipy matplotlib plotly streamlit landaupy scikit-learn kaleido
```

The FLUKA output files are **not** part of the repository.

---

## 3. The three libraries (`lib/`)

### 3.1 `MyLib.py` - scientific library

All the physics and the data analysis. It does not depend on the interfaces. Main entry points:

| Function | Used by | What it does |
|---|---|---|
| `run_whole(file_vacuum, file_air, constant_parameters)` | parallel page / job | Full parallel-beam analysis: cleaning cuts, histograms and fits, Twiss parameters, direct and inverse methods for the scattering, comparison vacuum/air. Returns a dict of figures, frames and tables |
| `run_whole_simulations(file, constant_parameters)` | matched page / job | Full matched-beam analysis with the scatterer table |
| `run_CT(folder, runs, params, progress_callback, library_module)` | CT page / job | Sinograms and CT reconstruction of one scoring surface |
| `run_whole_bar_of_charge(file, constant_parameters)` | CT page | Bar-of-charge histogram analysis of one file |
| `run_whole_all_energies(root_dir, base_parameters)` | intermediate-energies job | Table-only batch over all energy cases |
| `run_whole_scatterers_only(file_vacuum, file_air, constant_parameters)` | intermediate-energies job | Table-only analysis of one case: returns only `export_table_scatterers` |
| `get_beam_preset(particle_type, energy_level)`, `default_scatterer_table(particle_type, energy_level)` | matched page / job, CT | Calibrated beam presets and default scatterer tables (section 6) |

The library contains the light table-only analysis (used for the intermediate energies) next to the complete
one. Functions of the light analysis that have the same name as a function of the complete analysis but a different
behaviour carry the suffix **`_light`** (for example `load_data_light`, `make_auto_binning_from_dataframe_light`,
`ellipse_cut_light`, `apply_dataset_cleaning_cut_light`), so that both versions live in the same file without
overwriting each other. The light analysis needs `histogram_n_bins` in its parameters (common number of bins).

### 3.2 `StreamlitLib.py` - support for the Streamlit pages

It contains no physics. For each analysis it provides the default parameters, the checks of the inputs, the function
that runs the analysis capturing the printed text and the errors, and (CT) the figure builders and the ZIP exports.
It merges what used to be three separate modules; names that existed in more than one of them are distinguished by a
suffix:

| Suffix | Analysis | Examples |
|---|---|---|
| none | parallel beam | `get_default_parameters`, `validate_inputs`, `run_analysis` |
| `_simulations` | matched beam | `get_default_parameters_simulations`, `validate_inputs_simulations`, `run_analysis_simulations` |
| `_CT` | CT / bar of charge | `get_default_parameters_CT`, `validate_inputs_CT`, `run_analysis_CT`, `build_summary_metrics_CT` |

The file is divided into three sections with the same order. It does not import Streamlit, so its functions can
also be used from scripts and jobs.

### 3.3 `JobLib.py` - support for the jobs

Everything the jobs need and that the Streamlit pages do on screen:

- reading and checking the JSON input (`load_config`, `require_keys`, `check_files`);
- running an analysis while keeping a copy of what it prints (`run_logged`);
- `ResultSaver`, which writes figures, tables, texts and files in the output folder and keeps an index;
- `save_results_parallel`, `save_results_simulations`, `save_results_CT_surface`: they save **everything the
  corresponding Streamlit page shows** in its Results and Export tabs.

---

## 4. Streamlit pages (`templates/StreamlitMains/`)

Each page has a sidebar with all the inputs and four or five tabs (inputs / run / results / export). Every input is
described by a comment placed just above it in the code. The pages do not save anything automatically: results are
shown on screen and downloaded from the Export tab.

Start a page from the repository root:

```bash

python -m streamlit run /Users/ludovicaberetta/Desktop/TESI_M/MCSstuff_copia/templates/StreamlitMains/streamlit_main.py              # parallel beam
python -m streamlit run /Users/ludovicaberetta/Desktop/TESI_M/MCSstuff_copia/templates/StreamlitMains/streamlit_main_simulations.py  # matched beam
python -m streamlit run /Users/ludovicaberetta/Desktop/TESI_M/MCSstuff_copia/templates/StreamlitMains/streamlit_main_CT.py           # CT / bar of charge
```

Streamlit opens the page in the browser (by default at `http://localhost:8501`). To keep two pages open at the same
time use another port, e.g. `--server.port 8502`.

If Python reports `No module named 'lib'`, start the page with the repository root on the Python path:

```bash
PYTHONPATH=. python -m streamlit run templates/StreamlitMains/streamlit_main.py
```

| Page | Inputs | Tabs |
|---|---|---|
| `streamlit_main.py` | particle, vacuum file, air file, ripple filters, cleaning cut, tolerance, energies, initial beam size and angles, `z0`, charge, scoring surfaces | Main, Run, Results (histograms, distributions, 3D phase space, evolution, Twiss, ellipses, comparisons, tables, spatial validation), Export (scatterers table .csv) |
| `streamlit_main_simulations.py` | beam preset (particle and energy level), file, cleaning cut, energies, beam size, source Twiss parameters, `z0`, charge, scoring surfaces, scatterer table | Scatterers, Run, Results, Export (any returned table as .csv) |
| `streamlit_main_CT.py` | simulation folder, scoring surfaces, source model per plane, joint cut, bar-fit options, file format, Twiss parameters, advanced JSON, Radon filter, list of runs and phases, scatterer table | Files, Scatterers, Run, Results (nine static figures, interactive 3D CT, diagnostics, logs), Export (ZIP and parameters) |

---

## 5. Command-line jobs (`templates/JobAndInputs/`)

A job reads a JSON input file, checks it, runs the analysis and saves everything to an output folder chosen by the
user. The parameters not written in the JSON take the default values of `StreamlitLib` (the same as the Streamlit
pages; see section 6). Every JSON has a `_help` section that explains each key.

### 5.1 Running a job

Each analysis has its own launcher, `RunMe_<analysis>.sh`, placed next to its job and its input file. A launcher
works from any folder; it moves to the repository root, puts it on the Python path and starts the job with the
input file of the same folder (or with another JSON given as argument). Relative paths written inside the JSON are
relative to the repository root.

```bash
chmod +x templates/JobAndInputs/RunMe_*.sh        # only the first time

templates/JobAndInputs/RunMe.sh
templates/JobAndInputs/RunMeSimulations.sh
templates/JobAndInputs/RunMeCT.sh
templates/JobAndInputs/RunMeIntermediateEnergies.sh

templates/JobAndInputs/RunMeCT.sh /path/to/InputCT.json     # with your own copy of the input file
```

Every launcher contains a commented line to activate your Python environment (conda / miniforge): edit it for your
machine or cluster.

A job can also be started directly, from the repository root (always give the input file; `PYTHONPATH=.` lets
Python find `lib`):

```bash
PYTHONPATH=. python templates/JobAndInputs/Job.py templates/JobAndInputs/Input.json
```

The exit code of a job (and of its launcher) is `0` if everything went well, `1` if the analysis failed or is
incomplete, `2` if the input is not valid (missing file, wrong parameter...).

### 5.2 Input files

| Job | Keys of the JSON (`parameters` = only what differs from the defaults) |
|---|---|
| `Job.py` | `file_vacuum`, `file_air`, `output_dir`, `particle_type` (`"carbon ion"` / `"proton"`), `parameters` |
| `JobS.py` | `file`, `output_dir`, `particle_type`, `energy_level` (`"minimum"` / `"maximum"`), `scatterer_table` (`"default"`, a .csv path or a list of rows), `parameters` |
| `JobCT.py` | `folder`, `output_dir`, `particle_type`, `energy_level` (optional), `runs` (folder scan with a file pattern and a phase regex, or a CSV manifest), `scoring_surfaces_mm`, `scatterer_table`, `parameters` |
| `JobIntermediateEnergies.py` | `root_dir` (with `PROTON/` and `CARBON/`), `output_dir`, `only` (one case, e.g. `"p030mm"`), `nRows` (quick tests), `stop_on_error`, `expected_configurations`, `allow_partial`, `parameters` (full set: columns, scoring surfaces, tolerance, `histogram_n_bins`, cut, physical constants) |

The scatterer table has the columns `component, name, kind, z_mm, z_start_mm, z_end_mm, sigma_xp, sigma_yp`
(see section 6.2 for the meaning of each column and the default tables).
For the intermediate energies the beam energy, particle, charge and ripple-filter flag are not in the JSON: they are
read for each case from the folder name (`p030mm`, `c270mm`) and from the FLUKA input file (BEAM card).

### 5.3 What a job saves in `output_dir`

All results are saved with descriptive names (never with anonymous numbers):

- **Figures** as `.png`, e.g. `vacuum_histograms_surface_-96.0cm.png`, `air_twiss_evolution.png`,
  `vacuum_vs_air_comparison_statistics.png`. 3D plots are saved as `.html` (interactive) and, with `kaleido`
  installed, also as `.png`.
- **Tables** as `.csv` (in a `tables/` sub-folder for the parallel and matched analyses).
- **Logs**: `prints_stdout.txt`, `standard_error.txt`, `traceback.txt` if the analysis failed.
- **Parameters actually used**: `parameters_used.json` (`parameters_CT.json` for the CT).
- **`saved_files.csv`**: index of every file that was written; `save_warnings.txt` if something could not be saved.

Specific to each job:

- **CT**: one sub-folder per scoring surface (`surface_z_-960mm/`, ...) with the static figures
  (`sinograms_before.png`, `reconstructions_fit.png`, `sigma_vs_phase.png`, ...), `CT_density_four_branches.html/.png`,
  `summary_metrics.csv`, diagnostic tables and `CT_four_branches_results.zip`; in `output_dir` also
  `CT_all_surfaces.zip`, `runs.csv` and `scoring_surfaces_status.csv`. If one surface fails, the others are saved.
- **Intermediate energies**: `all_scatterer_table.csv` (written only if every planned case succeeded; with
  `allow_partial` an incomplete one is written as `all_scatterer_table.partial.csv`), `cases_table.csv` and `errors.csv`.

---

## 6. Reference values for the input files

This section lists the values to write (or to leave at the default) in the `input_*.json` files: the four beam
presets, the four default scatterer tables and the cleaning cuts with their parameters.

### 6.1 Beam presets: the four energies

The matched-beam analysis and the CT analysis (and the Streamlit pages) use four calibrated presets, chosen with
`particle_type` and `energy_level`. The kinetic energy is the **total energy per particle** in MeV (for carbon it
is per ion, not per nucleon).

| `particle_type` | `energy_level` | Case | `kinetic_energy` [MeV] | Per nucleon | `rest_energy` [MeV] | Charge `z` |
|---|---|---|---|---|---|---|
| `"carbon ion"` | `"minimum"` | C030 | 1382.76 | 115.23 MeV/u | 11174.8638 | 6 |
| `"carbon ion"` | `"maximum"` | C270 | 4786.08 | 398.84 MeV/u | 11174.8638 | 6 |
| `"proton"` | `"minimum"` | P030 | 62.73 | 62.73 MeV | 938.272 | 1 |
| `"proton"` | `"maximum"` | P320 | 228.57 | 228.57 MeV | 938.272 | 1 |

Where each value is used:

- **Matched beam** (`job_simulations.py`): `particle_type` and `energy_level` set the kinetic energy, the rest
  energy, the charge and (with `"scatterer_table": "default"`) the scatterer table. If you change `kinetic_energy`
  in `parameters`, the scattering sigmas are **not** recomputed: check the table.
- **CT** (`job_CT.py`): without `energy_level` the default kinetic energy is the **maximum** one of the species
  (4786.08 or 228.57 MeV); with `energy_level` it is the one of the preset. Rest energy and charge always follow
  `particle_type`. `scatterer_table: "default"` uses the table of the chosen preset.
- **Parallel beam** (`job_parallel.py`): there is no energy level; the defaults are the **maximum** preset of the
  species (carbon 4786.08 MeV, proton 228.57 MeV). Write `rest_energy`, `kinetic_energy` and `z` in `parameters`
  to change them.
- **Intermediate energies**: nothing to write; energies come from the FLUKA input file of each case (BEAM card,
  GeV per nucleon for carbon, multiplied by 12 to get the total energy).

### 6.2 Default scatterer tables

`"scatterer_table": "default"` loads one of the four tables below (the same one the Streamlit page loads when the
preset is selected). All four have the same geometry: vacuum window at z = -1093.0 mm, nozzle between -925.5 and
-705.5 mm, and two layers of air (from the window to the nozzle and from the nozzle to z = 1000.0 mm).

Columns:

| Column | Meaning |
|---|---|
| `component` | `vacuum_window`, `nozzle`, `air` or `ripple_filters`. It must be listed in `selected_scatterers` to be used |
| `name` | Free label of the row (for `air` it distinguishes the two layers) |
| `kind` | `point`: a single kick at `z_mm`; `distributed_total`: total angular sigma spread over `z_start_mm`..`z_end_mm`; `distributed_rate`: sigma per unit length (mrad/sqrt(mm)) over `z_start_mm`..`z_end_mm` |
| `z_mm` | Position of a `point` scatterer [mm] (empty for distributed ones) |
| `z_start_mm`, `z_end_mm` | Extent of a distributed scatterer [mm] (empty for `point`) |
| `sigma_xp`, `sigma_yp` | Angular scattering sigma in x' and y' [mrad] (mrad/sqrt(mm) for `distributed_rate`) |

A dash (-) in the tables below means an empty cell: in a `.csv` leave it empty, in the JSON write `null`.
Default `selected_scatterers`: `["vacuum_window", "nozzle", "air"]` (the ripple filters have no default row: add one
with `component: "ripple_filters"` and the same columns if the simulation contains them).

**Carbon ion, minimum energy (C030)**

| component | name | kind | z_mm | z_start_mm | z_end_mm | sigma_xp | sigma_yp |
|---|---|---|---|---|---|---|---|
| vacuum_window | vacuum_window | point | -1093.0 | - | - | 1.479722 | 1.450183986 |
| nozzle | nozzle | distributed_total | - | -925.5 | -705.5 | 2.055327313 | 2.00752212 |
| air | air_before_nozzle | distributed_rate | - | -1093.0 | -925.5 | 0.01593306 | 0.01592528 |
| air | air_after_nozzle | distributed_rate | - | -705.5 | 1000.0 | 0.01593306 | 0.01592528 |

**Carbon ion, maximum energy (C270)**

| component | name | kind | z_mm | z_start_mm | z_end_mm | sigma_xp | sigma_yp |
|---|---|---|---|---|---|---|---|
| vacuum_window | vacuum_window | point | -1093.0 | - | - | 0.4678828316730354 | 0.4672744701292667 |
| nozzle | nozzle | distributed_total | - | -925.5 | -705.5 | 0.6441817047498712 | 0.6419608591267358 |
| air | air_before_nozzle | distributed_rate | - | -1093.0 | -925.5 | 0.0159645 | 0.01595263 |
| air | air_after_nozzle | distributed_rate | - | -705.5 | 1000.0 | 0.0159645 | 0.01595263 |

**Proton, minimum energy (P030)**

| component | name | kind | z_mm | z_start_mm | z_end_mm | sigma_xp | sigma_yp |
|---|---|---|---|---|---|---|---|
| vacuum_window | vacuum_window | point | -1093.0 | - | - | 4.812050064 | 4.812131544 |
| nozzle | nozzle | distributed_total | - | -925.5 | -705.5 | 6.940387595 | 6.952489547 |
| air | air_before_nozzle | distributed_rate | - | -1093.0 | -925.5 | 0.17369062 | 0.17377154 |
| air | air_after_nozzle | distributed_rate | - | -705.5 | 1000.0 | 0.17369062 | 0.17377154 |

**Proton, maximum energy (P320)**

| component | name | kind | z_mm | z_start_mm | z_end_mm | sigma_xp | sigma_yp |
|---|---|---|---|---|---|---|---|
| vacuum_window | vacuum_window | point | -1093.0 | - | - | 1.354664158 | 1.355692539 |
| nozzle | nozzle | distributed_total | - | -925.5 | -705.5 | 1.914622214 | 1.912862087 |
| air | air_before_nozzle | distributed_rate | - | -1093.0 | -925.5 | 0.04632665 | 0.04624164 |
| air | air_after_nozzle | distributed_rate | - | -705.5 | 1000.0 | 0.04632665 | 0.04624164 |

Example of a custom table written in the JSON (a `point` row and a `distributed_total` row):

```json
"scatterer_table": [
  {"component": "vacuum_window", "name": "vacuum_window", "kind": "point", "z_mm": -1093.0,
    "z_start_mm": null, "z_end_mm": null, "sigma_xp": 0.4679, "sigma_yp": 0.4673},
  {"component": "nozzle", "name": "nozzle", "kind": "distributed_total", "z_mm": null,
    "z_start_mm": -925.5, "z_end_mm": -705.5, "sigma_xp": 0.6442, "sigma_yp": 0.6420}
]
```

The value can also be the path of a `.csv` file with the same columns.

### 6.3 Cleaning cuts

A cut selects the particles used by the analysis. Write only the parameters of the chosen mode: the others are
ignored. Percentiles must satisfy `0 <= min < max <= 100`; a peak fraction must satisfy `0 < value < 1`.

| Mode | What it does | Parameters | Default |
|---|---|---|---|
| `ellipse` | Keeps the particles inside the phase-space ellipses in x-x' **and** y-y' (robust estimate of centre and covariance); the ellipse is defined by a fraction of the peak density | `ellipse_peak_fraction` | see the table below |
| `theta` | Keeps the particles whose polar angle theta lies between two percentiles | `theta_percentile_min`, `theta_percentile_max` | 0 and 99 |
| `angle_percentile` | Independent percentile cuts: x' and y' use the angle percentiles; theta uses the theta percentiles; the energy loss uses fixed percentiles 0 and 99 (`energy_percentile_min/max`, library values). In the complete analysis each variable has its own population; in the light (intermediate-energies) analysis one common population is cut in x' and y' | `angle_percentile_min`, `angle_percentile_max` (and `theta_percentile_min/max` for theta) | 0 and 99 |

How the mode is chosen and its starting values in each job:

| Job | Key of the mode | Allowed values | Starting values |
|---|---|---|---|
| `job_parallel.py`, `job_simulations.py` | `cleaning_cut_mode` | `ellipse`, `theta`, `angle_percentile` | `ellipse`; `ellipse_peak_fraction` 0.001; theta percentiles 0 / 99; angle percentiles 0 / 99 |
| `job_CT.py` | `ct_cut_mode` | `none`, `angle_percentile`, `theta`, `ellipse` | `angle_percentile` with 1 / 99; theta percentiles 0 / 99; `ellipse_peak_fraction` 0.01. The selection is always **joint**: the same particles are used in the x and y planes (`ct_cut_scope: "joint"`) |
| `job_intermediate_energies.py` | `cleaning_cut_mode` | `ellipse`, `theta`, `angle_percentile` | If a value is missing the analysis uses `ellipse`, `ellipse_peak_fraction` 0.1, percentiles 0 / 99. The example input file uses `theta` with 0 / 98 |

Notes:

- The key of the ellipse cut is **`ellipse_peak_fraction`**. The key `ellipse_cut` that appears among the defaults of
  the parallel-beam analysis is not read by the cut.
- A smaller `ellipse_peak_fraction` keeps more particles. It is the fraction of the peak density, **not** the
  fraction of retained particles.
- In the CT job the mode `none` applies no cut to the CT; the bar-of-charge histogram analysis always needs a cut
  and asks for one.
- Example (matched beam, theta cut): 
  `"parameters": {"cleaning_cut_mode": "theta", "theta_percentile_min": 0.0, "theta_percentile_max": 98.0}`
  `"parameters": {"cleaning_cut_mode": "angle", "angle_percentile_min": 2.0, "angle_percentile_max": 98.0}`

### 6.4 Other parameters you will often write

| Key | Meaning | Default |
|---|---|---|
| `positions_scoring` | z of the scoring surfaces [cm] (parallel, matched, intermediate energies); the intermediate-energies analysis needs exactly four, increasing | `[-96.0, -60.0, 0.0, 100.0]` |
| `tolerance` | Maximum distance [cm] between a particle row and the nominal surface | 0.5 (the CT uses `ct_tolerance_mm`, 0.01 mm) |
| `scoring_surfaces_mm` | z of the CT surfaces [mm] (CT job) | no default (e.g. `[-960, -600, 0, 1000]`) |
| `ripple_filters` | `true` if the ripple filters are in the beam line | `false` |
| `FWHM_0` (parallel) / `FWHM_0_x`, `FWHM_0_y` (matched) | Initial beam FWHM at `z0` [mm] | 15.0 / 9.725 |
| `sigma_0_angle`, `sigma_0_theta` | Initial angular spreads [mrad] | 0.0 |
| `z0` | Position of the source plane [mm] | -1200 |
| `twiss_alpha_x/y`, `twiss_beta_x/y`, `twiss_emittance_x/y`, `twiss_reference_z_mm` | Source Twiss parameters (matched and CT); beta in m, emittance in mm mrad | 1.2, 12.2, 1.4 at -6000 mm |
| `histogram_n_bins` | Common number of histogram bins (intermediate energies); integer >= 2 | 200 in the example input |

---

## 7. Typical workflows

1. **Explore interactively**: start a Streamlit page, load the files, adjust the parameters, inspect the results,
   download what you need.
2. **Reproducible run**: copy the `input_*.json` of the analysis, write the paths and the parameters found with the
   page (values in section 6), run the job with its `RunMe_<analysis>.sh`; the output folder contains the results,
   the logs and the parameters used.
3. **Many energies**: fill `input_intermediate_energies.json` and run `RunMe_intermediate.sh` (also on a cluster).

## 8. Troubleshooting

| Message | Cause and solution |
|---|---|
| `ModuleNotFoundError: No module named 'lib'` | Launch from the repository root and/or use `PYTHONPATH=.` (see sections 4 and 5.1) |
| `Invalid input: ... file not found` | A path in the JSON is wrong; relative paths start from the repository root when using a `RunMe_*.sh` launcher |
| `Permission denied` when starting a launcher | Run `chmod +x templates/JobAndInputs/RunMe_*.sh` |
| `png of the 3D plot: install 'kaleido'` (in `save_warnings.txt`) | Install `kaleido`; the interactive `.html` was saved anyway |
| `Missing scientific-library function: ...` | `MyLib.py` lacks a function required by the analysis; check that the library is complete |
| `Scatterer table error: ...` | A row of `scatterer_table` is not valid; compare it with the default tables of section 6.2 |
