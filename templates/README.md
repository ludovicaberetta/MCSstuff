# Templates: Streamlit pages, jobs and input files

This folder contains what you can copy and edit to run an analysis: the three Streamlit pages and, for each analysis,
a folder with a job, its `config.json` input file and a launcher. The general description of the repository is in
[`../README.md`](../README.md).

```
templates/
├── README.md                          this file
├── Jobs/
│   ├── ScatterersCharacterization/    config.json  job.py  job.sh     vacuum vs air, parallel beam
│   ├── ValidationMatchedBeam/         config.json  job.py  job.sh     matched beam, one file
│   ├── BarOfCharge/                   config.json  job.py  job.sh     CT / bar of charge
│   └── IntermediateEnergies/          config.json  job.py  job.sh     table for all the energies
└── Streamlit/
    ├── main.py                        scatterers characterization
    ├── main_simulations.py            validation, matched beam
    └── main_CT.py                     bar of charge (CT)
```

The libraries used by all of them are in `../lib/` (`MyLib.py`, `StreamlitLib.py`, `JobLib.py`). The scripts to run the
simulations on the cluster are in `../tools/` (`condor.sub`; a `RunMe.sh` that runs the same bar-of-charge simulation
changing the phases will be added there).

---

## 1. Streamlit pages (`Streamlit/`)

Each page has a sidebar with all the inputs and four or five tabs (inputs / run / results / export). Every input is
described by a comment placed just above it in the code. The pages do not save anything automatically: results are
shown on screen and downloaded from the Export tab.

Start a page from the repository root:

```bash
python -m streamlit run templates/Streamlit/main.py              # scatterers characterization
python -m streamlit run templates/Streamlit/main_simulations.py  # validation, matched beam
python -m streamlit run templates/Streamlit/main_CT.py           # bar of charge (CT)
```

Streamlit opens the page in the browser (default `http://localhost:8501`); use `--server.port 8502` to keep two pages
open. Streamlit puts the folder of the script, not the repository root, on the Python path. If you see
`No module named 'lib'`, either start the page with the root on the path:

```bash
PYTHONPATH=. python -m streamlit run templates/Streamlit/main.py
```

or add these lines at the top of each page, before `from lib import MyLib` (`parents[2]` is the repository root for
`templates/Streamlit/main.py`):

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
```

| Page | Inputs | Tabs |
|---|---|---|
| `main.py` | particle, vacuum file, air file, ripple filters, cleaning cut, tolerance, energies, initial beam size and angles, `z0`, charge, scoring surfaces | Main, Run, Results (histograms, distributions, 3D phase space, evolution, Twiss, ellipses, comparisons, tables, spatial validation), Export (scatterers table .csv) |
| `main_simulations.py` | beam preset (particle and energy level), file, cleaning cut, energies, beam size, source Twiss parameters, `z0`, charge, scoring surfaces, scatterer table | Scatterers, Run, Results, Export (any returned table as .csv) |
| `main_CT.py` | simulation folder, scoring surfaces, source model per plane, joint cut, bar-fit options, file format, Twiss parameters, advanced JSON, Radon filter, list of runs and phases, scatterer table | Files, Scatterers, Run, Results (nine static figures, interactive 3D CT, diagnostics, logs), Export (ZIP and parameters) |

---

## 2. Jobs (`Jobs/`)

A job reads a JSON input file, checks it, runs the analysis and saves everything to an output folder chosen by the
user. The parameters not written in the JSON take the default values of `StreamlitLib` (the same as the Streamlit
pages; see section 3). Every `config.json` has a `_help` section that explains each key.

### 2.1 Running a job

Each analysis has its own folder with three files: `config.json` (input), `job.py` (the job) and `job.sh` (the
launcher). A launcher works from any folder: it finds the repository root (the folder that contains `templates/` and
`lib/MyLib.py`), puts it on the Python path and starts `job.py` with the `config.json` of its folder, or with another
JSON given as argument. Relative paths written inside the JSON are relative to the repository root.

```bash
chmod +x templates/Jobs/*/job.sh        # only the first time

templates/Jobs/ScatterersCharacterization/job.sh
templates/Jobs/ValidationMatchedBeam/job.sh
templates/Jobs/BarOfCharge/job.sh
templates/Jobs/IntermediateEnergies/job.sh

templates/Jobs/BarOfCharge/job.sh /path/to/my_config.json     # with your own copy of the input file
```

Every launcher has a commented line to activate your Python environment (conda / miniforge): edit it for your
machine or cluster. A job can also be started directly from the repository root (always give the input file):

```bash
PYTHONPATH=. python templates/Jobs/BarOfCharge/job.py templates/Jobs/BarOfCharge/config.json
```

The exit code of a job and of its launcher is `0` if everything went well, `1` if the analysis failed or is
incomplete, `2` if the input is not valid (missing file, wrong parameter...). When the input is not valid nothing is
written to the output folder.

### 2.2 Keys of the input files

| Job folder | Keys of `config.json` (`parameters` = only what differs from the defaults) |
|---|---|
| `ScatterersCharacterization` | `file_vacuum`, `file_air`, `output_dir`, `particle_type` (`"carbon ion"` / `"proton"`), `parameters` |
| `ValidationMatchedBeam` | `file`, `output_dir`, `particle_type`, `energy_level` (`"minimum"` / `"maximum"`), `scatterer_table` (`"default"`, a .csv path or a list of rows), `parameters` |
| `BarOfCharge` | `folder`, `output_dir`, `particle_type`, `energy_level` (optional), `runs` (folder scan with a file pattern and a phase regex, or a CSV manifest), `scoring_surfaces_mm`, `scatterer_table`, `parameters` |
| `IntermediateEnergies` | `root_dir` (with `PROTON/` and `CARBON/`), `output_dir`, `only` (one case, e.g. `"p030mm"`), `nRows` (quick tests), `stop_on_error`, `expected_configurations`, `allow_partial`, `parameters` (full set: columns, scoring surfaces, tolerance, `histogram_n_bins`, cut, physical constants) |

Details of the keys that are not self-explanatory:

- **`output_dir`**: any folder; it is created if missing.
- **`runs`** (BarOfCharge): `{"mode": "scan", "pattern": "**/*fort.22*", "phase_regex": "<regex with the named group angle>"}` finds the files in
  `folder` and reads the phase from the file name; `{"mode": "manifest", "path": "runs.csv"}` reads a table with the
  columns `file`, `phase_x_deg`, `phase_y_deg`. The runs with different phases are the ones produced by the
  simulation script in `tools/`.
- **`scoring_surfaces_mm`** (BarOfCharge): z of the surfaces where the CT is reconstructed, in mm (one CT per surface),
  only positions present in the files.
- **`only`** (IntermediateEnergies): one case folder, `"p030mm"` or `"p030"`; `null` = all cases.
- **`expected_configurations`** (IntermediateEnergies): number of configurations you expect (protons: 1 per energy,
  carbon: 2 per energy); if planned or successful differs the job reports failure.
- **`allow_partial`** (IntermediateEnergies): `false` = if something failed the combined table is not written;
  `true` = it is written as `all_scatterer_table.partial.csv`.
- **IntermediateEnergies, beam**: the beam energy, particle, charge and ripple-filter flag are not in the JSON: they are
  read for each case from the folder name (`p030mm`, `c270mm`) and from the FLUKA input file (BEAM card).

### 2.3 What a job saves in `output_dir`

All results are saved with descriptive names:

- **Figures** as `.png`, e.g. `vacuum_histograms_surface_-96.0cm.png`, `air_twiss_evolution.png`,
  `vacuum_vs_air_comparison_statistics.png`. 3D plots are saved as `.html` (interactive) and, with `kaleido`
  installed, also as `.png`.
- **Tables** as `.csv` (in a `tables/` sub-folder for the ScatterersCharacterization and ValidationMatchedBeam jobs).
- **Logs**: `prints_stdout.txt`, `standard_error.txt`, and `traceback.txt` if the analysis failed.
- **Parameters actually used**: `parameters_used.json` (`parameters_CT.json` for BarOfCharge).
- **`saved_files.csv`**: index of every file that was written; `save_warnings.txt` if something could not be saved.

Specific to each job:

- **BarOfCharge**: one sub-folder per scoring surface (`surface_z_-960mm/`, ...) with the static figures
  (`sinograms_before.png`, `reconstructions_fit.png`, `sigma_vs_phase.png`, ...), `CT_density_four_branches.html/.png`,
  `summary_metrics.csv`, diagnostic tables and `CT_four_branches_results.zip`; in `output_dir` also
  `CT_all_surfaces.zip`, `runs.csv` and `scoring_surfaces_status.csv`. If one surface fails, the others are saved.
- **IntermediateEnergies**: `all_scatterer_table.csv` (only if every planned case succeeded), `cases_table.csv`
  and `errors.csv`.

---

## 3. Reference values for the input files

### 3.1 Beam presets: the four energies

The matched-beam and bar-of-charge analyses (and their pages) use four calibrated presets, chosen with
`particle_type` and `energy_level`. The kinetic energy is the **total energy per particle** in MeV (for carbon it is
per ion, not per nucleon).

| `particle_type` | `energy_level` | Case | `kinetic_energy` [MeV] | Per nucleon | `rest_energy` [MeV] | Charge `z` |
|---|---|---|---|---|---|---|
| `"carbon ion"` | `"minimum"` | C030 | 1382.76 | 115.23 MeV/u | 11174.8638 | 6 |
| `"carbon ion"` | `"maximum"` | C270 | 4786.08 | 398.84 MeV/u | 11174.8638 | 6 |
| `"proton"` | `"minimum"` | P030 | 62.73 | 62.73 MeV | 938.272 | 1 |
| `"proton"` | `"maximum"` | P320 | 228.57 | 228.57 MeV | 938.272 | 1 |

- **ValidationMatchedBeam**: `particle_type` and `energy_level` set the kinetic energy, the rest energy, the charge
  and (with `"scatterer_table": "default"`) the scatterer table. If you change `kinetic_energy` in `parameters`, the
  scattering sigmas are **not** recomputed: check the table.
- **BarOfCharge**: without `energy_level` the default kinetic energy is the **maximum** one of the species (4786.08 or
  228.57 MeV); with `energy_level` it is the one of the preset. Rest energy and charge follow `particle_type`.
- **ScatterersCharacterization**: there is no energy level; the defaults are the **maximum** preset of the species.
  Write `rest_energy`, `kinetic_energy` and `z` in `parameters` to change them.
- **IntermediateEnergies**: nothing to write; the energies come from the FLUKA input file of each case (BEAM card,
  GeV per nucleon for carbon, multiplied by 12 to get the total energy).

### 3.2 Default scatterer tables

`"scatterer_table": "default"` loads one of the four tables below (the same one the pages load when the preset is
selected). All four have the same geometry: vacuum window at z = -1093.0 mm, nozzle between -925.5 and -705.5 mm, and
two layers of air (from the window to the nozzle and from the nozzle to z = 1000.0 mm).

| Column | Meaning |
|---|---|
| `component` | `vacuum_window`, `nozzle`, `air` or `ripple_filters`. It must be listed in `selected_scatterers` to be used |
| `name` | Free label of the row (for `air` it distinguishes the two layers) |
| `kind` | `point`: a single kick at `z_mm`; `distributed_total`: total angular sigma spread over `z_start_mm`..`z_end_mm`; `distributed_rate`: sigma per unit length (mrad/sqrt(mm)) over `z_start_mm`..`z_end_mm` |
| `z_mm` | Position of a `point` scatterer [mm] (empty for distributed ones) |
| `z_start_mm`, `z_end_mm` | Extent of a distributed scatterer [mm] (empty for `point`) |
| `sigma_xp`, `sigma_yp` | Angular scattering sigma in x' and y' [mrad] (mrad/sqrt(mm) for `distributed_rate`) |

A dash (-) in the tables below means an empty cell: in a `.csv` leave it empty, in the JSON write `null`.
Default `selected_scatterers`: `["vacuum_window", "nozzle", "air"]`. The ripple filters have no default row: add one
with `component: "ripple_filters"` and the same columns if the simulation contains them.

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

### 3.3 Cleaning cuts

A cut selects the particles used by the analysis. Write only the parameters of the chosen mode: the others are
ignored. Percentiles must satisfy `0 <= min < max <= 100`; a peak fraction must satisfy `0 < value < 1`.

| Mode | What it does | Parameters | Default |
|---|---|---|---|
| `ellipse` | Keeps the particles inside the phase-space ellipses in x-x' **and** y-y' (robust estimate of centre and covariance); the ellipse is defined by a fraction of the peak density | `ellipse_peak_fraction` | see the table below |
| `theta` | Keeps the particles whose polar angle theta lies between two percentiles | `theta_percentile_min`, `theta_percentile_max` | 0 and 99 |
| `angle_percentile` | Percentile cuts on the angles: x' and y' use the angle percentiles. In the complete analysis each variable has its own population (theta uses the theta percentiles, the energy loss fixed percentiles 0 and 99); in the light (IntermediateEnergies) analysis one common population is cut in x' and y' | `angle_percentile_min`, `angle_percentile_max` | 0 and 99 |

How the mode is chosen and its starting values in each job:

| Job folder | Key of the mode | Allowed values | Starting values |
|---|---|---|---|
| `ScatterersCharacterization`, `ValidationMatchedBeam` | `cleaning_cut_mode` | `ellipse`, `theta`, `angle_percentile` | `ellipse`; `ellipse_peak_fraction` 0.001; theta percentiles 0 / 99; angle percentiles 0 / 99 |
| `BarOfCharge` | `ct_cut_mode` | `none`, `angle_percentile`, `theta`, `ellipse` | `angle_percentile` with 1 / 99; theta percentiles 0 / 99; `ellipse_peak_fraction` 0.01. The selection is always **joint**: the same particles are used in the x and y planes (`ct_cut_scope: "joint"`) |
| `IntermediateEnergies` | `cleaning_cut_mode` | `ellipse`, `theta`, `angle_percentile` | If a value is missing the analysis uses `ellipse`, `ellipse_peak_fraction` 0.1, percentiles 0 / 99. The example input file uses `theta` with 0 / 98 |

- The key of the ellipse cut is **`ellipse_peak_fraction`**. The key `ellipse_cut` that appears among the defaults of the
  ScatterersCharacterization analysis is not read by the cut.
- A smaller `ellipse_peak_fraction` keeps more particles. It is the fraction of the peak density, **not** the fraction of
  retained particles.
- In BarOfCharge the mode `none` applies no cut to the CT; the bar-of-charge histogram analysis always needs a cut.
- Example (ValidationMatchedBeam, theta cut): `"parameters": {"cleaning_cut_mode": "theta", "theta_percentile_min": 0.0, "theta_percentile_max": 98.0}`.

### 3.4 Other parameters you will often write

| Key | Meaning | Default |
|---|---|---|
| `positions_scoring` | z of the scoring surfaces [cm] (ScatterersCharacterization, ValidationMatchedBeam, IntermediateEnergies); IntermediateEnergies needs exactly four, increasing | `[-96.0, -60.0, 0.0, 100.0]` |
| `tolerance` | Maximum distance [cm] between a particle row and the nominal surface | 0.5 (BarOfCharge uses `ct_tolerance_mm`, 0.01 mm) |
| `scoring_surfaces_mm` | z of the CT surfaces [mm] (BarOfCharge) | no default (e.g. `[-960, -600, 0, 1000]`) |
| `ripple_filters` | `true` if the ripple filters are in the beam line | `false` |
| `FWHM_0` (ScatterersCharacterization) / `FWHM_0_x`, `FWHM_0_y` (ValidationMatchedBeam) | Initial beam FWHM at `z0` [mm] | 15.0 / 9.725 |
| `sigma_0_angle`, `sigma_0_theta` | Initial angular spreads [mrad] | 0.0 |
| `z0` | Position of the source plane [mm] | -1200 |
| `twiss_alpha_x/y`, `twiss_beta_x/y`, `twiss_emittance_x/y`, `twiss_reference_z_mm` | Source Twiss parameters (ValidationMatchedBeam and BarOfCharge); beta in m, emittance in mm mrad | 1.2, 12.2, 1.4 at -6000 mm |
| `histogram_n_bins` | Common number of histogram bins (IntermediateEnergies); integer >= 2 | 200 in the example input |

---

## 4. Troubleshooting

| Message | Cause and solution |
|---|---|
| `ModuleNotFoundError: No module named 'lib'` | Launch from the repository root and/or use `PYTHONPATH=.` (see sections 1 and 2.1) |
| `Invalid input: ... file not found` | A path in the JSON is wrong; relative paths start from the repository root when using a `job.sh` launcher |
| `Permission denied` when starting a launcher | `chmod +x templates/Jobs/*/job.sh` |
| `png of the 3D plot: install 'kaleido'` (in `save_warnings.txt`) | Install `kaleido`; the interactive `.html` was saved anyway |
| `Missing scientific-library function: ...` | `MyLib.py` lacks a function required by the analysis |
| `Scatterer table error: ...` | A row of `scatterer_table` is not valid; compare it with the default tables of section 3.2 |
| `Base library lacks expected helpers: [...]` | The light-analysis block is missing from `MyLib.py` (IntermediateEnergies) |
| Exit code 1 with `FileNotFoundError ... CARBON` (IntermediateEnergies) | The root has no `CARBON/` folder: the missing folder is recorded as an error; use `allow_partial` if you only analyse protons |
