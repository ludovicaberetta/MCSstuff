# Beam analysis through scatterers (MCSstuff)

Python-based post-processing of FLUKA simulations of a proton / carbon-ion beam crossing the scatterers of the final part of beam line at CNAO, consisting of: vacuum window, nozzle, air, ripple filters (default configuration; any number of scoring surfaces and of scatterers between them can be configured).
From the particle-by-particle output files the code reconstructs the beam (phase-space distributions, Twiss parameters), the scattering contribution of each element, the equivalent thicknesses and, in the bar-of-charge analysis, the transverse beam distribution by inverse-Radon tomography (CT).

Four analyses are available. Each one is a **job** (command line, for batch and cluster use, driven by a JSON file);
three of them also have a **Streamlit page** (interactive).

| Analysis | What it does | Input | Job (folder in `templates/Jobs/`) | Streamlit page (`templates/Streamlit/`) |
|---|---|---|---|---|
| Scatterers characterization | Compares a vacuum run and an air run of a parallel beam; separates the contribution of the air and of the other scatterers. Any number of scoring surfaces (at least one); each contribution between two surfaces has a name, the run in which it is measured, a kind (point / distributed) and a centroid | 2 files (vacuum, air) | `ScatterersCharacterization` | `main.py` |
| Validation, matched beam | Reconstructs the beam optics and the scattering from a single simulation file of a matched beam, using a scatterer table | 1 file + scatterer table | `ValidationMatchedBeam` | `main_simulations.py` |
| Bar of charge (CT) | Sinograms and CT reconstructions of the source (rotated bar or Gaussian) in four branches: measured, configured scattering, fitted Gaussian, intrinsic bar. One CT for each scoring surface (any number, at least one) | folder of runs with different initial phases | `BarOfCharge` | `main_CT.py` |
| Intermediate energies | Light, table-only batch: for every energy case (PROTON/p***mm, CARBON/c***mm) it writes the table of the scatterer parameters (no plots) | folder with all energy cases | `IntermediateEnergies` | none |

The documentation of the library (pipeline, call graphs, reference of the functions) is published on GitHub Pages; see section 6.

The detailed description of every input (parameters, default values, scatterer tables, cuts, scoring surfaces and contributions, what a job saves) is in
[`templates/README.md`](templates/README.md).

---

## 1. Repository structure

```
MCSstuff/
├── README.md                          this file
├── lib/
│   ├── MyLib.py                       scientific library (all the calculations)
│   ├── StreamlitLib.py                support code of the Streamlit pages
│   └── JobLib.py                      support code of the jobs
├── docs/                              Sphinx documentation (published on GitHub Pages)
│   ├── conf.py                        Sphinx configuration (Furo theme)
│   ├── index.rst                      home page
│   ├── reference.rst                  reference of the functions of MyLib.py (from the docstrings)
│   ├── make_overview.py               generates overview.rst and the pipeline figure
│   ├── make_callgraphs.py             generates callgraphs.rst and the call graphs
│   └── requirements.txt               packages needed to build the documentation
├── .github/workflows/docs.yml         builds and publishes the documentation
├── templates/
│   ├── README.md                      inputs in detail
│   ├── Jobs/
│   │   ├── ScatterersCharacterization/    config.json  job.py  job.sh
│   │   ├── ValidationMatchedBeam/         config.json  job.py  job.sh
│   │   ├── BarOfCharge/                   config.json  job.py  job.sh
│   │   └── IntermediateEnergies/          config.json  job.py  job.sh
│   └── Streamlit/
│       ├── main.py                    scatterers characterization
│       ├── main_simulations.py        validation, matched beam
│       └── main_CT.py                 bar of charge (CT)
└── tools/
    ├── condor.sub                     HTCondor submit file
    └── RunMe.sh                       Runs the same bar-of-charge simulation changing the initial phase
```

The documentation of the library is in `docs/` and is described in section 6. The files in `templates/` are **templates**: copy them and edit the copy with your own paths and parameters. Keep your
data and your results outside the repository. All the code is meant to be launched from the repository root (the
folder that contains `lib/` and `templates/`). `tools/` contains the scripts used to run the simulations on the
cluster or iteratively; they are not needed to analyze already existing simulations.

---

## 2. Requirements

- Python 3 (developed with 3.13).
- Packages: `numpy`, `pandas`, `scipy`, `matplotlib`, `plotly`, `scikit-image`, `landaupy` (Landau-Gauss fits of the
  energy loss), `streamlit`, `ipywidgets`, `ipython`. `MyLib.py` imports `streamlit`, `ipywidgets` and `IPython` at
  the top, so they are needed also to run the jobs.
- Optional: `scikit-learn` (robust ellipse cut; without it a simpler estimator is used) and `kaleido` (to save the
  3D plots of the jobs also as `.png`; the interactive `.html` is always saved).

```bash
pip install numpy pandas scipy matplotlib plotly scikit-image landaupy streamlit ipywidgets ipython scikit-learn kaleido
```

To build the documentation (`docs/`) you also need `sphinx` and `furo` (`pip install -r docs/requirements.txt`) and Graphviz (section 6).

The FLUKA output files are **not** part of the repository.

---

## 3. Quick start

**Streamlit page** (from the repository root):

```bash
python -m streamlit run templates/Streamlit/main.py              # scatterers characterization
python -m streamlit run templates/Streamlit/main_simulations.py  # validation, matched beam
python -m streamlit run templates/Streamlit/main_CT.py           # bar of charge (CT)
```

The page opens in the browser (default `http://localhost:8501`; use `--server.port 8502` for a second page). If Python
reports `No module named 'lib'`, add the repository root to the Python path:

```bash
PYTHONPATH=. python -m streamlit run templates/Streamlit/main.py
```

**Job** (copy and edit the `config.json` of the analysis first; every key is explained in `templates/README.md`):

```bash
chmod +x templates/Jobs/*/job.sh        # only the first time
templates/Jobs/ScatterersCharacterization/job.sh
templates/Jobs/ValidationMatchedBeam/job.sh
templates/Jobs/BarOfCharge/job.sh
templates/Jobs/IntermediateEnergies/job.sh
```

A job reads its JSON file, checks the inputs, runs the analysis and saves **everything the corresponding Streamlit
page shows** (figures as `.png`, tables as `.csv`, logs, the parameters used and an index `saved_files.csv`) in the
output folder chosen in the JSON file.

---

## 4. The libraries (`lib/`)

### `MyLib.py` - scientific library

All the physics and the data analysis, independent of the interfaces. The entry points are:

| Function | Used by |
|---|---|
| `run_whole(file_vacuum, file_air, constant_parameters)` | ScatterersCharacterization (job and page) |
| `run_whole_simulations(file, constant_parameters)` | ValidationMatchedBeam (job and page) |
| `run_CT(...)`, `run_whole_bar_of_charge(file, constant_parameters)` | BarOfCharge (job and page) |
| `run_whole_all_energies(root_dir, base_parameters)`, `run_whole_scatterers_only(...)` | IntermediateEnergies (job) |

`run_whole` accepts any number N >= 1 of scoring surfaces and N *contributions* (the material between consecutive surfaces; contribution 1 is the material before surface 1). Each contribution has a name, the run in which it is measured (`vacuum` or `air`), a kind (`point` or `distributed`), a centroid and, if distributed, a length. The helpers are `normalize_surface_setup` (reads and checks these settings), `contribution_geometry_problems` (checks that every contribution lies between its two surfaces), `compute_contribution_stats` (angular contribution of each one) and `run_analysis_general` (prediction and reconstruction methods built from the geometry of the contributions). For the original configuration of four contributions (window, nozzle, 60 cm and 100 cm of air) the original model of the CNAO line is used; for any other configuration the general model is used, and the methods are skipped if the geometry is not given. The settings are described in `templates/README.md`, section 3.5.

Structure of the file (the same sections are listed at the top of `MyLib.py`):

| Section | Content |
|---|---|
| 0 | Imports and constants |
| 0b | Scoring surfaces and contributions (any number of surfaces) |
| 1 | Pre-processing | 
| 2-3 | Histograms and fit functions | 
| 4-6 | Twiss, KDE and plots (1D, 2D, 3D, evolution, ellipses) | 
| 7 | Particle cuts | 
| 8-9 | Analysis of one surface and of a whole dataset | 
| 10-12 | Mathematical methods: propagation and Wiener deconvolution | 
| 13 | Water-equivalent thickness (WET) | 
| 14 | Final runs, beam presets, scatterer helpers | 
| 15-16 | Comparison of the methods and export | 
| 17 | Intermediate energies: light analysis |
| 18 | Bar of charge: histograms and fits | 
| 19 | CT | 
| 20 | Entry points | 

The light analysis (section 17) has its own versions of a few functions of the complete analysis (different data
loading, binning and particle cut). They carry the suffix **`_light`** (for example `load_data_light`,
`make_auto_binning_from_dataframe_light`, `apply_dataset_cleaning_cut_light`) so that both live in the same file
without overwriting each other. Every function has a docstring with its arguments and return value.

### `StreamlitLib.py` - support for the Streamlit pages

No physics: default parameters, input checks, the function that runs an analysis capturing the printed text and the
errors, and (CT) figure builders and ZIP exports. `surface_settings_widgets` draws the inputs of the scoring surfaces and of the contributions between them (name, run, kind, centroid, length) and `validate_surface_settings` checks them. Names that exist for more than one analysis are distinguished by a
suffix: none = scatterers characterization, `_simulations` = matched beam, `_CT` = bar of charge (for example
`get_default_parameters`, `get_default_parameters_simulations`, `get_default_parameters_CT`). It does not import
Streamlit.

### `JobLib.py` - support for the jobs

Reading and checking of the JSON input (`load_config`, `require_keys`, `check_files`), execution with a copy of the
printed text (`run_logged`), `ResultSaver` (writes figures, tables, texts and files with descriptive names and keeps
an index) and `save_results_parallel`, `save_results_simulations`, `save_results_CT_surface`. `apply_surface_defaults`, `check_surface_settings`, `surface_setup_table` and `save_surface_setup` complete, check and save the scoring surfaces and the contributions.

---

## 5. Tools (`tools/`)

`tools/` does not contain analysis code. It contains what you need to **produce** the bar-of-charge simulations (one
FLUKA run per phase) and to **run an analysis on the HTCondor cluster**. It is not needed to analyze simulations that
already exist.

```
tools/
├── RunMe.sh       generates and runs the FLUKA simulations of the bar of charge for many phases
└── condor.sub     HTCondor submit file: one analysis job for each data folder
```

### 5.1 `RunMe.sh`: phase scan of the bar of charge

The CT reconstruction needs the same simulation repeated with the bar rotated by different angles. `RunMe.sh` does it
starting from **one** FLUKA input (`.inp`) that you already have: for every phase it writes a copy of the input in which
only the phase of the horizontal plane is changed, runs FLUKA on it and collects the `fort.22` files together with the
table of the phases, ready for the `BarOfCharge` job. Your original input is never modified.

**What changes and what does not.** The script replaces only `WHAT(6)` (columns 61-70) of the **first** `SOURCE` card,
the one of the horizontal plane. The second `SOURCE` card (vertical plane) must have `WHAT(6) = 0` and is left
untouched: the vertical phase is fixed at zero. Materials, optics, energy, `START`, bar size and random seed are not
changed.

**Requirements.**

- `python3` (only the standard library) and a FLUKA installation that contains `flutil/rfluka`.
- The FLUKA executable you normally use for this simulation (`fluka.exe`, with your user routines).
- An input in **fixed format** with exactly three `SOURCE` cards, marked `TWISS`, `&` and `&&` (columns 71-80), and no
  `FREE` card. With a different format the script stops before doing anything (`Formato SOURCE diverso dal template
  verificato` or `Formato FREE non supportato`).

**Settings.** Edit only the block between the `MODIFICA QUI` lines at the top of the file:

| Variable | Meaning | Default in the file |
|---|---|---|
| `INPUT_FILE` | The FLUKA input to use as template (full path, or a name in the folder of the script) | a C270 matched-beam input |
| `OUTPUT_FOLDER` | Folder where everything is written. It is created if missing | `CT_reconstruction_ETV` next to the script |
| `PHASE_STEP` | Step between two phases [deg] | `5` |
| `PHASE_STOP` | End of the scan [deg], **excluded**; at most 180 | `180` |
| `FLUKArepoPath`, `FLUKAexe` | Folder and name of the FLUKA executable (`fluka.exe`) | a folder on the author's computer: change it |
| `FLUPRO`, `FLUKA`, `FLUFOR` | FLUKA installation and compiler (environment variables read by `rfluka`) | `/usr/local/FLUKA/INFN/2025.1.2`, `gfortran`: change them for your machine |

The phases are `0, STEP, 2*STEP, ...` while they are **smaller than** `PHASE_STOP`. With the defaults: 0, 5, ..., 175 =
**36 runs**. For a quick test use for example `PHASE_STEP="2"` and `PHASE_STOP="6"` (phases 0, 2, 4).

**Usage.** Copy `RunMe.sh` next to your `.inp` (or write absolute paths in the settings), edit the settings and run it
from a terminal:

```bash
bash RunMe.sh --prepare-only    # writes the inputs and the table of the phases, does NOT start FLUKA (do this first)
bash RunMe.sh                   # prepares and runs all the phases, one after the other
bash RunMe.sh --resume          # after an interruption: skips the runs that are already complete
```

The runs are sequential, one FLUKA cycle each (`rfluka -N0 -M1`). For a long scan use `screen`/`tmux`, or run the
script on a machine that stays on.

**What it writes in `OUTPUT_FOLDER`.**

```
OUTPUT_FOLDER/
├── scan_config.json           parameters of the scan (input, hash of the input, phases, executable)
├── planned_runs.csv           all the planned runs: file, phase_x_deg, phase_y_deg
├── runs/
│   └── phase_005_deg/         one folder per phase: input, FLUKA .out/.err/.log, rfluka_console.log, completed.json
└── final_fort22/
    ├── phase_005_deg_fort.22  one uncompressed fort.22 per phase
    └── runs.csv               phases of the runs completed so far (updated after every run)
```

**Safety checks.** The script does not overwrite data: if `OUTPUT_FOLDER` was used with other parameters it stops
(`OUTPUT_FOLDER gia usata per parametri diversi`: choose a new name); if a run was interrupted it stops and asks you to
check and archive that folder (`Run incompleto`); if all the runs are already complete it asks for `--resume` or a new
folder. Every finished run is recorded with the hash (SHA-256) of its input and output, which `--resume` verifies. The
`fort.22` is copied (and decompressed if needed) to `final_fort22/` and then the original is **deleted** to avoid
doubling the disk space. The script checks that `rfluka` ends with exit code 0 and that exactly one `fort.22` is
produced, but it does **not** check that FLUKA simulated all the histories: look at the `.out/.log` files.

**Analysis of the result.** `final_fort22/` is the `folder` of the `BarOfCharge` job and `runs.csv` is its manifest
(columns `file`, `phase_x_deg`, `phase_y_deg`, the same ones the job expects; see `templates/README.md`):

```json
"folder": "/path/to/OUTPUT_FOLDER/final_fort22",
"runs": {"mode": "manifest", "path": "runs.csv"}
```

### 5.2 `condor.sub`: analysis jobs on the HTCondor cluster

`condor.sub` is the HTCondor submit file to run **one analysis job for every data folder** on the cluster nodes
(instead of one after the other on your computer). Submit it from the folder that contains all the files it refers to:

```bash
condor_submit condor.sub
condor_q                  # status of the jobs
```

How the file works, line by line:

| Part | What it does |
|---|---|
| `universe = vanilla` | Ordinary job (no HTCondor checkpoints) |
| `offset`, `plusProcess`, `OffProcId` | `OffProcId` = job number + `offset`. Change `offset` when you submit a second batch, so that the log files of the first batch are not overwritten |
| `executable = job.sh` | The script run on the node. It must be in the submission folder |
| `arguments = $(myRowDataFolder)` | The name of the data folder of that job is passed to `job.sh` as argument |
| `should_transfer_files = YES`, `transfer_input_files = ...` | Files copied to the node before the job starts (the file system is not shared). A directory without a trailing `/` is transferred with its contents |
| `transfer_output_files = $(myRowDataFolder)` | Only the data folder (which contains the results) is copied back when the job ends (`when_to_transfer_output = ON_EXIT`) |
| `run_as_owner = TRUE` | The job runs with your user, so that you can connect to the node while it runs |
| `log`, `output`, `error` | `htcondor_<ClusterId>_<OffProcId>.log/.out/.err`: HTCondor log, standard output and standard error of each job |
| `request_cpus`, `request_disk`, `request_memory` | Resources of each job: 1 CPU, 200 MB of disk, 20 GB of memory. Adjust to the analysis |
| `JobBatchName` | Name that `condor_q` shows for the batch |
| `requirements = (Target.Machine == "...")` | Commented: remove the `#` to run on one specific machine |
| `queue myRowDataFolder from HTCjobList.txt` | One job for each line of `HTCjobList.txt`; the line is the value of `myRowDataFolder`. The commented alternative `queue myRowDataFolder matching dirs run_0????` creates one job for each folder with that name |

The comments in the file say that `executable`, `transfer_input_files`, `JobBatchName` and `HTCjobList.txt` are
**updated automatically by `spawn.sh`**. This script is not part of the repository: if you do not have it, edit these
lines and write `HTCjobList.txt` (one data folder per line) by hand.

**To update after the reorganisation of the repository.** `condor.sub` still lists the old files
`job.py,input_parameters.json,MyLib.py`. On the node there is no repository, only the files you transfer, placed
**in one flat folder**. With the current structure the line should be:

```
transfer_input_files = job.py,config.json,lib
```

where `job.py` and `config.json` are those of the analysis you want to run (copied in the submission folder together
with `job.sh`) and `lib` is the whole `lib/` folder (`MyLib.py`, `StreamlitLib.py`, `JobLib.py`). `python job.py` finds
`lib` because it is next to the script. Check also that:

- `job.sh` takes the data folder as first argument, activates the Python environment of the nodes and starts `job.py` with
  the right input. The launcher in `templates/Jobs/` looks for the repository root (the folder that contains
  `templates/`), which does not exist on the node: use a simpler version of it for the cluster.
- the paths in `config.json` are valid on the node (for example relative to the folder transferred with the job).
- the nodes have the packages of the requirements installed (section 2).

---

## 6. Documentation (`docs/`)

`docs/` contains the **Sphinx** documentation of the scientific library: the description of the analysis pipeline,
the call graphs of the main entry points and the reference of every function of `lib/MyLib.py`, written from its
docstrings. The site is built and published automatically on GitHub Pages (theme Furo): each push on `main` rebuilds
it, there is nothing to upload by hand. The address is shown in *Settings -> Pages* of the GitHub repository
(usually `https://<user>.github.io/MCSstuff/`).

```
docs/
├── conf.py              Sphinx configuration: project name, extensions, Furo theme, modules to mock
├── index.rst            home page and table of contents
├── reference.rst        reference of the functions of MyLib.py (autodoc, same order as in the file)
├── make_overview.py     generates overview.rst and _static/pipeline.png (generated, not versioned)
├── make_callgraphs.py   generates callgraphs.rst and _static/callgraphs/ (generated, not versioned)
├── requirements.txt     sphinx, furo and the packages imported by MyLib.py
├── Makefile, make.bat   shortcuts for the build (make html)
├── _static/, _templates/  static files and templates of the site
└── _build/              output of the build (generated, not versioned)
```

| File | What it does |
|---|---|
| `conf.py` | Adds the repository root to the Python path, so that Sphinx can import `lib.MyLib`. Enables `autodoc`, `napoleon` (reads the `Args:` and `Returns:` sections of the docstrings), `autosummary` and `viewcode` (link to the source code). The modules that are not needed to read the code (`streamlit`, `ipywidgets`, `IPython`, `landaupy`, `plotly`, `skimage`) are *mocked*, so they do not have to be installed to build the documentation |
| `index.rst`, `reference.rst` | Hand-written pages |
| `make_overview.py`, `make_callgraphs.py` | Scripts that create `overview.rst`, `callgraphs.rst` and their figures from the code. Run them **before** Sphinx; the generated files are in `.gitignore` |
| `requirements.txt` | Packages installed by the workflow. If you add an import to `MyLib.py` that is not mocked in `conf.py`, add the package here too |

**Build the documentation on your computer** (from the repository root; Graphviz is needed by `make_callgraphs.py`,
`brew install graphviz` or `sudo port install graphviz`):

```bash
pip install -r docs/requirements.txt
cd docs
python make_overview.py
python make_callgraphs.py
python -m sphinx -b html . _build/html
open _build/html/index.html
```

If the page does not change after an edit, delete `docs/_build` and build again with `python -m sphinx -E -b html . _build/html`.

**Publication.** The workflow `.github/workflows/docs.yml` installs Graphviz and the packages of
`docs/requirements.txt`, runs the two scripts, builds the HTML and publishes it. It starts at every push on `main` and
can be started by hand from the *Actions* tab (*Documentation -> Run workflow*). It needs *Settings -> Pages -> Source*
set to **GitHub Actions**. If it fails, open the red run and read the log of the step marked with the red cross: the
most frequent causes are a package missing from `docs/requirements.txt` (`ModuleNotFoundError`) or a theme in `conf.py`
that is not listed in `requirements.txt`.

**Writing good documentation.** The reference is only as good as the docstrings: write for every function a short
description and the sections `Args:` and `Returns:` (Google style), as in the rest of `MyLib.py`. To change the look
of the site change `html_theme` in `conf.py` (and the package in `requirements.txt`).

---

## 7. Troubleshooting

| Message | Cause and solution |
|---|---|
| `ModuleNotFoundError: No module named 'lib'` | Launch from the repository root and/or use `PYTHONPATH=.` |
| `Invalid input: ... file not found` | A path in the JSON file is wrong (see `templates/README.md`) |
| `File not found: <path> (current folder: ...)` / `The vacuum file does not exist: ...` (ScatterersCharacterization) | The path of the file is wrong or relative to another folder: use an absolute path |
| `Permission denied` when starting a launcher | `chmod +x templates/Jobs/*/job.sh` |
| `Missing scientific-library function: ...` | `MyLib.py` lacks a function required by the bar-of-charge analysis |
| `scoring_surfaces_mm must be a list with at least one position [mm].` / `... must contain different positions ...` / `... must contain only numbers [mm].` (BarOfCharge job) | The list of CT surfaces is empty, has repeated positions or contains something that is not a number |
| `No row of the file is within X cm of the scoring surface z = Y cm. z values found in the file: [...]` | A value of `positions_scoring` does not match the `scoring position` column of the file (unit or reference), or the `tolerance` is too small |
| `... no particle visits the scoring surfaces [...] in this order` | The file does not have, for each particle, one row per surface in consecutive rows; the message lists the rows found for each surface. Check also `column_names`: one name per column (the default has 9, the first is `particle`) |
| `Contribution k (...): it must lie between surface k-1 and surface k` / `kind and centroid are required` / `a distributed contribution needs its length [mm]` | The geometry of a contribution is incomplete or outside its two surfaces (`templates/README.md`, section 3.5) |
| `Il fit gaussiano della PDF non ha restituito una sigma valida` (deconvolution) | The width of the source is zero or too small for the grid: set `FWHM_0` > 0 (`templates/README.md`, section 3.5) |
| `Formato SOURCE diverso dal template verificato` / `Formato FREE non supportato` (`tools/RunMe.sh`) | The input is not in fixed format with the three `SOURCE` cards `TWISS`, `&`, `&&`. Nothing was changed |
| `La seconda SOURCE ha WHAT(6) diverso da zero` (`tools/RunMe.sh`) | The vertical plane must have phase 0: the script scans only the horizontal phase |
| `OUTPUT_FOLDER gia usata per parametri diversi` (`tools/RunMe.sh`) | The folder contains a scan with other parameters: choose a new `OUTPUT_FOLDER` |
| `Run incompleto in ...` / `Run gia completati ...` (`tools/RunMe.sh`) | A run was interrupted (check its logs and archive the folder) / the runs are complete: use `--resume` or a new folder |
| `Non trovato o non eseguibile: .../rfluka` (`tools/RunMe.sh`) | `FLUPRO` or `FLUKAexe` is wrong for this machine |
| `Theme error: no theme named 'furo' found` (documentation build) | `furo` is missing from `docs/requirements.txt` (or `html_theme` in `docs/conf.py` names a theme that is not installed) |
| `Graphviz not found` (`docs/make_callgraphs.py`) | Install Graphviz (`brew install graphviz`) and run the script again |

More messages and the explanation of every parameter are in [`templates/README.md`](templates/README.md).
