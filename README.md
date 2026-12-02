# Beam analysis through scatterers (MCSstuff)

Python-based post-processing of FLUKA simulations of a proton / carbon-ion beam crossing the scatterers of the final part of beam line at CNAO, consisting of: vacuum window, nozzle, air, ripple filters. 
From the particle-by-particle output files the code reconstructs the beam (phase-space distributions, Twiss parameters), the scattering contribution of each element, the equivalent thicknesses and, in the bar-of-charge analysis, the transverse beam distribution by inverse-Radon tomography (CT).

Four analyses are available. Each one is a **job** (command line, for batch and cluster use, driven by a JSON file);
three of them also have a **Streamlit page** (interactive).

| Analysis | What it does | Input | Job (folder in `templates/Jobs/`) | Streamlit page (`templates/Streamlit/`) |
|---|---|---|---|---|
| Scatterers characterization | Compares a vacuum run and an air run of a parallel beam; separates the contribution of the air and of the other scatterers | 2 files (vacuum, air) | `ScatterersCharacterization` | `main.py` |
| Validation, matched beam | Reconstructs the beam optics and the scattering from a single simulation file of a matched beam, using a scatterer table | 1 file + scatterer table | `ValidationMatchedBeam` | `main_simulations.py` |
| Bar of charge (CT) | Sinograms and CT reconstructions of the source (rotated bar or Gaussian) in four branches: measured, configured scattering, fitted Gaussian, intrinsic bar | folder of runs with different initial phases | `BarOfCharge` | `main_CT.py` |
| Intermediate energies | Light, table-only batch: for every energy case (PROTON/p***mm, CARBON/c***mm) it writes the table of the scatterer parameters (no plots) | folder with all energy cases | `IntermediateEnergies` | none |

The detailed description of every input (parameters, default values, scatterer tables, cuts, what a job saves) is in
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

The files in `templates/` are **templates**: copy them and edit the copy with your own paths and parameters. Keep your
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

Structure of the file (the same sections are listed at the top of `MyLib.py`):

| Section | Content | 
|---|---|---|
| 0 | Imports and constants | |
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
errors, and (CT) figure builders and ZIP exports. Names that exist for more than one analysis are distinguished by a
suffix: none = scatterers characterization, `_simulations` = matched beam, `_CT` = bar of charge (for example
`get_default_parameters`, `get_default_parameters_simulations`, `get_default_parameters_CT`). It does not import
Streamlit.

### `JobLib.py` - support for the jobs

Reading and checking of the JSON input (`load_config`, `require_keys`, `check_files`), execution with a copy of the
printed text (`run_logged`), `ResultSaver` (writes figures, tables, texts and files with descriptive names and keeps
an index) and `save_results_parallel`, `save_results_simulations`, `save_results_CT_surface`.

---

## 5. Troubleshooting

| Message | Cause and solution |
|---|---|
| `ModuleNotFoundError: No module named 'lib'` | Launch from the repository root and/or use `PYTHONPATH=.` |
| `Invalid input: ... file not found` | A path in the JSON file is wrong (see `templates/README.md`) |
| `Permission denied` when starting a launcher | `chmod +x templates/Jobs/*/job.sh` |
| `Missing scientific-library function: ...` | `MyLib.py` lacks a function required by the bar-of-charge analysis |

More messages and the explanation of every parameter are in [`templates/README.md`](templates/README.md).
