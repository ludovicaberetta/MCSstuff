# Beam analysis through scatterers (MCSstuff)

Post-processing of FLUKA simulations of a proton / carbon-ion beam crossing the scatterers of a beam line (vacuum
window, nozzle, air, ripple filters). From the particle-by-particle output files the code reconstructs the beam
(phase-space distributions, Twiss parameters), the scattering contribution of each element, the equivalent
thicknesses and, in the CT analysis, the transverse beam distribution by inverse-Radon tomography.

Four analyses are available. Each one can be run **from a Streamlit web page** (interactive) or, for batch and
cluster use, **from the command line with a job and a JSON input file**.

| Analysis | What it does | Input | Streamlit page | Job |
|---|---|---|---|---|
| Parallel beam | Compares a vacuum run and an air run of a parallel beam; separates the contribution of the air and of the other scatterers | 2 files (vacuum, air) | `streamlit_main.py` | `job_parallel.py` |
| Matched beam | Reconstructs the beam optics and the scattering from a single simulation file of a matched (focused) beam, using a scatterer table | 1 file + scatterer table | `streamlit_main_simulations.py` | `job_simulations.py` |
| CT / bar of charge | Sinograms and CT reconstructions of the source (rotated bar or Gaussian) in four branches: measured, configured scattering, fitted Gaussian, intrinsic bar | folder of runs with different initial phases | `streamlit_main_CT.py` | `job_CT.py` |
| Intermediate energies | Light, table-only batch: for every energy case (PROTON/p***mm, CARBON/c***mm) it writes the table of the scatterer parameters (no plots) | folder with all energy cases | none | `job_intermediate_energies.py` |

The detailed description of every input (parameters, default values, scatterer tables, cuts, what a job saves) is in
[`templates/README.md`](templates/README.md).

---

## 1. Repository structure

```
.
├── README.md                    this file
├── lib/
│   ├── MyLib.py                 scientific library (all the calculations)
│   ├── StreamlitLib.py          support code of the Streamlit pages
│   └── JobLib.py                support code of the jobs
└── templates/
    ├── README.md                inputs in detail
    ├── StreamlitMains/          the three Streamlit pages
    └── JobsAndInputs/           jobs, input .json files and launchers (RunMe_*.sh)
```

The files in `templates/` are **templates**: copy them and edit the copy with your own paths and parameters. Keep your
data and your results outside the repository. All the code is meant to be launched from the repository root (the
folder that contains `lib/` and `templates/`). An empty file `lib/__init__.py` makes `lib` a package.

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
python -m streamlit run templates/StreamlitMains/streamlit_main.py              # parallel beam
python -m streamlit run templates/StreamlitMains/streamlit_main_simulations.py  # matched beam
python -m streamlit run templates/StreamlitMains/streamlit_main_CT.py           # CT / bar of charge
```

The page opens in the browser (default `http://localhost:8501`; use `--server.port 8502` for a second page). If Python
reports `No module named 'lib'`, add the repository root to the Python path:

```bash
PYTHONPATH=. python -m streamlit run templates/StreamlitMains/streamlit_main.py
```

**Job** (copy and edit the `input_*.json` first; every key is explained in `templates/README.md`):

```bash
chmod +x templates/JobsAndInputs/RunMe_*.sh        # only the first time
templates/JobsAndInputs/RunMe_parallel.sh
templates/JobsAndInputs/RunMe_simulations.sh
templates/JobsAndInputs/RunMe_CT.sh
templates/JobsAndInputs/RunMe_intermediate.sh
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
| `run_whole(file_vacuum, file_air, constant_parameters)` | parallel page / job |
| `run_whole_simulations(file, constant_parameters)` | matched page / job |
| `run_CT(...)`, `run_whole_bar_of_charge(file, constant_parameters)` | CT page / job |
| `run_whole_all_energies(root_dir, base_parameters)`, `run_whole_scatterers_only(...)` | intermediate-energies job |

Structure of the file (the same sections are listed at the top of `MyLib.py`):

| Section | Content | Examples |
|---|---|---|
| 0 | Imports and constants | |
| 1 | Pre-processing | `load_data`, `conversion`, `assign_scoring_surface`, `calculate_variations` |
| 2-3 | Histograms and fit functions | `make_auto_binning_from_dataframe`, `gaussian_curve`, `langau_curve`, `fit_theta` |
| 4-6 | Twiss, KDE and plots (1D, 2D, 3D, evolution, ellipses) | `plot_histograms_surface`, `build_phase_space_3d_plotly`, `plot_evolution_fit` |
| 7 | Particle cuts | `ellipse_cut`, `apply_dataset_cleaning_cut`, `percentile_cut` |
| 8-9 | Analysis of one surface and of a whole dataset | `analyze_surface_masked`, `analyze_dataset` |
| 10-12 | Mathematical methods: propagation and Wiener deconvolution | `deconvolve_wiener`, `deconvolutionFinal_with_air`, `sumQuadProp_with_air` |
| 13 | Water-equivalent thickness (WET) | `mean_energy_loss`, `calc_equivalent_x` |
| 14 | Final runs, beam presets, scatterer helpers | `run_air_methods_simulations`, `get_beam_preset`, `default_scatterer_table` |
| 15-16 | Comparison of the methods and export | `plot_final_comparison_all_methods`, `build_scatterers_csv_export` |
| 17 | Intermediate energies: light analysis | `run_whole_scatterers_only`, `run_whole_all_energies` |
| 18 | Bar of charge: histograms and fits | `fit_bar_gaussian_histogram`, `bar_fit_for_surface` |
| 19 | CT | `ct_inverse_radon`, `ct_wiener`, `ct_plot_sigma_vs_phase` |
| 20 | Entry points | `run_whole`, `run_whole_simulations`, `run_whole_bar_of_charge`, `run_CT` |

The light analysis (section 17) has its own versions of a few functions of the complete analysis (different data
loading, binning and particle cut). They carry the suffix **`_light`** (for example `load_data_light`,
`make_auto_binning_from_dataframe_light`, `apply_dataset_cleaning_cut_light`) so that both live in the same file
without overwriting each other. Every function has a docstring with its arguments and return value.

### `StreamlitLib.py` - support for the Streamlit pages

No physics: default parameters, input checks, the function that runs an analysis capturing the printed text and the
errors, and (CT) figure builders and ZIP exports. Names that exist for more than one analysis are distinguished by a
suffix: none = parallel beam, `_simulations` = matched beam, `_CT` = CT (for example `get_default_parameters`,
`get_default_parameters_simulations`, `get_default_parameters_CT`). It does not import Streamlit.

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
| `Permission denied` when starting a launcher | `chmod +x templates/JobsAndInputs/RunMe_*.sh` |
| `Missing scientific-library function: ...` | `MyLib.py` lacks a function required by the CT analysis |

More messages and the explanation of every parameter are in [`templates/README.md`](templates/README.md).
