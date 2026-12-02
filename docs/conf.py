# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import os
import sys
sys.path.insert(0, os.path.abspath(".."))   # root of the repository: from here we import lib.MyLib

project = 'MCSstuff'
copyright = '2026, LudovicaBeretta'
author = 'LudovicaBeretta'
release = ''

html_title = 'MCSstuff documentation'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",      # reads the sections "Args:" and "Returns:" of the docstring
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",      # link to the source code
]

autodoc_member_order = "bysource"   # same order as in the file, therefore of your sections
autodoc_mock_imports = [            # modules that are not needed to build the documentation
    "streamlit", "ipywidgets", "IPython", "landaupy", "plotly", "skimage",
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']



# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'furo'
html_static_path = ['_static']
