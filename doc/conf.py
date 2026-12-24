"""Configure details for documentation with sphinx."""
from datetime import date
import os
import sys
import warnings
from pathlib import Path

import sphinx_gallery  # noqa: F401
from sphinx_gallery.sorting import ExampleTitleSortKey
from intersphinx_registry import get_intersphinx_mapping

import mne

sys.path.insert(0, os.path.abspath(".."))
import mne_connectivity  # noqa: E402

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
curpath = Path(__file__).parent.resolve(strict=True)
sys.path.append(str(curpath / "sphinxext"))

# Tk (pulled in by sphinx-autodoc-typehints) aborts towncrier's fork+exec in -j workers
sys.modules["tkinter"] = None

# -- General configuration ------------------------------------------------

# If your documentation needs a minimal Sphinx version, state it here.
#
needs_sphinx = "4.0"

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_gallery.gen_gallery",
    "sphinxcontrib.bibtex",
    "sphinxcontrib.towncrier.ext",
    "sphinx_issues",
    "numpydoc",
    "sphinx_copybutton",
    "sphinx_design",
]

# configure sphinx-issues
issues_github_path = "mne-tools/mne-connectivity"

# configure sphinx-copybutton
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# generate autosummary even if no references
# -- sphinx.ext.autosummary
autosummary_generate = True

autodoc_default_options = {"inherited-members": None}
# Types are documented (in human-readable numpydoc form) in the docstrings
# themselves, so don't also render the annotations into the signatures.
autodoc_typehints = "none"

# prevent jupyter notebooks from being run even if empty cell
# nbsphinx_execute = 'never'
# nbsphinx_allow_errors = True

error_ignores = {
    # These we do not live by:
    "GL01",  # Docstring should start in the line immediately after the quotes
    "EX01",
    "EX02",  # examples failed (we test them separately)
    "ES01",  # no extended summary
    "SA01",  # no see also
    "YD01",  # no yields section
    "SA04",  # no description in See Also
    "PR04",  # Parameter "shape (n_channels" has no type
    "RT02",  # The first line of the Returns section should contain only the type, unless multiple values are being returned  # noqa
    # XXX should also verify that | is used rather than , to separate params
    # XXX should maybe also restore the parameter-desc-length < 800 char check
}

# -- numpydoc
# Below is needed to prevent errors
numpydoc_xref_param_type = True
numpydoc_class_members_toctree = False
numpydoc_attributes_as_param_list = True
numpydoc_use_blockquotes = True
numpydoc_xref_ignore = {
    # words
    "instance",
    "instances",
    "of",
    "default",
    "shape",
    "or",
    "with",
    "length",
    "pair",
    "matplotlib",
    "optional",
    "kwargs",
    "in",
    "dtype",
    "object",
    "self.verbose",
    # shapes
    "n",
    "n_times",
    "obj",
    "n_chan",
    "n_epochs",
    "n_picks",
    "n_ch_groups",
    "n_node_names",
    "n_tapers",
    "n_signals",
    "n_components",
    "n_step",
    "n_freqs",
    "n_lags",
    "epochs",
    "freqs",
    "times",
    "components",
    "arrays",
    "lists",
    "func",
    "n_nodes",
    "n_connections",
    "n_samples",
    "n_channels",
    "n_patterns",
    "n_filters",
    "Renderer",
    "n_ytimes",
    "n_ychannels",
    "n_events",
    "n_cons",
    "max_n_chans",
    "n_seeds",
    "n_targets",
    "n_unique_seeds",
    "n_unique_targets",
    "variable",
}
numpydoc_xref_aliases = {
    # NumPy random
    "SeedSequence": "numpy.random.SeedSequence",
    "BitGenerator": "numpy.random.BitGenerator",
    "Generator": "numpy.random.Generator",
    # Python
    "file-like": ":term:`file-like <python:file object>`",
    # Matplotlib
    "colormap": ":doc:`colormap <matplotlib:tutorials/colors/colormaps>`",
    "color": ":doc:`color <matplotlib:api/colors_api>`",
    "collection": ":doc:`collections <matplotlib:api/collections_api>`",
    "Axes": "matplotlib.axes.Axes",
    "Figure": "matplotlib.figure.Figure",
    "Axes3D": "mpl_toolkits.mplot3d.axes3d.Axes3D",
    "PolarAxes": "matplotlib.projections.polar.PolarAxes",
    "ColorbarBase": "matplotlib.colorbar.ColorbarBase",
    # sklearn
    "MetadataRequest": "sklearn.utils.metadata_routing.MetadataRequest",
    "estimator": "sklearn.base.BaseEstimator",
    # joblib
    "joblib.Parallel": "joblib.Parallel",
    # MNE
    "Label": "mne.Label",
    "Forward": "mne.Forward",
    "Evoked": "mne.Evoked",
    "Info": "mne.Info",
    "SourceSpaces": "mne.SourceSpaces",
    "SourceMorph": "mne.SourceMorph",
    "Epochs": "mne.Epochs",
    "Layout": "mne.channels.Layout",
    "EvokedArray": "mne.EvokedArray",
    "BiHemiLabel": "mne.BiHemiLabel",
    "AverageTFR": "mne.time_frequency.AverageTFR",
    "EpochsTFR": "mne.time_frequency.EpochsTFR",
    "Raw": "mne.io.Raw",
    "ICA": "mne.preprocessing.ICA",
    # MNE-Connectivity
    "Connectivity": "mne_connectivity.Connectivity",
    "EpochConnectivity": "mne_connectivity.EpochConnectivity",
    "SpectralConnectivity": "mne_connectivity.SpectralConnectivity",
    "EpochSpectralConnectivity": "mne_connectivity.EpochSpectralConnectivity",
    "TemporalConnectivity": "mne_connectivity.TemporalConnectivity",
    "EpochTemporalConnectivity": "mne_connectivity.EpochTemporalConnectivity",
    "SpectroTemporalConnectivity": "mne_connectivity.SpectroTemporalConnectivity",
    "EpochSpectroTemporalConnectivity": "mne_connectivity.EpochSpectroTemporalConnectivity",
}
numpydoc_validate = True
numpydoc_validation_checks = {"all"} | set(error_ignores)
numpydoc_validation_exclude = {  # set of regex
    # dict subclasses
    r"\.clear",
    r"\.get$",
    r"\.copy$",
    r"\.fromkeys",
    r"\.items",
    r"\.keys",
    r"\.pop",
    r"\.popitem",
    r"\.setdefault",
    r"\.update",
    r"\.values",
    # list subclasses
    r"\.append",
    r"\.count",
    r"\.extend",
    r"\.index",
    r"\.insert",
    r"\.remove",
    r"\.sort",
    # we currently don't document these properly (probably okay)
    r"\.__getitem__",
    r"\.__contains__",
    r"\.__hash__",
    r"\.__mul__",
    r"\.__sub__",
    r"\.__add__",
    r"\.__iter__",
    r"\.__div__",
    r"\.__neg__",
    r"plot_circle",
}


default_role = "py:obj"

# The suffix(es) of source filenames.
# You can specify multiple suffix as a list of string:
#
# source_suffix = ['.rst', '.md']
source_suffix = ".rst"

# The master toctree document.
master_doc = "index"

# General information about the project.
project = "MNE-Connectivity"
td = date.today()
copyright = "2021-%s, MNE Developers. Last updated on %s" % (td.year, td.isoformat())

author = "Adam Li"

# The version info for the project you're documenting, acts as replacement for
# |version| and |release|, also used in various other places throughout the
# built documents.
# The full version, including alpha/beta/rc tags.
release = mne_connectivity.__version__
# The short X.Y version.
version = ".".join(release.split(".")[:2])

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This patterns also effect to html_static_path and html_extra_path
exclude_patterns = ["_build", "changes/dev"]

# HTML options (e.g., theme)
# see: https://sphinx-bootstrap-theme.readthedocs.io/en/latest/README.html
# Clean up sidebar: Do not show "Source" link
html_show_sourcelink = False
html_copy_source = False

html_theme = "pydata_sphinx_theme"

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]
html_static_path = ["_static"]
html_css_files = ["style.css"]
html_sidebars = {
    "whats_new": [],
    "install": [],
}

switcher_version_match = "dev" if "dev" in release else version

# Theme options are theme-specific and customize the look and feel of a theme
# further.  For a list of options available for each theme, see the
# documentation.
html_theme_options = {
    "icon_links": [
        dict(
            name="GitHub",
            url="https://github.com/mne-tools/mne-connectivity",
            icon="fab fa-github-square",
        ),
    ],
    "use_edit_page_button": False,
    "navigation_with_keys": False,
    "show_toc_level": 1,
    "navbar_end": ["theme-switcher", "version-switcher", "navbar-icon-links"],
    "switcher": {
        "json_url": "https://mne.tools/mne-connectivity/dev/_static/versions.json",
        "version_match": switcher_version_match,
    },
    "back_to_top_button": False,
    "announcement": "The next release of MNE-Connectivity will be v1.0, which will include breaking changes. Click <a href='https://mne.tools/mne-connectivity/stable/changes/v0.9.html' target='_blank'>here</a> for more information.",
    "sticky_banners": True,
}

# Homepage gallery (see _templates/homepage.html). If the images change, update the
# html-front target in the Makefile, too. \u00ad is an optional hyphen.
html_context = {
    "carousel": [
        dict(
            title="Spectral Connectivity",
            text="Coherence, PLV, PLI, wPLI, dPLI, and more, over frequencies and time.",
            url="auto_examples/dpli_wpli_pli",
            img="sphx_glr_dpli_wpli_pli_007.png",
            alt="dPLI",
        ),
        dict(
            title="Multivariate Connectivity",
            text="CaCoh, MIC, and MIM between groups of channels, with spatial patterns.",
            url="auto_examples/mic_mim",
            img="sphx_glr_mic_mim_003.png",
            alt="MIC spatial patterns",
        ),
        dict(
            title="Directed Connectivity",
            text="Granger causality, phase slope index, and directed phase lag index.",
            url="auto_examples/granger_causality",
            img="sphx_glr_granger_causality_004.png",
            alt="Granger causality",
        ),
        dict(
            title="Source-Space Connectivity",
            text="Connectivity between brain regions, shown on circular graphs.",
            url="auto_examples/mne_inverse_label_connectivity",
            img="sphx_glr_mne_inverse_label_connectivity_002.png",
            alt="Circle plot",
        ),
        dict(
            title="Graph Learning",
            text="Learn sparse connectivity graphs from smooth signals.",
            url="auto_examples/learn_graph",
            img="sphx_glr_learn_graph_006.png",
            alt="Learned graphs",
        ),
        dict(
            title="Statistics",
            text="Surrogate data to test connectivity against a null distribution.",
            url="auto_examples/surrogate_connectivity",
            img="sphx_glr_surrogate_connectivity_003.png",
            alt="Surrogate data",
        ),
    ],
}
intersphinx_mapping = {
    "mne": ("https://mne.tools/dev", None),
}
intersphinx_mapping.update(
    get_intersphinx_mapping(
        packages=set(
            """
matplotlib numpy pandas python scipy sklearn joblib nilearn pyqtgraph
""".strip().split()
        ),
    )
)
intersphinx_timeout = 5

# Resolve binder filepath_prefix. From the docs:
# "A prefix to append to the filepath in the Binder links. You should use this
# if you will store your built documentation in a sub-folder of a repository,
# instead of in the root."
# we will store dev docs in a `dev` subdirectory and all other docs in a
# directory "v" + version_str. E.g., "v0.3"
if "dev" in version:
    filepath_prefix = "dev"
else:
    filepath_prefix = "v{}".format(version)

os.environ["_MNE_BUILDING_DOC"] = "true"
scrapers = ["matplotlib"]
scrapers.append(mne.viz._scraper._MNEQtBrowserScraper())
scrapers = tuple(scrapers)
try:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        import pyvista
    pyvista.OFF_SCREEN = False
    pyvista.BUILDING_GALLERY = True
except Exception:
    pass
else:
    scrapers += ("pyvista",)
if "pyvista" in scrapers:
    import mne.viz._brain

    brain_scraper = mne.viz._brain._BrainScraper()
    scrapers = list(scrapers)
    scrapers.insert(scrapers.index("pyvista"), brain_scraper)
    scrapers = tuple(scrapers)

sphinx_gallery_conf = {
    "doc_module": "mne_connectivity",
    "reference_url": {
        "mne_connectivity": None,
    },
    "backreferences_dir": "generated",
    "plot_gallery": "True",  # Avoid annoying Unicode/bool default warning
    "within_subsection_order": ExampleTitleSortKey,
    "examples_dirs": ["../examples"],
    "gallery_dirs": ["auto_examples"],
    "filename_pattern": "^((?!sgskip).)*$",
    "matplotlib_animations": True,
    "reset_modules": ("matplotlib", "mne_connectivity_doc_utils.reset_modules"),
    "compress_images": ("images", "thumbnails"),
    "image_scrapers": scrapers,
    "expected_failing_examples": ["../examples/granger_causality.py"],
    "show_signature": False,
    "parallel": True,  # use sphinx-build's -j value
}

# sphinxcontrib-bibtex
bibtex_bibfiles = ["./references.bib"]
bibtex_style = "unsrt"
bibtex_footbibliography_header = ""

# sphinxcontrib-towncrier
towncrier_draft_working_directory = str(curpath.parent)

# Enable nitpicky mode - which ensures that all references in the docs
# resolve.

nitpicky = True
nitpick_ignore = []

suppress_warnings = [
    "config.cache",  # our rebuild is okay
]

rst_prolog = """
.. include:: /changes/names.inc
.. currentmodule:: mne_connectivity
"""


def fix_sklearn_inherited_docstrings(app, what, name, obj, options, lines):
    """Fix sklearn docstrings because they use autolink and we do not."""
    if (
        name.startswith("mne_connectivity.decoding.")
    ) and name.endswith(
        (
            ".get_metadata_routing",
            ".fit",
            ".fit_transform",
            ".set_output",
            ".transform",
        )
    ):
        if ":Parameters:" in lines:
            loc = lines.index(":Parameters:")
        else:
            loc = lines.index(":Returns:")
        lines.insert(loc, "")
        lines.insert(loc, ".. default-role:: autolink")
        lines.insert(loc, "")


def setup(app):
    """Set up the Sphinx app."""
    app.connect("autodoc-process-docstring", fix_sklearn_inherited_docstrings)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
