# Author: Adam Li <adam2392@gmail.com>
#
# License: BSD-3-Clause

import gc
import os
import warnings
from contextlib import contextmanager, suppress

import numpy as np
import pytest
from mne import EpochsArray, create_info, pick_info
from mne.utils import _check_qt_version
from packaging.version import Version


@pytest.fixture()
def data_make_full():
    """Create random data for _make_<method>_full tests."""
    # Simulate random data
    rng = np.random.default_rng(42)
    n_epochs, n_channels, n_times = 4, 3, 50
    sfreq = 100.0
    data = rng.standard_normal((n_epochs, n_channels, n_times))
    info = create_info(ch_names=n_channels, sfreq=sfreq, ch_types="eeg")
    return EpochsArray(data, info=info)


@pytest.fixture(params=["eeg", "directed", "symmetric", "symmetric-permuted"])
def sensor_pairs(request):
    """Build connections with known physical endpoints and expected figure titles."""
    from mne_connectivity import Connectivity

    # Distinct sensor names must stay distinct even if display labels replace "~".
    names = ["A~B", "A-B", "C"]
    kinds = ["eeg", "eeg", "eeg" if request.param == "eeg" else "dbs"]
    info = create_info(names, 100, kinds)
    for idx, ch in enumerate(info["chs"]):
        ch["loc"][:3] = [idx * 0.1, 0, 0]
    data = np.array([[1, 0.95, 0.75], [0.95, 1, 0.5], [0.75, 0.5, 1]])
    if request.param.startswith("symmetric"):
        order = [0, 2, 1] if request.param == "symmetric-permuted" else [0, 1, 2]
        info = pick_info(info, order)
        con = Connectivity(
            data[np.ix_(order, order)].ravel(),
            names=info.ch_names,
            n_nodes=3,
            indices="all",
            method="coh",
        )
        expected = {"EEG ~ EEG": [(0, 1)], "DBS ~ EEG": [(0, 2), (1, 2)]}
    else:
        con = Connectivity(
            data[[0, 0, 2], [1, 2, 1]],
            names=names,
            n_nodes=3,
            indices=([0, 0, 2], [1, 2, 1]),
        )
        expected = (
            {"": [(0, 1), (0, 2), (1, 2)]}
            if request.param == "eeg"
            else {"EEG ~ EEG": [(0, 1)], "EEG ~ DBS": [(0, 2)], "DBS ~ EEG": [(1, 2)]}
        )
    return con, info, expected, data


def has_pyvista():
    """Check that PyVista is installed."""
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            import pyvista  # noqa: F401
        return True
    except ImportError:
        return False


def has_pyvistaqt():
    """Check that PyVistaQt is installed."""
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            import pyvistaqt  # noqa: F401
        return True
    except ImportError:
        return False


def has_imageio_ffmpeg():
    """Check if imageio-ffmpeg is installed."""
    try:
        import imageio_ffmpeg  # noqa: F401

        return True
    except ImportError:
        return False


def pytest_configure(config):
    """Configure pytest options."""
    # Cap the number of threads each pytest-xdist worker uses, adapted from SciPy
    if os.getenv("OMP_NUM_THREADS") is None:
        from threadpoolctl import threadpool_limits

        xdist_worker_count = int(os.getenv("PYTEST_XDIST_WORKER_COUNT", "1"))
        max_threads = (os.cpu_count() or 2) // 2  # number of physical cores
        threads_per_worker = max(max_threads // xdist_worker_count, 1)
        # suppress e.g. AttributeError raised by older versions of OpenBLAS
        with suppress(Exception):
            threadpool_limits(threads_per_worker, user_api="blas")

    warning_lines = r"""
    error::
    ignore:.*`np.bool` is a deprecated alias.*:DeprecationWarning
    ignore:.*String decoding changed with h5py.*:FutureWarning
    ignore:.*SelectableGroups dict interface is deprecated.*:DeprecationWarning
    ignore:.*Converting `np.character` to a dtype is deprecated.*:DeprecationWarning
    ignore:.*distutils Version classes are deprecated.*:DeprecationWarning
    ignore:.*`np.MachAr` is deprecated.*:DeprecationWarning
    ignore:.*You are writing invalid netcdf features to file.*:UserWarning
    # for the persistence of metadata and Raw Annotations within mne-python
    # Epochs class
    ignore:.*There were no Annotations stored in.*:RuntimeWarning
    always::ResourceWarning
    # pydarkstyle
    ignore:.*Setting theme='dark' is not yet supported.*:RuntimeWarning
    # imageio-ffmpeg (still happening as of version 0.4.8):
    ignore:pkg_resources is deprecated as an API:DeprecationWarning
    ignore:Deprecated call to `pkg_resources.declare_namespace.*:DeprecationWarning
    # HDF5
    ignore:`product` is deprecated as of NumPy.*:DeprecationWarning
    """  # noqa: E501
    for warning_line in warning_lines.split("\n"):
        warning_line = warning_line.strip()
        if warning_line and not warning_line.startswith("#"):
            config.addinivalue_line("filterwarnings", warning_line)

    try:
        import pandas
    except ImportError:
        pass
    else:
        if Version(pandas.__version__) >= Version("3.1.0.dev0"):
            # TODO VERSION drop when MNE 1.14 is minimum (gh/mne-python/14446)
            config.addinivalue_line(
                "filterwarnings",
                "ignore:"
                ".+ is deprecated and will be removed in a future version.*:"
                "pandas.errors.Pandas4Warning",
            )


@pytest.fixture(autouse=True)
def close_all():
    """Close all matplotlib plots, regardless of test status."""
    import matplotlib.pyplot as plt

    yield
    plt.close("all")


@pytest.fixture(scope="session", autouse=True)
def matplotlib_config():
    """Configure matplotlib for viz tests."""
    import matplotlib
    from matplotlib import cbook

    # Allow for easy interactive debugging with a call like:
    #
    #     $ MNE_MPL_TESTING_BACKEND=Qt5Agg pytest mne/viz/tests/test_raw.py -k annotation -x --pdb  # noqa: E501
    #
    try:
        want = os.environ["MNE_MPL_TESTING_BACKEND"]
    except KeyError:
        want = "agg"  # don't pop up windows
    with warnings.catch_warnings(record=True):  # ignore warning
        warnings.filterwarnings("ignore")
        matplotlib.use(want, force=True)
    import matplotlib.pyplot as plt

    assert plt.get_backend() == want
    # overwrite some params that can horribly slow down tests that
    # users might have changed locally (but should not otherwise affect
    # functionality)
    plt.ioff()
    plt.rcParams["figure.dpi"] = 100

    # Make sure that we always reraise exceptions in handlers
    orig = cbook.CallbackRegistry

    class CallbackRegistryReraise(orig):
        def __init__(self, exception_handler=None, signals=None):
            super().__init__(exception_handler)

    cbook.CallbackRegistry = CallbackRegistryReraise


@pytest.fixture
def garbage_collect():
    """Garbage collect on exit."""
    yield
    gc.collect()


@pytest.fixture(params=["pyvistaqt"])
def renderer(request, garbage_collect):
    """Yield the 3D backends."""
    with _use_backend(request.param, interactive=False) as renderer:
        yield renderer


@pytest.fixture(params=["pyvistaqt"])
def renderer_pyvistaqt(request, garbage_collect):
    """Yield the PyVista backend."""
    with _use_backend(request.param, interactive=False) as renderer:
        yield renderer


@pytest.fixture(params=["notebook"])
def renderer_notebook(request):
    """Yield the 3D notebook renderer."""
    with _use_backend(request.param, interactive=False) as renderer:
        yield renderer


@pytest.fixture(scope="module", params=["pyvistaqt"])
def renderer_interactive_pyvistaqt(request):
    """Yield the interactive PyVista backend."""
    with _use_backend(request.param, interactive=True) as renderer:
        yield renderer


@pytest.fixture(scope="module", params=["pyvistaqt"])
def renderer_interactive(request):
    """Yield the interactive 3D backends."""
    with _use_backend(request.param, interactive=True) as renderer:
        if renderer._get_3d_backend() == "mayavi":
            with warnings.catch_warnings(record=True):
                try:
                    pass  # noqa: E401, analysis:ignore
                except Exception:
                    pytest.skip("Requires PySurfer")
        yield renderer


@contextmanager
def _use_backend(backend_name, interactive):
    from mne.viz.backends.renderer import _use_test_3d_backend

    _check_skip_backend(backend_name)
    with _use_test_3d_backend(backend_name, interactive=interactive):
        from mne.viz.backends import renderer

        try:
            yield renderer
        finally:
            renderer.backend._close_all()


def _check_skip_backend(name):
    if name in ("pyvistaqt", "notebook"):
        if not has_pyvista():
            pytest.skip("Test skipped, requires pyvista.")
        if not has_imageio_ffmpeg():
            pytest.skip("Test skipped, requires imageio-ffmpeg")
    if name == "pyvistaqt" and not _check_qt_version():
        pytest.skip("Test skipped, requires Python Qt bindings.")
    if name == "pyvistaqt" and not has_pyvistaqt():
        pytest.skip("Test skipped, requires pyvistaqt")
