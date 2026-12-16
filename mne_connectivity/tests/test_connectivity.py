# Authors: Adam Li <adam2392@gmail.com>
#
# License: BSD (3-clause)

import itertools
import os
from functools import partial
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from mne import create_info, make_fixed_length_epochs
from mne.annotations import Annotations
from mne.epochs import BaseEpochs
from mne.io import RawArray
from mne.utils import check_version
from numpy.testing import assert_allclose, assert_array_equal

from mne_connectivity import (
    Connectivity,
    EpochConnectivity,
    EpochSpectralConnectivity,
    EpochSpectroTemporalConnectivity,
    EpochTemporalConnectivity,
    EpochVARConnectivity,
    SpectralConnectivity,
    SpectroTemporalConnectivity,
    TemporalConnectivity,
    VARConnectivity,
    envelope_correlation,
    phase_slope_index,
    phase_slope_index_time,
    read_connectivity,
    spectral_connectivity_epochs,
    spectral_connectivity_time,
    vector_auto_regression,
    wsmi,
)


def _make_test_epochs():
    sfreq = 50.0
    n_signals = 3
    n_epochs = 10
    n_times = 500
    rng = np.random.default_rng(42)
    data = rng.standard_normal((n_signals, n_epochs * n_times))

    # create Epochs
    info = create_info(
        np.arange(n_signals).astype(str).tolist(), sfreq=sfreq, ch_types="eeg"
    )
    onset = [0, 0.5, 3]
    duration = [0, 0, 0]
    description = ["test1", "test2", "test3"]
    annots = Annotations(onset=onset, duration=duration, description=description)
    raw = RawArray(data, info)
    raw = raw.set_annotations(annots)
    epochs = make_fixed_length_epochs(raw, duration=1, preload=True)

    # make sure Epochs has metadata
    epochs.add_annotations_to_metadata()
    return epochs


def _prep_correct_connectivity_input(
    conn_cls, n_nodes=3, tril=False, n_epochs=4, indices=None, n_components=0
):
    correct_numpy_shape = []

    extra_kwargs = dict()
    if conn_cls.is_epoched:
        correct_numpy_shape.append(n_epochs)

    if conn_cls in (VARConnectivity, EpochVARConnectivity):
        assert indices is None
        assert tril is False
        assert n_components == 0

    if indices is None:
        if tril:
            correct_numpy_shape.append((n_nodes - 1) * n_nodes // 2)
        else:
            correct_numpy_shape.append(n_nodes**2)
    else:
        correct_numpy_shape.append(len(indices[0]))

    if n_components:
        correct_numpy_shape.append(n_components)
        extra_kwargs["components"] = np.arange(n_components) + 1

    if conn_cls in (
        SpectralConnectivity,
        SpectroTemporalConnectivity,
        EpochSpectralConnectivity,
        EpochSpectroTemporalConnectivity,
    ):
        extra_kwargs["freqs"] = np.arange(4)
        correct_numpy_shape.append(4)
    if conn_cls in (
        TemporalConnectivity,
        SpectroTemporalConnectivity,
        EpochTemporalConnectivity,
        EpochSpectroTemporalConnectivity,
    ):
        extra_kwargs["times"] = np.arange(3)
        correct_numpy_shape.append(3)
    if conn_cls in (VARConnectivity, EpochVARConnectivity):
        extra_kwargs["lags"] = np.arange(3)
        correct_numpy_shape.append(3)

    return correct_numpy_shape, extra_kwargs


@pytest.mark.parametrize(
    "conn_cls",
    [
        Connectivity,
        EpochConnectivity,
        SpectralConnectivity,
        TemporalConnectivity,
        SpectroTemporalConnectivity,
        EpochTemporalConnectivity,
        EpochSpectralConnectivity,
        EpochSpectroTemporalConnectivity,
    ],
)
def test_connectivity_containers(conn_cls):
    """Test connectivity classes."""
    n_epochs = 4
    n_nodes = 3
    data = [
        [1, 0, 0],
        [3, 4, 5],
        [0, 1, 2],
    ]
    bad_numpy_input = np.zeros((3, 3, 4, 5, 6))
    bad_indices = ([1, 0], [2])

    if conn_cls.is_epoched:
        bad_numpy_input = np.zeros((3, 3, 3, 4, 5, 6))

    correct_numpy_shape, extra_kwargs = _prep_correct_connectivity_input(
        conn_cls, n_nodes=n_nodes, tril=False, n_epochs=n_epochs
    )

    correct_numpy_input = np.ones(correct_numpy_shape)

    # test initialization error checks
    with pytest.raises(
        TypeError, match="Connectivity data must be passed in as a numpy array"
    ):
        conn_cls(data=data, n_nodes=2, **extra_kwargs)
    with pytest.raises(RuntimeError, match="Data"):
        conn_cls(data=bad_numpy_input, n_nodes=2, **extra_kwargs)
    with pytest.raises(ValueError, match="If indices are passed"):
        conn_cls(
            data=correct_numpy_input, indices=bad_indices, n_nodes=2, **extra_kwargs
        )
    with pytest.raises(ValueError, match="Invalid value for the 'indices' parameter"):
        conn_cls(data=correct_numpy_input, indices="square", n_nodes=2, **extra_kwargs)

    # test connectivity instantiation with 'all's
    conn = conn_cls(data=correct_numpy_input, n_nodes=3, indices="all", **extra_kwargs)
    with pytest.raises(ValueError, match="If `indices` is 'all'"):
        conn_cls(data=correct_numpy_input, n_nodes=2, indices="all", **extra_kwargs)

    # test that get_data works as intended
    assert conn.shape == tuple(correct_numpy_shape)
    assert conn.get_data(output="raveled").shape == tuple(correct_numpy_shape)
    assert conn.get_data(output="dense").ndim == len(correct_numpy_shape) + 1

    # test renaming nodes error checks
    with pytest.raises(ValueError, match="Name"):
        conn.rename_nodes({"100": "new_name"})
    with pytest.raises(ValueError, match="mapping must be"):
        conn.rename_nodes(["0", "new_name"])
    with pytest.raises(ValueError, match="New channel names"):
        conn.rename_nodes({"0": "1"})

    # test renaming nodes
    orig_names = conn.names
    conn.rename_nodes({"0": "new_name"})
    new_names = conn.names
    assert all(
        [
            name_1 == name_2
            for name_1, name_2 in zip(orig_names, new_names)
            if name_2 != "new_name"
        ]
    )
    conn.rename_nodes(lambda x: "0" if x == "new_name" else x)
    assert_array_equal(orig_names, conn.names)

    # test connectivity instantiation with indices
    indices = ([0, 1], [1, 0])
    indexed_numpy_shape, index_kwargs = _prep_correct_connectivity_input(
        conn_cls, n_nodes=n_nodes, tril=False, n_epochs=n_epochs, indices=indices
    )
    indexed_numpy_input = np.ones(indexed_numpy_shape)
    conn2 = conn_cls(
        data=indexed_numpy_input, n_nodes=2, indices=indices, **index_kwargs
    )
    conn3 = conn_cls(
        data=indexed_numpy_input, n_nodes=3, indices=indices, **index_kwargs
    )

    # the number of nodes helps define the full dense output, but
    # if unraveled, with indices then they should match exactly
    assert_array_equal(conn2.get_data(), conn3.get_data())

    # test getting data with indices specified
    with pytest.raises(ValueError, match="The number of indices"):
        conn_cls(data=correct_numpy_input, n_nodes=3, indices=indices, **extra_kwargs)

    # test lower-/upper-triangular input
    correct_numpy_shape, extra_kwargs = _prep_correct_connectivity_input(
        conn_cls, n_nodes=3, tril=True
    )
    correct_numpy_input = np.ones(correct_numpy_shape)

    for indices in ["lower", "upper"]:
        with pytest.raises(ValueError, match="If `indices` is 'lower' or 'upper'"):
            conn_cls(
                data=correct_numpy_input, n_nodes=2, indices=indices, **extra_kwargs
            )
        tri_conn = conn_cls(
            data=correct_numpy_input,
            n_nodes=n_nodes,
            indices=indices,
            method="coh",  # use a method where we can auto-fill missing values
            **extra_kwargs,
        )
        assert tri_conn.n_nodes == n_nodes

        # test that conversion to dense maps properly
        dense_out = tri_conn.get_data(missing=np.nan)
        if conn_cls.is_epoched:
            dense_out = np.moveaxis(dense_out, 0, -1)  # move epochs for indexing
            correct_numpy_input = np.moveaxis(correct_numpy_input, 0, -1)
        tril_inds = np.tril_indices(n_nodes, k=-1)
        triu_inds = np.triu_indices(n_nodes, k=1)
        if indices == "lower":
            assert_array_equal(dense_out[tril_inds], correct_numpy_input)
            assert_array_equal(dense_out[triu_inds], np.nan)
        else:
            assert_array_equal(dense_out[triu_inds], correct_numpy_input)
            assert_array_equal(dense_out[tril_inds], np.nan)
        if conn_cls.is_epoched:
            correct_numpy_input = np.moveaxis(correct_numpy_input, -1, 0)

    # raveled shape should be the same
    assert_array_equal(tri_conn.get_data(output="raveled").shape, correct_numpy_shape)

    # should be ([n_epochs], n_nodes, n_nodes, ...) dense shape
    dense_shape = []
    if conn_cls.is_epoched:
        dense_shape.append(n_epochs)
    dense_shape.extend([n_nodes, n_nodes])
    assert all(
        [
            tri_conn.get_data(output="dense").shape[idx] == dense_shape[idx]
            for idx in range(len(dense_shape))
        ]
    )


@pytest.mark.parametrize(
    "conn_cls",
    [
        Connectivity,
        EpochConnectivity,
        SpectralConnectivity,
        TemporalConnectivity,
        SpectroTemporalConnectivity,
        EpochTemporalConnectivity,
        EpochSpectralConnectivity,
        EpochSpectroTemporalConnectivity,
    ],
)
def test_connectivity_containers_multivariate(conn_cls):
    """Test that connectivity containers work properly with multivariate data.

    Don't test VARConnectivity or EpochVARConnectivity, since this isn't supported.
    """
    indices = (
        np.array([[0, 1], [0, 1], [2, 3]]),
        np.array([[2, 3], [4, 5], [4, 5]]),
    )  # should map to upper-triangular elements

    # Find individual channels and nodes (sets of channels) in the data
    chans, nodes = set(), set()
    for seed, target in zip(*indices):
        for ch in seed:
            chans.add(ch)
        for ch in target:
            chans.add(ch)
        nodes.add(tuple(seed))
        nodes.add(tuple(target))

    # Create connectivity container
    correct_numpy_shape, index_kwargs = _prep_correct_connectivity_input(
        conn_cls, n_nodes=len(chans), indices=indices, n_components=2
    )
    data = np.ones(correct_numpy_shape, dtype=np.float64)
    con = conn_cls(data=data, indices=indices, n_nodes=len(chans), **index_kwargs)

    # Check no manipulation is performed for raveled output
    matrix = con.get_data(output="raveled")
    assert isinstance(matrix, np.ndarray)  # just data expected
    assert_array_equal(data, matrix)

    # Check that output gets mapped to new space for dense output
    out = con.get_data(output="dense", missing=np.nan)
    assert isinstance(out, tuple)  # data and multivariate_nodes expected
    assert len(out) == 2
    matrix, multivariate_nodes = out
    assert isinstance(matrix, np.ndarray)
    assert isinstance(multivariate_nodes, tuple)
    assert np.all(isinstance(ind, np.ndarray) for ind in multivariate_nodes)
    assert set(tuple(ind) for ind in multivariate_nodes) == nodes
    triu_indices = np.triu_indices(len(nodes), k=1)
    if conn_cls.is_epoched:
        assert_array_equal(matrix[:, *triu_indices], data)
    else:
        assert_array_equal(matrix[*triu_indices], data)

    # Check that indices need to be specified for multivariate data
    error_msg = (
        "`components` are present in `kwargs`, which is a term reserved for "
        "multivariate connectivity methods."
    )
    with pytest.raises(
        ValueError,
        match=error_msg,
    ):
        conn_cls(data=data, n_nodes=len(chans), indicess="all", **index_kwargs)
    with pytest.raises(
        ValueError,
        match=error_msg,
    ):
        conn_cls(
            data=data,
            n_nodes=len(chans),
            indicess=(np.arange(3), np.arange(3)),
            **index_kwargs,
        )


@pytest.mark.parametrize("conn_cls", [VARConnectivity, EpochVARConnectivity])
def test_var_connectivity_containers(conn_cls):
    """Test that VAR connectivity containers work properly."""
    # Construct test data
    n_epochs, n_nodes = 4, 3
    correct_numpy_shape, extra_kwargs = _prep_correct_connectivity_input(
        conn_cls, n_nodes=n_nodes, tril=False, n_epochs=n_epochs
    )
    data = np.ones(correct_numpy_shape)

    # Test initialization error checks
    with pytest.raises(
        ValueError, match="`indices` should not be provided for VAR models."
    ):
        conn_cls(data=data, indices="all", n_nodes=2, **extra_kwargs)
    with pytest.raises(
        NotImplementedError,
        match="VAR models with multiple components are not currently supported.",
    ):
        mv_data = np.expand_dims(data, axis=-1)  # add components dim
        conn_cls(data=mv_data, n_nodes=2, components=np.arange(1), **extra_kwargs)

    # Test that connectivity container can be instantiated properly
    conn = conn_cls(data=data, n_nodes=n_nodes, **extra_kwargs)
    assert conn.indices == "all"
    assert conn.shape == tuple(correct_numpy_shape)

    # Test that `get_data` works as intended
    assert_array_equal(conn.get_data(output="raveled"), data)
    dense_shape = []  # should be ([n_epochs], n_nodes, n_nodes, ...) dense shape
    if conn_cls.is_epoched:
        dense_shape.append(n_epochs)
    dense_shape.extend([n_nodes, n_nodes, len(extra_kwargs["lags"])])
    for output in ["dense", "compact"]:  # compact is alias for dense with 'all' indices
        assert conn.get_data(output).shape == tuple(dense_shape)


def test_get_data_error_catch():
    """Test that bad calls are caught for get_data()."""
    n_nodes = 3
    con = Connectivity(
        data=np.arange(n_nodes**2),
        n_nodes=n_nodes,
        indices="all",
        method="coh",  # use known method that support filling missing values
    )

    # Check bad output is caught
    with pytest.raises(ValueError, match="Invalid value for the 'output' parameter"):
        con.get_data(output="square")

    # Check bad missing is caught
    with pytest.raises(
        TypeError, match="`missing` must be an instance of str or numeric"
    ):
        con.get_data(missing=True)
    with pytest.raises(ValueError, match="Invalid value for the 'missing' parameter"):
        con.get_data(missing="warn")

    # Check that non-all-to-all indices errors when trying to fill missing values
    non_all_indices = ([0, 1], [1, 0])
    con_non_all = Connectivity(
        data=np.arange(len(non_all_indices[0])),
        n_nodes=n_nodes,
        indices=non_all_indices,
    )
    with pytest.raises(
        ValueError,
        match=(
            "Cannot fill missing values for connectivity data when indices are "
            "specified"
        ),
    ):
        con_non_all.get_data("dense")

    # Check that unknown method errors when trying to fill missing values
    for indices in ["lower", "upper"]:
        con_bad_meth = Connectivity(
            data=np.arange(n_nodes * (n_nodes - 1) // 2),
            n_nodes=n_nodes,
            indices=indices,
            method="who_knows",
        )
        with pytest.raises(
            ValueError,
            match="Cannot fill missing values for connectivity data for the method",
        ):
            con_bad_meth.get_data()


def test_make_full_with_indices():
    """Test filling missing values in connectivity data with tuple indices."""
    n_nodes = 3
    correct_numpy_input = np.arange(n_nodes**2)

    # Check that connectivity data with explicit all-to-all indices works
    indices = np.unravel_index(np.arange(n_nodes**2), (n_nodes, n_nodes))
    con_ind = Connectivity(data=correct_numpy_input, n_nodes=n_nodes, indices=indices)
    con_all = Connectivity(data=correct_numpy_input, n_nodes=n_nodes, indices="all")
    assert_array_equal(con_ind.get_data("dense"), con_all.get_data())


@pytest.mark.skipif(
    not check_version("mne", "1.10"), reason="Requires MNE v1.10.0 or higher"
)  # Taper weights in TFR objects added in MNE v1.10.0
# Time-resolved CIPLV can involve division by zero on diagonal
@pytest.mark.filterwarnings("ignore:divide by zero encountered in divide")
@pytest.mark.parametrize("kind", ["epochs", "time"])
def test_make_spec_conn_full(data_make_full, kind):
    """Test that filling missing values in spectral conn methods works correctly.

    For some methods, diagonal can be spurious depending on sample size, so we ignore it
    for those methods.
    """
    n_channels = data_make_full.info["nchan"]
    methods = ("coh", "cohy", "imcoh", "plv", "ciplv", "pli", "wpli")
    ignore_diag_methods = ("pli", "wpli", "pli2_unbiased", "dpli", "wpli2_debiased")

    # Get spectral coeffs
    if kind == "epochs":
        coeffs = data_make_full.compute_psd(
            method="welch", average=None, output="complex"
        )
        methods += ("ppc", "pli2_unbiased", "dpli", "wpli2_debiased")
        conn_func = spectral_connectivity_epochs
    else:  # kind == "time"
        coeffs = data_make_full.compute_tfr(
            method="morlet", freqs=np.arange(15, 20), n_cycles=3, output="complex"
        )
        ignore_diag_methods += ("ciplv",)  # Can have inf diag
        conn_func = partial(spectral_connectivity_time, average=True)

    # Compute connectivity
    lower = conn_func(coeffs, method=methods, indices="lower")
    upper = conn_func(coeffs, method=methods, indices="upper")
    indices_all = np.unravel_index(np.arange(n_channels**2), (n_channels, n_channels))
    full = conn_func(coeffs, method=methods, indices=indices_all)

    # Check results are equivalent
    for this_lower, this_upper, this_full in zip(lower, upper, full, strict=True):
        lower_data = this_lower.get_data()
        upper_data = this_upper.get_data()
        full_data = this_full.get_data("dense")
        assert_allclose(lower_data, upper_data, atol=1e-6)
        if this_lower.method in ignore_diag_methods:
            lower_data[np.diag_indices(n_channels)] = 0.0
            full_data[np.diag_indices(n_channels)] = 0.0
        assert_allclose(lower_data, full_data, atol=1e-6)


@pytest.mark.skipif(
    not check_version("mne", "1.10"), reason="Requires MNE v1.10.0 or higher"
)  # Taper weights in TFR objects added in MNE v1.10.0
@pytest.mark.parametrize("kind", ["epochs", "time"])
def test_make_psi_full(data_make_full, kind):
    """Test that filling missing values in PSI data works correctly."""
    n_channels = data_make_full.info["nchan"]

    # Get spectral coeffs
    if kind == "epochs":
        coeffs = data_make_full.compute_psd(
            method="welch", average=None, output="complex"
        )
    else:  # kind == "time"
        coeffs = data_make_full.compute_tfr(
            method="morlet", freqs=np.arange(15, 20), n_cycles=3, output="complex"
        )

    # Compute connectivity
    lower = phase_slope_index(coeffs, indices="lower")
    upper = phase_slope_index(coeffs, indices="upper")
    indices_all = np.unravel_index(np.arange(n_channels**2), (n_channels, n_channels))
    full = phase_slope_index(coeffs, indices=indices_all)

    # Check results are equivalent
    assert_allclose(lower.get_data(), upper.get_data(), atol=1e-6)
    assert_allclose(lower.get_data(), full.get_data("dense"), atol=1e-6)


@pytest.mark.parametrize("weighted", [True, False])
def test_make_smi_full(data_make_full, weighted):
    """Test that filling missing values in SMI data works correctly."""
    n_channels = data_make_full.info["nchan"]

    # Compute connectivity
    lower = wsmi(data_make_full, kernel=3, tau=1, indices="lower", weighted=weighted)
    upper = wsmi(data_make_full, kernel=3, tau=1, indices="upper", weighted=weighted)
    indices_all = np.unravel_index(np.arange(n_channels**2), (n_channels, n_channels))
    full = wsmi(data_make_full, kernel=3, tau=1, indices=indices_all, weighted=weighted)

    # Check results are equivalent
    assert_allclose(lower.get_data(), upper.get_data(), atol=1e-6)
    assert_allclose(lower.get_data(), full.get_data("dense"), atol=1e-6)


@pytest.mark.skipif(find_spec("h5netcdf") is None, reason="IO requires h5netcdf")
@pytest.mark.parametrize(
    "conn_cls",
    [
        Connectivity,
        EpochConnectivity,
        SpectralConnectivity,
        TemporalConnectivity,
        SpectroTemporalConnectivity,
        EpochTemporalConnectivity,
        EpochSpectralConnectivity,
        EpochSpectroTemporalConnectivity,
        VARConnectivity,
        EpochVARConnectivity,
    ],
)
def test_io(conn_cls, tmpdir):
    """Test writing and reading connectivity data."""
    n_nodes = 2
    correct_numpy_shape, extra_kwargs = _prep_correct_connectivity_input(
        conn_cls, n_nodes=n_nodes, tril=False
    )

    correct_numpy_input = np.ones(correct_numpy_shape)

    # create the connectivity data structure
    conn = conn_cls(data=correct_numpy_input, n_nodes=n_nodes, **extra_kwargs)

    # temporary conn save
    fname = os.path.join(tmpdir, "connectivity.h5")
    conn.save(fname)

    # re-read the file in
    new_conn = read_connectivity(fname)

    # assert these two objects are the same
    assert_array_equal(conn.names, new_conn.names)
    assert conn.dims == new_conn.dims
    for key, val in conn.coords.items():
        assert_array_equal(val, new_conn.coords[key])
    assert_array_equal(conn.get_data(), new_conn.get_data())


@pytest.mark.skipif(find_spec("h5netcdf") is None, reason="IO requires h5netcdf")
@pytest.mark.parametrize(
    "method_old_new",
    [
        ("envelope correlation", "env_corr_orth"),
        ("phase-slope-index", "psi"),
        ("SMI", "smi"),
        ("wSMI", "wsmi"),
    ],
)
def test_deprecated_method_renaming_io(method_old_new, tmpdir):
    """Test that deprecated methods are renamed when reading in connectivity data.

    Test VAR methods separately, as this additionally involves packaging into a new
    container class.
    """
    method_old, method_new = method_old_new

    # Save connectivity container with deprecated method name
    n_nodes = 3
    data = np.ones((n_nodes**2,))
    conn = Connectivity(data=data, n_nodes=n_nodes, method=method_old)
    conn.save(os.path.join(tmpdir, "connectivity.h5"))

    # Read the connectivity container back in
    with pytest.warns(
        RuntimeWarning, match=f"The '{method_old}' method name was deprecated"
    ):
        new_conn = read_connectivity(os.path.join(tmpdir, "connectivity.h5"))

    # Assert that the method has been renamed
    assert new_conn.method == method_new


@pytest.mark.skipif(find_spec("h5netcdf") is None, reason="IO requires h5netcdf")
@pytest.mark.parametrize("dynamic", [True, False])
@pytest.mark.parametrize("n_lags", [1, 3])
def test_deprecated_var_io(dynamic, n_lags, tmpdir):
    """Test that deprecated VAR models get renamed and moved to VAR containers."""
    n_nodes = 3
    expected_shape = (n_nodes**2,)
    conn_kwargs = dict()
    if dynamic:
        expected_shape = (4,) + expected_shape
        method = "Time-varying VAR"
    else:
        method = "VAR"
    if n_lags > 1:
        method += "(p)"
        expected_shape += (n_lags,)
        conn_kwargs["times"] = list(range(n_lags))
    else:
        # Old VAR models did not have a lags dimension for models with order of 1
        method += "(1)"
    data = np.ones(expected_shape)
    if dynamic and n_lags > 1:
        cls = EpochTemporalConnectivity
    elif dynamic and n_lags == 1:
        cls = EpochConnectivity
    elif not dynamic and n_lags > 1:
        cls = TemporalConnectivity
    else:
        cls = Connectivity

    # Save deprecated VAR model
    conn = cls(data=data, n_nodes=n_nodes, method=method, **conn_kwargs)
    conn.xarray.attrs["lags"] = n_lags  # lags were a kwarg, not a dim coordinate
    conn.save(os.path.join(tmpdir, "connectivity.h5"))

    # Read the connectivity container back in
    method_escaped = method.replace("(", r"\(").replace(")", r"\)")
    with pytest.warns(
        RuntimeWarning, match=f"The '{method_escaped}' method name was deprecated"
    ):
        with pytest.warns(
            RuntimeWarning,
            match="Storing VAR models outside of the VARConnectivity",
        ):
            new_conn = read_connectivity(os.path.join(tmpdir, "connectivity.h5"))
    assert isinstance(
        new_conn, VARConnectivity if not dynamic else EpochVARConnectivity
    )
    assert new_conn.method == "var"
    assert new_conn.dims == tuple(dim for dim in conn.dims if dim != "times") + (
        "lags",
    )
    assert_array_equal(new_conn.lags, np.arange(n_lags))


@pytest.mark.skipif(find_spec("h5netcdf") is None, reason="IO requires h5netcdf")
@pytest.mark.parametrize(
    "conn_cls",
    [
        EpochConnectivity,
        EpochTemporalConnectivity,
        EpochSpectralConnectivity,
        EpochSpectroTemporalConnectivity,
        EpochVARConnectivity,
    ],
)
@pytest.mark.parametrize("has_metadata", [False, True])
def test_append(conn_cls, has_metadata, tmp_path):
    """Test appending connectivity data."""
    correct_numpy_shape, extra_kwargs = _prep_correct_connectivity_input(
        conn_cls, n_nodes=2, tril=False, n_epochs=4
    )
    correct_numpy_input = np.ones(correct_numpy_shape)

    events = np.zeros((correct_numpy_input.shape[0], 3), dtype=int)
    events[:, -1] = 1  # event ID
    events[:, 0] = np.linspace(0, 3, len(events))

    # create the connectivity data structure
    metadata = pd.DataFrame({"batch": [0] * len(events)}) if has_metadata else None
    conn = conn_cls(
        data=correct_numpy_input,
        n_nodes=2,
        events=events,
        event_id={"event_1": 1},
        metadata=metadata,
        **extra_kwargs,
    )

    # create a copy of the connectivity
    conn_2 = conn.copy()
    if has_metadata:
        conn_2.metadata["batch"] = 1

    # the same event key must not map to different values
    conn_2.events[:, 2] = 2
    conn_2.event_id["event_1"] = 2
    with pytest.raises(ValueError, match="event_id values must be the same"):
        conn.append(conn_2)
    conn_2.event_id["event_2"] = conn_2.event_id.pop("event_1")

    # append epochs
    conn.append(conn_2)
    assert conn.n_epochs == conn_2.n_epochs * 2
    assert len(conn.events) == conn.n_epochs
    assert conn.event_id == {"event_1": 1, "event_2": 2}
    if has_metadata:
        assert conn.metadata["batch"].tolist() == [0] * len(events) + [1] * len(events)
        assert_array_equal(conn.metadata.index, conn.coords["epochs"])
        assert len(conn_2.metadata) == len(events)
    else:
        assert conn.metadata.empty

    fname = tmp_path / "connectivity.h5"
    conn.save(fname)
    reloaded = read_connectivity(fname)
    assert_array_equal(reloaded.metadata.to_numpy(), conn.metadata.to_numpy())
    conn.append(reloaded)
    assert conn.n_epochs == 2 * reloaded.n_epochs
    assert_array_equal(conn.selection, np.arange(conn.n_epochs))
    assert_array_equal(conn.coords["epochs"], conn.selection)
    if has_metadata:
        assert_array_equal(conn.metadata.index, conn.selection)
    assert_array_equal(conn.events, np.tile(reloaded.events, (2, 1)))


@pytest.mark.parametrize(
    "change, match",
    [
        (dict(names=["B", "A"]), "node_names"),
        (dict(indices=([1], [0])), "indices"),
        (dict(method="plv"), "method"),
        (dict(spec_method="fourier"), "spec_method"),
    ],
)
def test_append_attributes(change, match):
    """Do not silently label the second block with the first block's attributes."""
    kwargs = dict(n_nodes=2, names=["A", "B"], indices=([0], [1]), method="coh")
    first = EpochConnectivity(np.array([[0.2]]), **kwargs)
    second = EpochConnectivity(np.array([[0.8]]), **(kwargs | change))
    with pytest.raises(ValueError, match=match):
        first.append(second)
    assert_array_equal(first.get_data("raveled"), [[0.2]])


@pytest.mark.parametrize(
    "cls, dim",
    [
        (EpochVARConnectivity, "lags"),
        (EpochSpectralConnectivity, "freqs"),
        (EpochTemporalConnectivity, "times"),
        (EpochConnectivity, "components"),
    ],
)
def test_append_coordinates(cls, dim):
    """Non-epoch bins must match, even for equal-length axes."""
    kwargs = dict(n_nodes=2)
    if dim == "components":
        kwargs["indices"] = ([[0]], [[1]])
    data = np.ones((1, 1 if dim == "components" else 4, 2))
    first = cls(data, **kwargs, **{dim: [1, 2]})
    last = 2.000001 if dim in ("freqs", "times") else 3
    second = cls(data, **kwargs, **{dim: [1, last]})
    with pytest.raises(ValueError, match=dim):
        first.append(second)
    if dim == "components":
        with pytest.raises(ValueError, match="dimensions"):
            first.append(cls(data[..., 0], **kwargs))


@pytest.mark.skipif(find_spec("h5netcdf") is None, reason="IO requires h5netcdf")
@pytest.mark.parametrize("bands", [[np.arange(4)], [np.arange(2), np.arange(2, 4)]])
def test_append_psi(bands, tmp_path):
    """PSI frequency bands can change representation, but not values, on disk."""
    conn = EpochSpectralConnectivity(
        np.ones((1, 4, len(bands))),
        n_nodes=2,
        method="psi",
        freqs=[band.mean() for band in bands],
        freqs_computed=bands,
    )
    fname = tmp_path / "psi.h5"
    conn.save(fname)
    other = read_connectivity(fname)
    conn.append(other)
    combined = conn.combine_freqs()
    combined.append(other.combine_freqs())
    assert combined.n_epochs == 3
    other.attrs["freqs_computed"] = [band + 1 for band in bands]
    with pytest.raises(ValueError, match="freqs_computed"):
        conn.append(other)


def test_append_no_events():
    """Keep positional epoch numbers even without events."""
    indices = (np.array([0], dtype=np.int32), np.array([1], dtype=np.int32))
    first = EpochConnectivity(np.ones((1, 1)), n_nodes=2, indices=indices)
    first.coords["epochs"].attrs["units"] = "trials"
    data = np.zeros((2, 1))
    with pytest.raises(ValueError, match="indices"):
        first.append(EpochConnectivity(data, n_nodes=2, indices=([[0]], [[1]])))
    first.append(EpochConnectivity(data, n_nodes=2, indices=([0], [1])))
    assert first.events.shape == (0, 3)
    assert_array_equal(first.coords["epochs"], [0, 1, 2])
    assert first.coords["epochs"].attrs["units"] == "trials"
    assert_array_equal(first.get_data("raveled"), [[1], [0], [0]])


def test_append_numeric_attrs():
    """Equal numeric attributes need not use the same scalar type."""
    kwargs = dict(n_nodes=2, lags=[1], context=1 + 2j)
    first = EpochVARConnectivity(np.ones((1, 4, 1)), l2_reg=0, **kwargs)
    second = EpochVARConnectivity(np.ones((1, 4, 1)), l2_reg=0.0, **kwargs)
    first.append(second)
    second.attrs["l2_reg"] = 1e-10
    with pytest.raises(ValueError, match="l2_reg"):
        first.append(second)


@pytest.mark.parametrize("field", ["events", "metadata"])
def test_append_partial_epochs(field):
    """Do not lose the correspondence between epochs and their annotations."""
    values = np.array([[0, 0, 1]]) if field == "events" else pd.DataFrame({"a": [1]})
    first = EpochConnectivity(np.ones((1, 4)), n_nodes=2, **{field: values})
    for kwargs in ({}, {field: values}):
        second = EpochConnectivity(np.ones((2, 4)), n_nodes=2, **kwargs)
        for left, right in ((first, second), (second, first)):
            with pytest.raises(ValueError, match=field):
                left.append(right)
    assert first.n_epochs == 1
    assert second.n_epochs == 2


def test_append_empty():
    """Empty blocks must not change the event dtype or truncate spatial maps."""
    indices = ([[0]], [[1]])
    maps = np.ones((2, 1, 1, 1))
    empty = EpochConnectivity(
        np.empty((0, 1)), n_nodes=2, indices=indices, patterns=maps[:, :0]
    )
    assert empty.coords["epochs"].dtype.kind == "i"
    block = EpochConnectivity(
        np.ones((1, 1)),
        n_nodes=2,
        indices=indices,
        patterns=maps,
        filters=-maps,
        events=np.array([[0, 0, 1]]),
    )
    with pytest.warns(RuntimeWarning, match="was empty"):
        block.append(empty)
    empty.append(block)
    assert empty.events.dtype.kind == "i"
    assert_array_equal(empty.events, [[0, 0, 1]])
    assert_array_equal(empty.attrs["patterns"], maps)
    assert_array_equal(empty.attrs["filters"], -maps)


def test_append_extra_coords():
    """Preserve custom epoch labels and require matching non-epoch coordinates."""
    metadata = pd.DataFrame({"batch": [0]}, index=pd.Index([0], name="trial"))
    first = EpochConnectivity(np.ones((1, 4)), n_nodes=2, metadata=metadata)
    second = first.copy()
    first.coords["sensor"] = ("connections", list("ABCD"))
    with pytest.raises(ValueError, match="coord"):
        first.append(second)
    second.coords["sensor"] = ("connections", list("DCBA"))
    with pytest.raises(ValueError, match="sensor"):
        first.append(second)
    second.coords["sensor"] = ("epochs", ["A"])
    with pytest.raises(ValueError, match="coord"):
        first.append(second)
    second.coords["sensor"] = first.coords["sensor"]
    second.coords["epochs"] = [42]
    first.append(second)
    assert_array_equal(first.coords["epochs"], [0, 42])
    pd.testing.assert_index_equal(first.metadata.index, pd.Index([0, 0], name="trial"))


def test_append_spatial_maps():
    """Match ragged channels in order and append maps along the epoch axis."""
    indices = ([[0, 1], [0]], [[2], [1, 2]])
    maps = np.arange(24.0).reshape(2, 3, 2, 2)
    maps[0, :, 1, 1] = maps[1, :, 0, 1] = np.nan
    data = np.arange(6.0).reshape(3, 2)
    first = EpochConnectivity(
        data[:1], n_nodes=3, indices=indices, patterns=maps[:, :1], filters=-maps[:, :1]
    )
    second = EpochConnectivity(
        data[1:],
        n_nodes=3,
        indices=([[1, 0], [0]], [[2], [1, 2]]),
        patterns=maps[:, 1:],
        filters=-maps[:, 1:],
    )
    with pytest.raises(ValueError, match="indices"):
        first.append(second)
    second.attrs["indices"] = tuple(
        np.ma.masked_equal(group, -1)
        for group in ([[0, 1], [0, -1]], [[2, -1], [1, 2]])
    )
    filters = second.attrs.pop("filters")
    with pytest.raises(ValueError, match="filters"):
        first.append(second)
    second.attrs["filters"] = filters
    for key in ("patterns", "filters"):
        valid = second.attrs[key]
        second.attrs[key] = maps[:, :1]
        with pytest.raises(ValueError, match=key):
            first.append(second)
        second.attrs[key] = valid
    first.attrs["rank"] = (np.array([2, 1]), np.array([1, 2]))
    second.attrs["rank"] = [[2, 1], [1, 1]]
    with pytest.raises(ValueError, match="rank"):
        first.append(second)
    second.attrs["rank"] = [[2, 1], [1, 2]]
    first.append(second)
    assert_array_equal(first.get_data("raveled"), data)
    assert_array_equal(first.attrs["patterns"], maps)
    assert_array_equal(first.attrs["filters"], -maps)


@pytest.mark.parametrize(
    "conn_func",
    [
        vector_auto_regression,
        spectral_connectivity_time,
        envelope_correlation,
        phase_slope_index_time,
    ],
)
def test_events_handling(conn_func):
    """Test that events and event_id are passed through correctly."""
    epochs = _make_test_epochs()
    n_epochs = len(epochs)
    assert len(epochs.events) == n_epochs

    # create the connectivity data structure
    kwargs = dict()
    if conn_func in (spectral_connectivity_time, phase_slope_index_time):
        kwargs["freqs"] = np.arange(15, 20)
    conn = conn_func(epochs, **kwargs)
    assert len(conn.events) == n_epochs


@pytest.mark.skipif(find_spec("h5netcdf") is None, reason="IO requires h5netcdf")
@pytest.mark.parametrize(
    "epochs", [_make_test_epochs(), np.random.default_rng(0).random((10, 3, 500))]
)
@pytest.mark.parametrize(
    "func",
    [
        vector_auto_regression,
        spectral_connectivity_epochs,
        envelope_correlation,
        phase_slope_index,
    ],
)
def test_metadata_handling(func, tmpdir, epochs):
    """Test the presence of metadata is handled properly.

    Test both with the cases of having an array input and
    an ``mne.Epochs`` object input.
    """
    kwargs = dict()
    if isinstance(epochs, np.ndarray) and func in (
        spectral_connectivity_epochs,
        phase_slope_index,
    ):
        kwargs["sfreq"] = 5

    # for each function, check that Annotations were added to the metadata
    # and are handled correctly
    conn = func(epochs, verbose=False, **kwargs)
    metadata = conn.metadata

    if isinstance(epochs, BaseEpochs):
        # each metadata frame should have an Annotations column with n_epochs
        # number of rows
        assert "annot_onset" in metadata.columns
        assert "annot_duration" in metadata.columns
        assert "annot_description" in metadata.columns
        assert len(metadata) == len(epochs)

    # temporary conn save
    fname = os.path.join(tmpdir, "connectivity.h5")
    conn.save(fname)

    new_conn = read_connectivity(fname)
    # assert these two objects are the same
    assert_array_equal(conn.names, new_conn.names)
    assert conn.dims == new_conn.dims
    for key, val in conn.coords.items():
        assert_array_equal(val, new_conn.coords[key])
    assert_array_equal(conn.get_data(), new_conn.get_data())
    if isinstance(epochs, BaseEpochs):
        assert metadata.equals(new_conn.metadata)
    else:
        assert isinstance(new_conn.metadata, pd.DataFrame)
        assert metadata.empty


@pytest.mark.parametrize("indices", ["all", "lower", "upper"])
@pytest.mark.parametrize(
    ["output", "missing"],
    [["raveled", "raise"], ["dense", "raise"], ["dense", np.nan]],
)
def test_get_data_complex(indices, output, missing):
    """Test that get_data works properly with complex data."""
    n_nodes = 3
    data = np.ones((n_nodes * n_nodes), dtype=np.complex128)
    if indices == "lower":
        tril_inds = np.tril_indices(n_nodes, k=-1)
        data = data[np.ravel_multi_index(tril_inds, (n_nodes, n_nodes))]
    if indices == "upper":
        triu_inds = np.triu_indices(n_nodes, k=1)
        data = data[np.ravel_multi_index(triu_inds, (n_nodes, n_nodes))]

    # use known method so missing values can be filled for dense when default missing
    conn = Connectivity(data=data, indices=indices, n_nodes=n_nodes, method="coh")
    out_data = conn.get_data(output=output, missing=missing)
    assert np.iscomplexobj(out_data)


@pytest.mark.parametrize(
    "conn_cls, n_components",
    [
        *itertools.product(
            (
                SpectralConnectivity,
                TemporalConnectivity,
                EpochConnectivity,
                EpochSpectralConnectivity,
                EpochTemporalConnectivity,
                EpochSpectroTemporalConnectivity,
            ),
            (0, 2),
        ),
        (VARConnectivity, 0),
        (EpochVARConnectivity, 0),
    ],
)
@pytest.mark.parametrize(
    "method", ["mean", "median", lambda x, axis: np.mean(x, axis=axis)]
)
def test_combine(conn_cls, n_components, method):
    """Test `combine_epochs/freqs/times` methods run correctly."""
    # Create connectivity container
    n_epochs, n_nodes = 4, 3
    is_var_container = conn_cls in (VARConnectivity, EpochVARConnectivity)
    correct_numpy_shape, extra_kwargs = _prep_correct_connectivity_input(
        conn_cls,
        n_nodes=n_nodes,
        tril=True if not is_var_container else False,
        n_epochs=n_epochs,
        n_components=n_components,
    )
    if not is_var_container:
        indices = np.tril_indices(n_nodes, k=-1)
        if n_components > 0:  # make indices into multivariate format
            indices = ([[ind] for ind in indices[0]], [[ind] for ind in indices[1]])
        extra_kwargs["indices"] = indices
    rng = np.random.default_rng(44)
    data = rng.random(correct_numpy_shape)
    con = conn_cls(data=data, n_nodes=n_nodes, **extra_kwargs)

    # Check combining methods
    aggr_dims = ["epochs", "times", "freqs"]
    for dim in con.dims:
        if dim not in aggr_dims:
            continue  # can't aggregate over this dimension

        for subset in [True, False]:  # i.e., specify fmin/fmax, tmin/tmax
            if dim == "epochs" and subset:
                continue  # can't aggregate over subset of epochs

            # Prepare for combining over only subset of values
            dim_axis = con.dims.index(dim)
            args = []
            dim_indices = np.arange(con.shape[dim_axis])
            if subset:
                args.extend([getattr(con, dim)[1], getattr(con, dim)[-2]])
                dim_indices = dim_indices[1:-1]

            # Combine data and check is correct
            combine_meth = getattr(con, f"combine_{dim}")
            if isinstance(method, str):
                method_func = partial(getattr(np, method), axis=dim_axis)
                con_out = combine_meth(method, *args)
            else:
                method_func = partial(method, axis=dim_axis)
                con_out = combine_meth(method_func, *args)
            expected_out = method_func(np.take(data, dim_indices, axis=dim_axis))
            assert_allclose(expected_out, con_out.get_data("raveled"))

            # Check attrs are correct
            if dim == "epochs":
                assert con_out.attrs["n_epochs_used"] == con.n_epochs
            if dim == "freqs":
                assert con_out.attrs["fmin"] == con.coords["freqs"][dim_indices[0]]
                assert con_out.attrs["fmax"] == con.coords["freqs"][dim_indices[-1]]
            if dim == "times":
                assert con_out.attrs["tmin"] == con.coords["times"][dim_indices[0]]
                assert con_out.attrs["tmax"] == con.coords["times"][dim_indices[-1]]
            for attr in con_out.attrs:
                if attr not in ["fmin", "fmax", "tmin", "tmax", "n_epochs_used"]:
                    if isinstance(con_out.attrs[attr], np.ndarray):
                        assert_array_equal(con_out.attrs[attr], con.attrs[attr], attr)
                    else:
                        assert con_out.attrs[attr] == con.attrs[attr], attr


@pytest.mark.parametrize(
    "conn_cls, aggr_dim",
    [
        (EpochConnectivity, "epochs"),
        (SpectralConnectivity, "freqs"),
        (TemporalConnectivity, "times"),
    ],
)
def test_combine_errors(conn_cls, aggr_dim):
    """Test that errors are raised for bad `combine_epochs/freqs/times` calls."""
    # Create connectivity container
    n_epochs, n_nodes = 4, 3
    correct_numpy_shape, extra_kwargs = _prep_correct_connectivity_input(
        conn_cls, n_nodes=n_nodes, tril=False, n_epochs=n_epochs
    )
    rng = np.random.default_rng(44)
    data = rng.random(correct_numpy_shape)
    con = conn_cls(data=data, n_nodes=n_nodes, **extra_kwargs)

    # Check bad combine method errors
    combine_meth = getattr(con, f"combine_{aggr_dim}")
    with pytest.raises(
        ValueError, match="Combine option must be mean, median or callable"
    ):
        combine_meth("not-a-method")

    # Check bad min-max errors
    if aggr_dim != "epochs":
        with pytest.raises(
            ValueError, match=f"No values found in the {aggr_dim} dimension between"
        ):
            vmax = getattr(con, aggr_dim)[-1]
            combine_meth("mean", vmax + 1, vmax + 2)

    # Check bad callable output
    def bad_callable(x):
        return np.mean(x)  # collapse across all dimensions

    with pytest.raises(
        RuntimeError,
        match=f"`combine_{aggr_dim}` got a method that resulted in data of shape",
    ):
        combine_meth(bad_callable)

    # Check combining over non-abs data for coherency-based methods warns
    for con_method in ["cohy", "imcoh", "cacoh", "mic"]:
        is_complex = con_method in ["cohy", "cacoh"]
        warn_data = data.copy()
        warn_data = warn_data - warn_data * 1j if is_complex else warn_data
        con = conn_cls(
            data=(warn_data - np.mean(warn_data)),
            n_nodes=n_nodes,
            method=con_method,
            **extra_kwargs,
        )
        combine_meth = getattr(con, f"combine_{aggr_dim}")
        with pytest.warns(
            RuntimeWarning,
            match="To ensure the interpretability of the connectivity data",
        ):
            combine_meth("mean")


@pytest.mark.skipif(find_spec("h5netcdf") is None, reason="IO requires h5netcdf")
def test_save_overwrite(tmp_path):
    """Test that save overwrites only when requested."""
    data = np.ones((2**2,))
    conn = Connectivity(data=data, n_nodes=2)
    fname = tmp_path / "connectivity.h5"

    # first save to a new path
    conn.save(fname, verbose=False)

    # saving again requires overwrite
    with pytest.raises(FileExistsError, match="Destination file exists"):
        conn.save(fname, overwrite=False, verbose=False)

    # overwrite and read back
    conn.save(fname, overwrite=True, verbose=False)
    loaded_conn = read_connectivity(fname)

    assert conn.xarray.equals(loaded_conn.xarray)


def test_io_h5netcdf_missing(tmp_path):
    """Test that missing h5netcdf errors when saving/loading."""
    conn = Connectivity(data=np.ones((4,)), n_nodes=2)

    with patch.dict("sys.modules", {"h5netcdf": None}):
        with pytest.raises(RuntimeError, match="For saving connectivity containers"):
            conn.save(tmp_path / "test.h5")

    conn.save(tmp_path / "test.h5")

    with patch.dict("sys.modules", {"h5netcdf": None}):
        with pytest.raises(RuntimeError, match="For loading connectivity containers"):
            read_connectivity(tmp_path / "test.h5")


@pytest.mark.skipif(find_spec("h5netcdf") is None, reason="IO requires h5netcdf")
def test_io_netcdf_deprecation(tmp_path):
    """Test IO for deprecated netCDF format."""
    conn = Connectivity(data=np.ones((4,)), n_nodes=2)

    # Valid endings: .h5 and .hdf5
    conn.save(tmp_path / "test.h5")
    conn.save(tmp_path / "test.hdf5")

    # Invalid endings should warn about MNE naming conventions
    old_fname = tmp_path / "test.nc"
    with pytest.warns(
        RuntimeWarning,
        match="does not conform to MNE naming conventions.*connectivity",
    ):
        conn.save(old_fname)

    # Reading .nc should emit a warning, but successfully restore data
    with pytest.warns(
        RuntimeWarning, match=r"Loading netCDF files \(.nc extension\) was deprecated"
    ):
        loaded_conn = read_connectivity(old_fname)

    assert conn.xarray.equals(loaded_conn.xarray)
