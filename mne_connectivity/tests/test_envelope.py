# Authors: Eric Larson <larson.eric.d@gmail.com>
#          Sheraz Khan <sheraz@khansheraz.com>
#          Denis Engemann <denis.engemann@gmail.com>
#          Adam Li <adam2392@gmail.com>
#
# License: BSD (3-clause)

import os
import pickle
from importlib.util import find_spec

import numpy as np
import pytest
from mne import EpochsArray, create_info
from mne.utils import catch_logging, use_log_level
from numpy.testing import assert_allclose, assert_array_equal, assert_array_less
from scipy.signal import hilbert

from mne_connectivity.envelope import envelope_correlation, symmetric_orth
from mne_connectivity.io import read_connectivity


def _compute_corrs_orig(data):
    # This is the version of the code by Sheraz and Denis.
    # For this version (epochs, labels, time) must be -> (labels, time, epochs)
    n_epochs, n_labels, _ = data.shape
    corr = np.zeros((n_labels, n_labels))
    for epoch_data in data:
        for ii in range(n_labels):
            for jj in range(n_labels):
                # Get timeseries for each pair
                x, y = epoch_data[ii], epoch_data[jj]
                x_mag = np.abs(x)
                x_conj_scaled = x.conj()
                x_conj_scaled /= x_mag
                # Calculate orthogonalization
                y_orth_x = (y * x_conj_scaled).imag
                y_orth_x_mag = np.abs(y_orth_x)
                # Estimate correlation
                corr[ii, jj] += np.abs(np.corrcoef(x_mag, y_orth_x_mag)[0, 1])
    corr = (corr + corr.T) / (2.0 * n_epochs)
    corr.flat[:: n_labels + 1] = 0.0
    return corr


@pytest.mark.skipif(find_spec("h5netcdf") is None, reason="IO requires h5netcdf")
def test_roundtrip_envelope_correlation(tmp_path):
    """Test write/read roundtrip for envelope correlation."""
    rng = np.random.default_rng(0)
    n_epochs, n_signals, n_times = 1, 4, 64
    data = rng.standard_normal(size=(n_epochs, n_signals, n_times))
    data_hilbert = hilbert(data, axis=-1)
    corr = envelope_correlation(data_hilbert)
    tmp_file = tmp_path / "temp_file.h5"
    corr.save(tmp_file)

    read_corr = read_connectivity(tmp_file)
    assert_array_equal(corr.get_data(), read_corr.get_data())


def test_empty_epochs_correlation():
    """Test empty epochs object results in error."""
    rng = np.random.default_rng(0)
    n_epochs, n_signals, n_times = 0, 4, 64
    data = rng.standard_normal(size=(n_epochs, n_signals, n_times))
    data_hilbert = hilbert(data, axis=-1)

    with pytest.raises(RuntimeError, match="Passing in empty epochs"):
        envelope_correlation(data_hilbert)


def test_envelope_correlation():
    """Test the envelope correlation function."""
    rng = np.random.default_rng(0)
    n_epochs, n_signals, n_times = 2, 4, 64
    # data and expected output are fixed for the comparison to FieldTrip below (data
    # originally generated with the legacy `np.random.RandomState(0).randn(...)`)
    test_data_path = os.path.join(
        os.path.dirname(__file__), "data", "envelope_test_data.pkl"
    )
    with open(test_data_path, "rb") as f:
        test_data = pickle.load(f)
    data = test_data["data"]
    assert data.shape == (n_epochs, n_signals, n_times)
    data_hilbert = hilbert(data, axis=-1)
    corr_orig = _compute_corrs_orig(data_hilbert)
    assert (0 <= corr_orig).all()
    assert (corr_orig <= 1).all()

    # lower triangular indices to access the "corr_orig"
    tril_inds = np.tril_indices(n_signals, k=-1)
    raveled_tril_inds = np.ravel_multi_index(tril_inds, dims=(n_signals, n_signals))
    condensed_n_estimates = len(raveled_tril_inds)

    # using complex data
    corr = envelope_correlation(data_hilbert)
    assert_allclose(
        np.mean(corr.get_data(output="raveled"), axis=0),
        corr_orig.flatten()[raveled_tril_inds],
    )

    # do Hilbert internally, and don't combine
    corr = envelope_correlation(data)
    assert corr.method == "env_corr_orth"
    assert corr.shape == (data.shape[0], condensed_n_estimates)
    corr = np.mean(corr.get_data(output="dense"), axis=0)
    assert_allclose(corr, corr_orig)

    # degenerate
    with pytest.raises(ValueError, match="dtype must be float or complex"):
        envelope_correlation(data.astype(int))
    with pytest.raises(ValueError, match="entry in data must be 2D"):
        envelope_correlation(data[np.newaxis])
    with pytest.raises(ValueError, match="n_nodes mismatch"):
        envelope_correlation(
            [rng.standard_normal(size=(2, 8)), rng.standard_normal(size=(3, 8))]
        )
    with pytest.raises(ValueError, match="Invalid value.*orthogonalize.*"):
        envelope_correlation(data, orthogonalize="foo")

    # test non-orthogonal computation
    corr_plain = envelope_correlation(data, orthogonalize=False)
    assert corr_plain.method == "env_corr"
    assert corr_plain.shape == (data.shape[0], condensed_n_estimates)
    assert corr_plain.get_data(output="dense").shape == (
        data.shape[0],
        corr_orig.shape[0],
        corr_orig.shape[1],
    )
    assert np.min(corr_plain.get_data()) < 0
    corr_plain_mean = np.mean(corr_plain.get_data(output="dense"), axis=0)
    assert_allclose(np.diag(corr_plain_mean), 1)
    np_corr = np.array([np.corrcoef(np.abs(x)) for x in data_hilbert])
    assert_allclose(corr_plain.get_data(output="dense"), np_corr)

    # test resulting Epoch -> non-Epoch data structure
    # using callable
    corr = envelope_correlation(data_hilbert)
    corr_combine = corr.combine_epochs(method=lambda data: np.mean(data, axis=0))
    assert_allclose(corr_combine.get_data(output="dense"), corr_orig)
    with pytest.raises(ValueError, match="Combine option"):
        corr.combine_epochs(method=1.0)
    with pytest.raises(ValueError, match="Combine option"):
        corr.combine_epochs(method="foo")

    # check against FieldTrip, which uses the square-log-norm version
    ft_vals = test_data["expected_output"]
    ft_vals[np.isnan(ft_vals)] = 0.0
    corr_log = envelope_correlation(data, log=True, absolute=False)
    assert_allclose(corr_log.get_data(output="dense"), ft_vals)


def test_envelope_correlation_bad_channels():
    """Test bad channels are handled properly in envelope_correlation."""
    rng = np.random.default_rng(0)
    n_epochs, n_signals, n_times = 1, 3, 64
    data = rng.standard_normal(size=(n_epochs, n_signals, n_times))
    info = create_info(n_signals, sfreq=n_times, ch_types="eeg")
    info["bads"] = ["1"]
    data = EpochsArray(data, info)
    corr = envelope_correlation(data)

    assert corr.n_nodes == n_signals
    assert corr.names == data.ch_names
    assert_array_equal(corr.get_data()[:, [0, 1, 1, 2], [1, 0, 2, 1]], 0)  # bads
    assert corr.get_data().shape[1:3] == (n_signals, n_signals)


@pytest.mark.parametrize(
    "ndim, generator",
    [
        (2, False),
        (3, False),
        (3, True),
    ],
)
def test_symmetric_orth(ndim, generator):
    """Test symmetric_orth."""
    n_ch, n_time = 5, 1000
    rng = np.random.default_rng(0)
    Z = rng.standard_normal(size=(n_ch, n_time))
    mixing = rng.standard_normal(size=(n_ch, n_ch))
    mixing = mixing @ mixing.T
    mixing += np.eye(n_ch)
    Z = mixing @ Z
    assert ndim in (2, 3)
    if generator:
        assert ndim == 3
        Z = [Z]
    elif ndim == 3:
        Z = Z[np.newaxis]
    with catch_logging() as log:
        P = symmetric_orth(Z, verbose="debug")
        if generator:
            assert not isinstance(P, np.ndarray)
            with use_log_level("debug"):
                P = np.array(list(P))
    assert isinstance(P, np.ndarray)
    if ndim == 3:
        assert P.ndim == 3
        assert P.shape[0] == 1
        Z, P = Z[0], P[0]
    log = log.getvalue()
    assert "Convergence reached" in log
    vals = P @ P.T
    diag = np.diag(vals)
    orig = np.diag(Z @ Z.T)
    assert_array_less(diag, orig)  # some power lost
    assert_array_less(orig * 0.1, diag)  # but not too much
    off = np.triu(vals, k=1)
    assert_allclose(off, 0.0, atol=1e-6)
    # Degenerate cases
    with pytest.raises(RuntimeError, match="at least as many time points"):
        symmetric_orth(Z[:, :1])
    with pytest.warns(RuntimeWarning, match="did not converge"):
        symmetric_orth(Z, n_iter=1)
    Z_bad = Z.copy()
    Z_bad[0] = Z[1] + Z[2]
    with pytest.warns(RuntimeWarning, match="rank deficient"):
        symmetric_orth(Z_bad)


@pytest.mark.parametrize("orthogonalize", [False, "pairwise"])
@pytest.mark.parametrize("log, absolute", [(False, True), (True, False)])
def test_envelope_indices(orthogonalize, log, absolute):
    """Compare requested pairs with the full symmetric estimate."""
    data = np.random.default_rng(42).standard_normal((3, 5, 128))
    info = create_info(5, 128, "eeg")
    info["bads"] = ["1"]
    indices = ([3, 1, 4], [1, 3, 1])
    kwargs = dict(orthogonalize=orthogonalize, log=log, absolute=absolute)
    full = envelope_correlation(data, **kwargs).get_data()
    for source in (EpochsArray(data, info), iter(hilbert(data))):
        result = envelope_correlation(source, indices=indices, **kwargs)
        assert result.n_nodes == 5
        assert_array_equal(result.indices, indices)
        assert_allclose(
            result.get_data(output="raveled"), full[:, *indices], atol=1e-12
        )


def test_envelope_invalid_indices():
    """Reject invalid pair specifications."""
    data = np.ones((1, 3, 64))
    for indices in (([0], [3]), ([], []), ([0], [1, 2]), ([0.5], [1])):
        with pytest.raises(ValueError, match="indices"):
            envelope_correlation(data, indices=indices)


def test_envelope_modulated_signals():
    """Resolve shared and independent amplitude envelopes on distinct carriers."""
    t = np.arange(512) / 128
    modulation = 1 + 0.3 * np.cos(2 * np.pi * t)
    signals = np.array(
        [
            modulation * np.sin(2 * np.pi * 12 * t),
            modulation * np.cos(2 * np.pi * 18 * t),
            (1 + 0.3 * np.cos(4 * np.pi * t)) * np.cos(2 * np.pi * 22 * t),
        ]
    )
    result = envelope_correlation(
        signals[None], indices=([0, 0], [1, 2]), orthogonalize=False
    )
    assert_allclose(result.get_data(), [[1, 0]], atol=1e-12)
