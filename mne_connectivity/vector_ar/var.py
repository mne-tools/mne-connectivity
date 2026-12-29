import numpy as np
import scipy
from mne import BaseEpochs
from mne._fiff.pick import _picks_to_idx
from mne.utils import _check_option, logger, verbose
from scipy.linalg import sqrtm
from tqdm import tqdm

from ..base import EpochVARConnectivity, VARConnectivity
from ..utils import fill_doc


@verbose
@fill_doc
def vector_auto_regression(
    data,
    times=None,
    names=None,
    lags=1,
    l2_reg=0.0,
    compute_fb_operator=False,
    model="dynamic",
    n_jobs=1,
    verbose=None,
    *,
    picks=None,
):
    r"""Compute vector auto-regressive (VAR) model.

    Parameters
    ----------
    data : array_like, shape (n_epochs, n_signals, n_times) | Epochs | generator
        The data from which to compute connectivity. The epochs dimension is interpreted
        differently, depending on the ``'model'`` argument.
    times : array_like | None
        The time points used to construct the epoched ``data``. If ``None``, then
        ``times_used`` in the returned ``conn`` will not be available.
    %(names)s
    lags : int | None
        Autoregressive model order (default 1). See
        :func:`~mne_connectivity.select_order` for a selection based on information
        criterion.
    l2_reg : float | None
        Ridge penalty (l2-regularization) parameter (default 0.0).
    compute_fb_operator : bool
        Whether to compute the backwards operator and average with the forward operator.
        Addresses bias in the least-square estimation :footcite:`Dawson_2016`.
    model : ``'dynamic'`` | ``'avg-epochs'``
        Whether to compute one VAR model using all epochs as multiple samples of the
        same VAR model (``'avg-epochs'``), or to compute a separate VAR model for each
        epoch (``'dynamic'``, default), which results in a time-varying VAR model. See
        Notes.
    %(n_jobs)s
    %(verbose)s
    picks : str | array_like | slice | None
        Channels to model, in the requested order. Use indices or a slice for
        arrays. Epochs also support channel names and types. Explicit names or
        indices include bad channels. By default, bads are excluded from fitting
        but retain zero coefficients in the full result. With explicit picks,
        only the selected channels are returned.

        .. versionadded:: 1.0

    Returns
    -------
    conn : VARConnectivity | EpochVARConnectivity
        The connectivity data estimated.

    See Also
    --------
    mne_connectivity.select_order
    mne_connectivity.VARConnectivity
    mne_connectivity.EpochVARConnectivity

    Notes
    -----
    Names can be passed in, which are then used to instantiate the nodes of the
    connectivity class. For example, they can be the electrode names of EEG.

    For higher-order VAR models, there are ``n_order`` ``A`` matrices, representing the
    linear dynamics with respect to that lag.

    When computing a VAR model (i.e. linear dynamical system), we require the input to
    be a ``(n_epochs, n_signals, n_times)`` 3D array. There are two ways one can
    interpret the data in the model.

    First, epochs can be treated as multiple samples observed for a single VAR model.
    That is, we have :math:`X_1, X_2, ..., X_n`, where each :math:`X_i` is a
    ``(n_signals, n_times)`` data array, with ``n_epochs``. We are interested in
    estimating the parameters, :math:`(A_1, A_2, ..., A_{order})`, from the
    following model over **all** epochs:

    .. math::
        X(t+1) = \sum_{i=0}^{order} A_i X(t-i)

    This results in one VAR model over all the epochs.

    The second approach treats each epoch as a different VAR model, estimating a
    time-varying VAR model. Using the same data as above,  we now are interested in
    estimating the parameters, :math:`(A_1, A_2, ..., A_{order})` for **each** epoch.
    The model would be the following for **each** epoch:

    .. math::
        X(t+1) = \sum_{i=0}^{order} A_i X(t-i)

    This results in one VAR model for each epoch. This is done according to the model in
    :footcite:`li_linear_2017`.

    In order to optimize RAM usage, the estimating equations are set up by iterating
    over sample points. This assumes that there are in general more sample points than
    channels. You should not estimate a VAR model using less sample points than
    channels, unless you have good reason.

    References
    ----------
    .. footbibliography::
    """  # noqa: E501
    _check_option("model", model, ["avg-epochs", "dynamic"])

    explicit = picks is not None
    events = None
    event_id = None
    if isinstance(data, BaseEpochs):
        picks = _picks_to_idx(data.info, picks, none="all", exclude="bads")
        if explicit and names is None:
            names = data.ch_names

        events = data.events
        event_id = data.event_id
        times = data.times

        # Extract metadata from the Epochs data structure.
        # Make Annotations persist through by adding them to the metadata.
        metadata = data.metadata
        if metadata is None:
            annots_in_metadata = False
        else:
            annots_in_metadata = all(
                name not in metadata.columns
                for name in ["annot_onset", "annot_duration", "annot_description"]
            )
        if hasattr(data, "annotations") and not annots_in_metadata:
            data.add_annotations_to_metadata(overwrite=True)
        metadata = data.metadata

        # get the actual data in numpy
        data = data.get_data()
    else:
        metadata = None

    # 1. determine shape of the window of data
    n_epochs, n_nodes, _ = data.shape

    if explicit:
        picks = _picks_to_idx(n_nodes, picks)
        if len(np.unique(picks)) != len(picks):
            raise ValueError("picks must select distinct channels")
        if names is None:
            names = list(map(str, range(n_nodes)))
        names = [names[idx] for idx in picks]
        n_nodes = len(picks)
    if picks is not None:
        data = data[:, picks]

    if verbose:
        logger.info(
            f"Running {model} vector autoregression with parameters:\n"
            f"- lags: {lags}\n- l2_reg: {l2_reg}\n"
        )

    model_kwargs = dict(
        lags=np.arange(1, lags + 1),
        n_nodes=n_nodes,
        names=names,
        method="var",
        times_used=times,
        metadata=metadata,
        l2_reg=l2_reg,
    )

    if model == "avg-epochs":
        # compute VAR model where each epoch is a
        # sample of the multivariate time-series of interest
        # ordinary least squares or regularized least squares
        # (ridge regression)
        X, Y = _construct_var_eqns(data, lags=lags, l2_reg=l2_reg)

        b = scipy.linalg.lstsq(X, Y)[0]

        # get the coefficients
        coef = b.transpose()

        # reshape coefficients to treat lags as times
        coef = coef.reshape((coef.shape[0], coef.shape[0], lags))

        # store coeffs in matrix consistent with n_nodes
        if coef.shape[0] != n_nodes:
            coef_holder = np.zeros((n_nodes, n_nodes, lags))
            coef_holder[np.ix_(picks, picks, np.arange(lags))] = coef
            coef = coef_holder

        # create connectivity
        coef = coef.reshape((-1, lags))
        conn = VARConnectivity(data=coef, n_epochs_used=n_epochs, **model_kwargs)
    else:
        assert model == "dynamic"
        # compute time-varying VAR model where each epoch
        # is one sample of a time-varying multivariate time-series
        # linear system
        A_mats = _system_identification(
            data=data,
            lags=lags,
            l2_reg=l2_reg,
            n_jobs=n_jobs,
            compute_fb_operator=compute_fb_operator,
        )
        # store coeffs in matrix consistent with n_nodes
        if A_mats.shape[1] != n_nodes:
            A_mats_holder = np.zeros((n_epochs, n_nodes, n_nodes, lags))
            A_mats_holder[
                np.ix_(np.arange(n_epochs), picks, picks, np.arange(lags))
            ] = A_mats
            A_mats = A_mats_holder
        # create connectivity
        A_mats = A_mats.reshape((n_epochs, -1, lags))
        conn = EpochVARConnectivity(
            data=A_mats, events=events, event_id=event_id, **model_kwargs
        )
    return conn


def _construct_var_eqns(data, lags, l2_reg=None):
    """Construct VAR equation system (optionally with RLS constraint).

    This function was originally imported from ``scot``.

    Parameters
    ----------
    data : array (n_epochs, n_signals, n_times)
        The multivariate data.
    lags : int
        The order of the VAR model.
    l2_reg : float, optional
        The l2 penalty term for ridge regression (default ``None``) which will result in
        an ordinary VAR equation.

    Returns
    -------
    X : array
        The predictor multivariate time-series. This will have shape
        ``(model_order * (n_times - model_order), n_signals * model_order)``. See Notes.
    Y : array
        The predicted multivariate time-series. This will have shape
        ``(model_order * (n_times - model_order), n_signals * model_order)``. See Notes.

    Notes
    -----
    This function will format data such as:

        Y = A X

    where Y is time-shifted data copy of X and ``A`` defines how X linearly maps to Y.
    """
    # n_epochs, n_signals, n_times
    n_epochs, n_signals, n_times = np.shape(data)

    # number of linear relations
    n = (n_times - lags) * n_epochs
    rows = n if l2_reg is None else n + n_signals * lags

    # Construct matrix X (predictor variables)
    X = np.zeros((rows, n_signals * lags))
    for i in range(n_signals):
        for k in range(1, lags + 1):
            X[:n, i * lags + k - 1] = np.reshape(data[:, i, lags - k : -k].T, n)

    if l2_reg is not None:
        np.fill_diagonal(X[n:, :], l2_reg)

    # Construct vectors yi (response variables for each channel i)
    Y = np.zeros((rows, n_signals))
    for i in range(n_signals):
        Y[:n, i] = np.reshape(data[:, i, lags:].T, n)

    return X, Y


def _system_identification(data, lags, l2_reg=0, n_jobs=-1, compute_fb_operator=False):
    r"""Solve system identification using least-squares over all epochs.

    Treats each epoch as a different window of time to estimate the model:

    .. math::
        X(t+1) = \sum_{i=0}^{order} A_i X(t - i)

    where ``data`` comprises of ``(n_signals, n_times)`` and ``X(t)`` are the data
    snapshots.
    """
    # 1. determine shape of the window of data
    n_epochs, n_nodes, n_times = data.shape

    model_params = {
        "l2_reg": l2_reg,
        "lags": lags,
        "compute_fb_operator": compute_fb_operator,
    }

    # storage for the A matrices, residuals and sum of squared estimated errors
    A_mats = np.zeros((n_epochs, n_nodes, n_nodes, lags))
    residuals = np.zeros((n_epochs, n_nodes, n_times - lags))
    sse_matrix = np.zeros((n_epochs, n_nodes, n_nodes))

    # compute the A matrix for all Epochs
    if n_jobs == 1:
        for idx in tqdm(range(n_epochs)):
            adjmat, resid, omega = _compute_lds_func(data[idx, ...], **model_params)
            # add additional order models in dynamic connectivity
            # along the first node axes
            for jdx in range(lags):
                A_mats[idx, :, :, jdx] = adjmat[
                    jdx * n_nodes : n_nodes * (jdx + 1), :
                ].T
            residuals[idx, ...] = resid.T
            sse_matrix[idx, ...] = omega
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as e:
            raise ImportError(e)

        arr = data

        # run parallelized job to compute over all windows
        results = Parallel(n_jobs=n_jobs)(
            delayed(_compute_lds_func)(arr[idx, ...], **model_params)
            for idx in tqdm(range(n_epochs))
        )
        for idx in range(len(results)):
            adjmat, resid, omega = results[idx]
            residuals[idx, ...] = resid.T
            sse_matrix[idx, ...] = omega

            # add additional order models in dynamic connectivity
            # along the first node axes
            for jdx in range(lags):
                A_mats[idx, :, :, jdx] = adjmat[
                    jdx * n_nodes : n_nodes * (jdx + 1), :
                ].T

    return A_mats


def _compute_lds_func(data, lags, l2_reg, compute_fb_operator):
    """Compute linear system using VAR model.

    Allows for parallelization over epochs.

    Note
    ----
    The ``_estimate_var`` function returns a set of A matrices that represent the
    system:

        X(t+1) = X(t) A

    Whereas we would like the system:

        X(t+1) = A X(t)

    Therefore, a transpose is needed. If there are additional lags, then each of these
    matrices need to be transposed.
    """
    # make sure data is T x K (samples, coefficients) to make use of underlying
    # functions
    data = data.T

    # get time-shifted versions
    X = data[:, :]
    A, resid, omega = _estimate_var(X, lags=lags, offset=0, l2_reg=l2_reg)

    if compute_fb_operator:
        # compute backward linear operator
        # original method
        back_A, back_resid, back_omega = _estimate_var(
            X[::-1, :], lags=lags, offset=0, l2_reg=l2_reg
        )
        A = sqrtm(A.dot(np.linalg.inv(back_A)))
        A = A.real  # remove numerical noise

    return A, resid, omega


def _estimate_var(X, lags, offset=0, l2_reg=0):
    """Estimate a VAR model.

    Parameters
    ----------
    X : array (n_times, n_channels)
        Endogenous variable, that predicts the exogenous.
    lags : int
        Lags of the endogenous variable.
    offset : int
        Periods to drop from the beginning of the time-series (default 0). Used for
        order selection, so it's an apples-to-apples comparison
    l2_reg : int
        The amount of l2-regularization to use (default 0).

    Returns
    -------
    params : array (lags, n_channels, n_channels)
        The coefficient state matrix that governs the linear system (VAR).
    resid : array
        The residuals.
    omega : array (n_channels, n_channels)
        Estimate of white noise process variance

    Notes
    -----
    This function was originally copied from statsmodels VAR model computation and
    modified for MNE-connectivity usage.
    """
    # get the number of equations we want
    n_equations = X.shape[1]

    # possibly offset the endogenous variable over the samples
    endog = X[offset:, :]

    # build the predictor matrix using the endogenous data
    # with lags and trends.
    # Note that the pure endogenous VAR model with OLS
    # makes this matrix a (n_samples - lags, n_channels * lags) matrix
    temp_z = _get_var_predictor_matrix(endog, lags)
    z = temp_z

    y_sample = endog[lags:]
    del endog, X
    # Lütkepohl p75, about 5x faster than stated formula
    if l2_reg != 0:
        params = np.linalg.lstsq(
            z.T @ z + l2_reg * np.eye(n_equations * lags), z.T @ y_sample, rcond=1e-15
        )[0]
    else:
        params = np.linalg.lstsq(z, y_sample, rcond=1e-15)[0]

    # (n_samples - lags, n_channels)
    resid = y_sample - np.dot(z, params)

    # compute the degrees of freedom in residual calculation
    avobs = len(y_sample)
    df_resid = avobs - (n_equations * lags)

    # K x K sse
    sse = np.dot(resid.T, resid)
    omega = sse / df_resid

    return params, resid, omega


def _get_var_predictor_matrix(y, lags):
    """Make predictor matrix for VAR(p) process, Z.

    Parameters
    ----------
    y : array (n_samples, n_channels)
        The passed in data array.
    lags : int
        The number of lags.

    Returns
    -------
    Z : array (n_samples, n_channels * lag_order)
        Z is a (T x Kp) matrix, with K the number of channels, p the lag order, and T
        the number of samples.
        Z := (Z_0, ..., Z_T).T (T x Kp)
        Z_t = [1 y_t y_{t-1} ... y_{t - p + 1}] (Kp x 1)

    References
    ----------
    Ref: Lütkepohl p.70 (transposed)
    """
    nobs = len(y)
    # Ravel C order, need to put in descending order
    Z = np.array([y[t - lags : t][::-1].ravel() for t in range(lags, nobs)])

    return Z
