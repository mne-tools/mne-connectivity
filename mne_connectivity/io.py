import numpy as np
import xarray as xr
from mne.utils import _prepare_read_metadata, _soft_import, warn

from .base import (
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
)


def _xarray_to_conn(array, cls_func):
    """Create connectivity class from xarray.

    Parameters
    ----------
    array : xarray.DataArray
        Xarray containing the connectivity data.
    cls_func : Connectivity class
        The function of the connectivity class to use.

    Returns
    -------
    conn : instance of Connectivity class
        An instantiated connectivity class.
    """
    # get the data
    data = array.values

    # get the dimensions
    coords = array.coords

    # attach times/frequencies/lags
    if "times" in coords:
        array.attrs["times"] = coords.get("times")
    if "freqs" in coords:
        array.attrs["freqs"] = coords.get("freqs")
    if "lags" in coords:
        array.attrs["lags"] = coords.get("lags")

    # get the names
    names = array.attrs["node_names"]

    # get metadata if it's in attrs
    metadata = array.attrs.pop("metadata")
    metadata = _prepare_read_metadata(metadata)

    # write event IDs
    # storing events is optional, not all files will have them
    if "event_id_keys" in array.attrs and "event_id_vals" in array.attrs:
        event_id_keys = np.atleast_1d(array.attrs.pop("event_id_keys")).tolist()
        event_id_vals = np.atleast_1d(array.attrs.pop("event_id_vals")).tolist()
        event_id = dict(zip(event_id_keys, event_id_vals))
        array.attrs["event_id"] = event_id

    # convert indices numpy arrays to a tuple of masked arrays
    # (only multivariate connectivity indices saved as arrays)
    if isinstance(array.attrs["indices"], np.ndarray):
        array.attrs["indices"] = tuple(np.ma.masked_values(array.attrs["indices"], -1))

    # remove indices for VAR containers (will be set to 'all' in the constructor)
    if cls_func in [VARConnectivity, EpochVARConnectivity]:
        array.attrs.pop("indices")

    # create the connectivity class
    conn = cls_func(data=data, names=names, metadata=metadata, **array.attrs)
    return conn


def read_connectivity(fname):
    """Read a connectivity object from disk.

    Parameters
    ----------
    fname : str | pathlib.Path
        Path to a connectivity file in HDF5 format, which should end with ``.h5`` or
        ``.hdf5``.

    Returns
    -------
    conn : instance of Connectivity
        The loaded connectivity object.

    See Also
    --------
    mne_connectivity.Connectivity.save

    Notes
    -----
    .. version-changed:: 1.0
        Loading netCDF files (``.nc`` extension) was deprecated in favour of HDF5 files
        (``.h5`` or ``.hdf5`` extension).
    """
    _soft_import(
        "h5netcdf",
        "Loading connectivity containers requires the `h5netcdf` package.",
    )
    if str(fname).endswith(".nc"):
        warn(
            "Loading netCDF files (.nc extension) was deprecated in v1.0. To avoid "
            "this warning, consider saving this connectivity container in HDF5 format "
            "(.h5 or .hdf5 extension)."
        )

    # open up a data-array using xarray
    # The engine specified requires the ability to save
    # complex data types, which was not natively supported
    # in xarray. Therefore, h5netcdf is the only engine
    # to support that feature at this moment.
    conn_da = xr.open_dataarray(fname, engine="h5netcdf")

    # map 'n/a' to 'None'
    for key, val in conn_da.attrs.items():
        if not isinstance(val, list) and not isinstance(val, np.ndarray):
            if val == "n/a":
                conn_da.attrs[key] = None
    # get the name of the class
    data_structure_name = conn_da.attrs.pop("data_structure")

    # map class name to its actual class
    conn_cls = {
        "Connectivity": Connectivity,
        "TemporalConnectivity": TemporalConnectivity,
        "SpectralConnectivity": SpectralConnectivity,
        "SpectroTemporalConnectivity": SpectroTemporalConnectivity,
        "VARConnectivity": VARConnectivity,
        "EpochConnectivity": EpochConnectivity,
        "EpochTemporalConnectivity": EpochTemporalConnectivity,
        "EpochSpectralConnectivity": EpochSpectralConnectivity,
        "EpochSpectroTemporalConnectivity": EpochSpectroTemporalConnectivity,
        "EpochVARConnectivity": EpochVARConnectivity,
    }
    cls_func = conn_cls[data_structure_name]

    # map deprecated method names to their current names (and classes)
    method_map = {
        "phase-slope-index": "psi",
        "envelope correlation": "env_corr_orth",  # orth is default option
        "SMI": "smi",
        "wSMI": "wsmi",
        "VAR(p)": "var",
        "VAR(1)": "var",
        "Time-varying VAR(1)": "var",
        "Time-varying VAR(p)": "var",
    }
    method_class_map = {
        "VAR(p)": VARConnectivity,
        "VAR(1)": VARConnectivity,
        "Time-varying VAR(1)": EpochVARConnectivity,
        "Time-varying VAR(p)": EpochVARConnectivity,
    }
    if conn_da.attrs["method"] in method_map:
        # warn about name changing
        if conn_da.attrs["method"] == "envelope correlation":
            warn(
                "The 'envelope correlation' method name was deprecated in v1.0 in "
                "favour of 'env_corr' and 'env_corr_orth' to distinguish whether the "
                "data was orthogonalized or not. Setting the method name to "
                "'env_corr_orth' to reflect the default behavior of the envelope "
                "correlation function. If the data was not orthogonalized, you should "
                "consider renaming the method to 'env_corr' and saving the updated "
                "container."
            )
        else:
            warn(
                f"The '{conn_da.attrs['method']}' method name was deprecated in v1.0 "
                f"in favour of '{method_map[conn_da.attrs['method']]}'. To avoid this "
                "warning, consider saving this connectivity container with the updated "
                "method name."
            )

        # warn about class changing
        if conn_da.attrs["method"] in method_class_map:
            cls_func = method_class_map[conn_da.attrs["method"]]
            warn(
                "Storing VAR models outside of the VARConnectivity and "
                "EpochVARConnectivity classes was deprecated in v1.0. To avoid this "
                "warning, consider saving this connectivity container with the updated "
                "class."
            )
            n_lags = conn_da.attrs.pop("lags")
            if n_lags > 1:
                conn_da = conn_da.rename({"times": "lags"})
            else:
                conn_da = conn_da.expand_dims("lags", axis=-1)
            conn_da.coords["lags"] = np.arange(n_lags)

        conn_da.attrs["method"] = method_map[conn_da.attrs["method"]]

    # get the data as a new connectivity container
    conn = _xarray_to_conn(conn_da, cls_func)
    return conn
