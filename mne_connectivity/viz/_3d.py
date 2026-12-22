"""Functions to make 3D plots with M/EEG data."""

# Authors: Alexandre Gramfort <alexandre.gramfort@inria.fr>
#          Denis Engemann <denis.engemann@gmail.com>
#          Martin Luessi <mluessi@nmr.mgh.harvard.edu>
#          Eric Larson <larson.eric.d@gmail.com>
#          Mainak Jas <mainak@neuro.hut.fi>
#          Mark Wronkiewicz <wronk.mark@gmail.com>
#
# License: Simplified BSD

import inspect

import mne
import numpy as np
from matplotlib.ticker import AutoLocator
from mne.io.constants import FIFF
from mne.utils import _validate_type, verbose
from mne.utils.check import _check_option

from ..utils import fill_doc
from .helpers import (
    _check_data_is_real,
    _check_info,
    _get_connection_types,
    _handle_data_and_indices,
    _handle_picks,
)

verbose_dec = verbose
FIDUCIAL_ORDER = (FIFF.FIFFV_POINT_LPA, FIFF.FIFFV_POINT_NASION, FIFF.FIFFV_POINT_RPA)


@fill_doc
def plot_sensors_connectivity(
    con,
    *,
    info,
    picks=None,
    selection="both",
    exclude="bads",
    cbar_label="Connectivity",
    n_con=20,
    cmap="RdBu",
    min_distance=0.05,
):
    """Visualize the sensor connectivity in 3D.

    Parameters
    ----------
    con : ~mne_connectivity.Connectivity
        The connectivity data to plot.

        .. versionchanged:: 1.0
           Arrays are no longer supported, and ``con`` is now the first parameter.
    info : mne.Info
        The measurement info, containing the locations of all channels in
        ``con.names``. Connections involving channels marked as bad in ``info`` are
        not shown.

        .. versionchanged:: 1.0
           Now a keyword-only parameter.
    %(viz_picks)s

        .. versionchanged:: 1.0
           Selects the channels whose connections are shown, as in
           :func:`~mne_connectivity.viz.plot_connectivity`, instead of the channels
           in ``info`` that correspond to the rows of an array.
    %(viz_selection)s

        .. versionadded:: 1.0
    %(viz_exclude)s

        .. versionadded:: 1.0
    cbar_label : str
        Label for the colorbar.
    n_con : int
        Number of strongest connections shown per type (default 20), ranked by
        absolute connectivity. Self-connections are ignored if they are the same
        for all channels (e.g., coherence), and symmetric data is counted once per
        pair of channels. Connections between sensors closer than ``min_distance`` are
        then removed, so fewer than ``n_con`` connections may be shown.
    cmap : str | instance of matplotlib.colors.Colormap
        Colormap for coloring connections by strength. If a str, must be a valid
        Matplotlib colormap (i.e. a valid key of `matplotlib.colormaps`). Default is
        ``"RdBu"``.
    min_distance : float
        The minimum distance required between two sensors to plot a connection between
        them, in meters. Default is 0.05 (i.e. 5 cm).

        .. versionadded:: 0.8

    Returns
    -------
    fig : instance of mne.viz.Figure3D | list of mne.viz.Figure3D
        The 3D figure. If multiple connection types remain after selection,
        a list of figures is returned, one per type, each with its own color scale.
    """
    from mne_connectivity import Connectivity

    _validate_type(info, "info")
    _validate_type(con, Connectivity, "`con`", "Connectivity")
    _check_option("selection", selection, ["both", "seeds", "targets"])
    _check_data_is_real(con.get_data("raveled"))
    _check_info(info, con.names)
    # keep only the channels in con, in the same order, for the sensor locations
    info = mne.pick_info(
        info, mne.pick_channels(info["ch_names"], con.names, ordered=True)
    )

    if min_distance <= 0:
        raise ValueError(
            "The minimum distance between sensors must be greater than 0 m, got "
            f"{min_distance} m"
        )

    data, indices, is_multivar, is_symmetric, duplicate_cons_mask = (
        _handle_data_and_indices(con, info)
    )
    if is_multivar:
        raise ValueError("Multivariate connectivity is not supported.")
    picks, duplicate_cons_mask = _handle_picks(
        picks, exclude, info, indices, False, selection, duplicate_cons_mask
    )
    picked = np.zeros(len(data), dtype=bool)
    picked[picks] = True
    picks = np.flatnonzero(picked & ~duplicate_cons_mask)
    con_types = _get_connection_types(
        info, tuple(idx[picks] for idx in indices), is_symmetric=is_symmetric
    )

    sens_loc = np.array([ch["loc"][:3] for ch in info["chs"]])
    figs = {}
    for con_type in np.unique(con_types):
        selected = picks[con_types == con_type]
        selected = selected[_get_strongest_connections(data[selected], n_con)]
        ii, jj = (idx[selected] for idx in indices)
        far = np.linalg.norm(sens_loc[ii] - sens_loc[jj], axis=1) > min_distance
        if far.any():
            figs[con_type] = _plot_sensor_connections(
                sens_loc,
                con.names,
                ii[far],
                jj[far],
                data[selected[far]],
                cmap,
                cbar_label,
            )

    if not figs:
        raise ValueError(
            f"None of the {n_con} strongest connections were at least {min_distance} m "
            "apart. Try decreasing `min_distance` or increasing `n_con`, and check "
            "that the coordinates of your channels in `info` are not NaNs"
        )

    if len(figs) == 1:
        return next(iter(figs.values()))
    for con_type, fig in figs.items():
        mne.viz.set_3d_title(fig, con_type, size=16)
    return list(figs.values())


def _plot_sensor_connections(sens_loc, names, seeds, targets, values, cmap, cbar_label):
    """Draw the selected connections of one type in a 3D scene."""
    from mne.viz.backends.renderer import _get_renderer

    renderer = _get_renderer(size=(600, 600), bgcolor=(0.5, 0.5, 0.5))
    renderer.sphere(
        sens_loc,
        color=(1, 1, 1),
        opacity=1,
        scale=0.005,
    )

    # Show the connections as tubes between sensors
    # Give a single strength a readable colorbar, as Matplotlib does for axes.
    vmin, vmax = AutoLocator().nonsingular(values.min(), values.max())
    for val, seed, target in zip(values, seeds, targets):
        tube = renderer.tube(
            origin=sens_loc[seed, None],
            destination=sens_loc[target, None],
            scalars=np.c_[val, val],
            vmin=vmin,
            vmax=vmax,
            reverse_lut=True,
            colormap=cmap,
        )

    renderer.scalarbar(source=tube, title=cbar_label)

    # Add the sensor names for the connections shown
    kwargs = dict()
    if "font_size" in inspect.getfullargspec(renderer.text3d).args:  # mne >= 1.13.0
        kwargs["font_size"] = 12
    else:
        kwargs["scale"] = 0.005
    for node in np.unique([seeds, targets]):
        x, y, z = sens_loc[node]
        renderer.text3d(x, y, z, text=names[node], color=(0, 0, 0), **kwargs)

    renderer.set_camera(
        azimuth=-88.7,
        elevation=40.8,
        distance=0.76,
        focalpoint=np.array([-3.9e-4, -8.5e-3, -1e-2]),
    )
    fig = renderer.scene()
    renderer.show()
    return fig


def _get_strongest_connections(data, n_con):
    """Select up to n_con connections of one type by absolute strength."""
    return np.argsort(-np.abs(data), kind="stable")[:n_con]
