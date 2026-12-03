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
        Number of strongest connections shown (default 20). Strength is the absolute
        value of the connectivity. Self-connections are ignored if they are the same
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
        a list of figures is returned, one per type, with a shared color scale.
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

    # Get the strongest n_con connections
    ii, jj, con_val, is_symmetric = _get_strongest_connections(
        con, info, n_con, picks=picks, selection=selection, exclude=exclude
    )

    # Remove close connections
    sens_loc = np.array([ch["loc"][:3] for ch in info["chs"]])
    far = np.linalg.norm(sens_loc[ii] - sens_loc[jj], axis=1) > min_distance
    ii, jj, con_val = ii[far], jj[far], con_val[far]

    if con_val.size == 0:
        raise ValueError(
            f"None of the {n_con} strongest connections were at least {min_distance} m "
            "apart. Try decreasing `min_distance` or increasing `n_con`, and check "
            "that the coordinates of your channels in `info` are not NaNs"
        )

    con_types = _get_connection_types(info, (ii, jj), is_symmetric=is_symmetric)
    types = np.unique(con_types)
    vmin, vmax = con_val.min(), con_val.max()
    figs = []
    for con_type in types:
        mask = con_types == con_type
        fig = _plot_sensor_connections(
            sens_loc,
            con.names,
            ii[mask],
            jj[mask],
            con_val[mask],
            vmin,
            vmax,
            cmap,
            cbar_label,
            con_type if len(types) > 1 else None,
        )
        figs.append(fig)
    return figs[0] if len(figs) == 1 else figs


def _plot_sensor_connections(
    sens_loc, names, seeds, targets, values, vmin, vmax, cmap, cbar_label, title
):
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
    if title is not None:
        mne.viz.set_3d_title(fig, title, size=16)
    renderer.show()
    return fig


def _get_strongest_connections(
    con, info, n_con, picks=None, selection="both", exclude="bads"
):
    """Get the seeds, targets, values and original matrix symmetry for plotting.

    Strength is the absolute value. Trivial self-connections, the duplicate half of
    symmetric data, connections of bad channels, and connections not involving any
    picked channel are dropped beforehand. ``info`` must contain exactly the channels
    in ``con.names``, in the same order.
    """
    data, indices, is_multivar, is_symmetric, duplicate_cons_mask = (
        _handle_data_and_indices(con, info)
    )
    if is_multivar:
        raise ValueError("Multivariate connectivity is not supported.")
    keep = ~duplicate_cons_mask
    picked = np.zeros(len(data), dtype=bool)
    picked[_handle_picks(picks, exclude, info, indices, is_multivar, selection)] = True
    keep &= picked
    data, seeds, targets = data[keep], indices[0][keep], indices[1][keep]
    order = np.argsort(-np.abs(data), kind="stable")[:n_con]
    return seeds[order], targets[order], data[order], is_symmetric
