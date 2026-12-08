"""Functions to plot on circle as for connectivity."""

# Authors: Adam Li <adam2392@gmail.com>
#          Alex Rockhill <aprockhill@mailbox.org>
#
# License: Simplified BSD

import copy

import matplotlib
import mne
import numpy as np
from matplotlib.colors import ListedColormap, is_color_like, to_rgb
from mne.utils import _validate_type
from mne.utils.check import _check_option
from mne.viz.circle import _plot_connectivity_circle
from mne.viz.utils import plt_show

from ..utils import fill_doc
from .helpers import (
    _check_data_is_real,
    _check_info,
    _get_node_names_and_indices,
    _handle_data_and_indices,
    _handle_picks,
    _setup_cmap,
    _setup_vmin_vmax,
)


# TODO VERSION when matplotlib >= 3.10 is the minimum, always use "berlin" on dark
# backgrounds: drop the "RdBu_r" fallback below and its mention in the docstring
@fill_doc
def plot_circle_connectivity(
    con,
    *,
    info=None,
    picks=None,
    selection="both",
    exclude="bads",
    node_aliases=None,
    n_lines=None,
    node_angles=None,
    node_width=None,
    node_height=1.0,
    node_colors=None,
    facecolor="black",
    textcolor="white",
    node_edgecolor="black",
    linewidth=1.5,
    colormap=None,
    vmin=None,
    vmax=None,
    cnorm=None,
    colorbar=True,
    title=None,
    colorbar_size=0.2,
    colorbar_pos=(-0.3, 0.1),
    fontsize_title=12,
    fontsize_names=8,
    fontsize_colorbar=8,
    padding=6.0,
    ax=None,
    interactive=True,
    node_linewidth=2.0,
    show=True,
):
    """Visualize connectivity as a circular graph.

    Parameters
    ----------
    con : ~mne_connectivity.Connectivity
        The connectivity data to plot. Multivariate connectivity is not supported.

        .. versionchanged:: 1.0
           Arrays are no longer supported, so the ``indices`` parameter was removed.
    %(viz_info_circle)s

        .. versionadded:: 1.0
    %(viz_picks)s

        .. versionadded:: 1.0
    %(viz_selection)s

        .. versionadded:: 1.0
    %(viz_exclude)s

        .. versionadded:: 1.0
    %(viz_node_aliases)s

        .. versionadded:: 1.0
           Replaces the ``node_names`` parameter.
    n_lines : int | None
        If not ``None``, only the ``n_lines`` strongest connections
        (``strength=abs(con)``) are drawn.
    node_angles : array, shape (n_nodes,) | None
        Array with node positions in degrees, in the order of ``con.names``. If
        ``None``, the nodes are equally spaced on the circle. See
        :func:`mne.viz.circular_layout`.
    node_width : float | None
        Width of each node in degrees. If ``None``, the minimum angle between any two
        nodes is used as the width.
    node_height : float
        The relative height of the colored bar labeling each node. Default 1.0 is the
        standard height.
    node_colors : list of tuple | list of str
        List with the color to use for each node. If fewer colors than nodes are
        provided, the colors will be repeated. Any color supported by matplotlib can be
        used, e.g., RGBA tuples, named colors.
    facecolor : str
        Color to use for background. See :mod:`matplotlib.colors`.
    textcolor : color | list of color
        Color to use for text. See :mod:`matplotlib.colors`. Can also be one color
        per node for the node names, in the order of ``con.names``; the title and
        colorbar labels are then white or black, to contrast with ``facecolor``.

        .. versionchanged:: 1.0
           Can be one color per node.
    node_edgecolor : str
        Color to use for lines around nodes. See :mod:`matplotlib.colors`.
    linewidth : float
        Line width to use for connections.
    colormap : str | instance of matplotlib.colors.Colormap | None
        Colormap to use for coloring the connections. If ``None`` (default), a
        diverging colormap is used when the drawn connections have both positive and
        negative values, or when ``vmin`` and ``vmax`` span zero: ``"berlin"`` on a
        dark ``facecolor`` (``"RdBu_r"`` with matplotlib < 3.10) and ``"RdBu_r"`` on a
        light one. Otherwise, ``"hot"`` is used.

        .. versionchanged:: 1.0
           The default changed from ``"hot"`` to ``None``.
    vmin : float | None
        Minimum value for colormap. If ``None``, it is determined automatically.
    vmax : float | None
        Maximum value for colormap. If ``None``, it is determined automatically.
        If both ``vmin`` and ``vmax`` are ``None`` and the drawn connections have
        both positive and negative values, the limits are symmetric around zero.

        .. versionchanged:: 1.0
           Automatic limits for data with both signs are symmetric around zero.
    %(viz_cnorm)s

        .. versionadded:: 1.0
    colorbar : bool
        Display a colorbar or not.
    title : str
        The figure title.
    colorbar_size : float
        Size of the colorbar.
    colorbar_pos : tuple, shape (2,)
        Position of the colorbar.
    fontsize_title : int
        Font size to use for title.
    fontsize_names : int
        Font size to use for node names.
    fontsize_colorbar : int
        Font size to use for colorbar.
    padding : float
        Space to add around figure to accommodate long labels.
    ax : instance of matplotlib.projections.polar.PolarAxes | None
        The axes to use to plot the connectivity circle.
    interactive : bool
        When enabled, left-click on a node to show only connections to that node.
        Right-click shows all connections.
    node_linewidth : float
        Line width for nodes.
    show : bool
        Show figure if ``True``.

    Returns
    -------
    fig : instance of matplotlib.figure.Figure
        The figure handle.
    ax : instance of matplotlib.projections.polar.PolarAxes
        The subplot handle.

    Notes
    -----
    This code is based on a circle graph example by Nicolas P. Rougier.

    By default, :func:`matplotlib.pyplot.savefig` does not take ``facecolor`` into
    account when saving, even if set when a figure is generated. This can be addressed
    via, e.g.::

    >>> fig.savefig(fname_fig, facecolor='black') # doctest:+SKIP

    If ``facecolor`` is not set via :func:`matplotlib.pyplot.savefig`, the figure
    labels, title, and legend may be cut off in the output figure.

    .. versionchanged:: 1.0
       Renamed from ``plot_connectivity_circle``.
    """
    from mne_connectivity import Connectivity

    _validate_type(con, Connectivity, "`con`", "Connectivity")
    _check_data_is_real(con.get_data("raveled"))
    _check_option("selection", selection, ["both", "seeds", "targets"])
    _validate_type(info, (mne.Info, None), "`info`", "mne.Info or None")
    info = _check_info(info, con.names)
    # keep only the channels in con, in the same order, so that indices match
    info = mne.pick_info(
        info, mne.pick_channels(info["ch_names"], con.names, ordered=True)
    )

    # get the connections to show: without trivial self-connections, the duplicate
    # half of symmetric data, connections of bad channels, and unpicked connections
    data, indices, is_multivar, _, duplicate_cons_mask = _handle_data_and_indices(
        con, info
    )
    if is_multivar:
        raise ValueError("Multivariate connectivity is not supported.")
    node_names, _ = _get_node_names_and_indices(con.names, node_aliases, indices, False)
    keep = ~duplicate_cons_mask
    picked = np.zeros(len(data), dtype=bool)
    picked[_handle_picks(picks, exclude, info, indices, False, selection)] = True
    keep &= picked
    data, indices = data[keep], (indices[0][keep], indices[1][keep])
    if data.size == 0:
        raise ValueError(
            "There are no connections to plot. Check `picks`, `selection`, and "
            "`exclude`, and the bad channels in `info`."
        )

    dark_background = np.mean(to_rgb(facecolor)) < 0.5
    node_textcolors = None
    if not is_color_like(textcolor):
        node_textcolors = list(textcolor)
        if len(node_textcolors) != len(con.names):
            raise ValueError(
                "`textcolor` must be a single color or one color per node "
                f"({len(con.names)}), got {len(node_textcolors)} colors."
            )
        textcolor = "white" if dark_background else "black"

    # choose the colormap and limits from the connections that are drawn
    values = data[np.isfinite(data)]
    if n_lines is not None and values.size > n_lines:  # only the strongest are drawn
        values = values[np.abs(values) >= np.sort(np.abs(values))[-n_lines]]
    vmin, vmax = _setup_vmin_vmax(values, vmin, vmax)
    if dark_background and "berlin" in matplotlib.colormaps:
        pos_neg_cmap = "berlin"
    else:
        pos_neg_cmap = "RdBu_r"
    colormap = _setup_cmap(
        colormap, vmin, vmax, pos_cmap="hot", neg_cmap="hot", pos_neg_cmap=pos_neg_cmap
    )
    if cnorm is not None:
        # _plot_connectivity_circle scales colors linearly between vmin and vmax, so
        # apply the normalization through the colormap instead
        cnorm = copy.copy(cnorm)  # do not change the user's object
        cnorm.autoscale_None(values)
        vmin, vmax = cnorm.vmin, cnorm.vmax
        if isinstance(colormap, str):
            colormap = matplotlib.colormaps[colormap]
        colormap = ListedColormap(colormap(cnorm(np.linspace(vmin, vmax, 1024))))

    fig, ax = _plot_connectivity_circle(
        con=data,
        node_names=node_names,
        indices=indices,
        n_lines=n_lines,
        node_angles=node_angles,
        node_width=node_width,
        node_height=node_height,
        node_colors=node_colors,
        facecolor=facecolor,
        textcolor=textcolor,
        node_edgecolor=node_edgecolor,
        linewidth=linewidth,
        colormap=colormap,
        vmin=vmin,
        vmax=vmax,
        colorbar=colorbar,
        title=title,
        colorbar_size=colorbar_size,
        colorbar_pos=colorbar_pos,
        fontsize_title=fontsize_title,
        fontsize_names=fontsize_names,
        fontsize_colorbar=fontsize_colorbar,
        padding=padding,
        ax=ax,
        interactive=interactive,
        node_linewidth=node_linewidth,
        show=False,
    )
    if node_textcolors is not None:
        for text, color in zip(ax.texts, node_textcolors):
            text.set_color(color)
    plt_show(show)
    return fig, ax
