"""Functions to plot on circle as for connectivity."""

# Authors: Adam Li <adam2392@gmail.com>
#          Alex Rockhill <aprockhill@mailbox.org>
#
# License: Simplified BSD

import copy

import matplotlib
import mne
import numpy as np
from matplotlib.colors import ListedColormap, LogNorm, to_rgb
from mne.utils import _validate_type
from mne.utils.check import _check_option
from mne.viz.circle import _plot_connectivity_circle
from mne.viz.utils import plt_show

from ..utils import fill_doc
from .helpers import (
    _check_data_is_real,
    _check_info,
    _get_connection_types,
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
    node_textcolors=None,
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
    %(viz_info)s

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
        (``strength=abs(con)``) of each connection type are drawn.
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
    textcolor : str
        Color to use for text. See :mod:`matplotlib.colors`.
    node_textcolors : list of color | None
        Colors to use for the node names, one per node in the order of ``con.names``.
        If ``None`` (default), ``textcolor`` is used.

        .. versionadded:: 1.0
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
        Display a colorbar or not. With logarithmic normalization, a type with
        no positive connections uses the lowest color and has no colorbar
        unless both limits are specified in ``cnorm``.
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
        The axes to use when plotting a single connection type.
    interactive : bool
        When enabled, left-click on a node to show only connections to that node.
        Right-click shows all connections.
    node_linewidth : float
        Line width for nodes.
    show : bool
        Show figure if ``True``.

    Returns
    -------
    plot : tuple | list of tuple
        The (figure, polar axes) pair. If multiple connection types are drawn,
        a list of pairs is returned, one per type, each with its own color scale.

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
    data, indices, is_multivar, is_symmetric, duplicate_cons_mask = (
        _handle_data_and_indices(con, info)
    )
    if is_multivar:
        raise ValueError("Multivariate connectivity is not supported.")
    node_names, _ = _get_node_names_and_indices(con.names, node_aliases, indices, False)
    picks = _handle_picks(picks, exclude, info, indices, False, selection)
    # Keep one representative of each symmetric pair.
    picks = np.asarray(picks, dtype=int)[~duplicate_cons_mask[picks]]
    con_types = _get_connection_types(
        info, tuple(idx[picks] for idx in indices), is_symmetric=is_symmetric
    )
    if not picks.size:
        raise ValueError(
            "There are no connections to plot. Check `picks`, `selection`, and "
            "`exclude`, and the bad channels in `info`."
        )

    if node_textcolors is not None and len(node_textcolors) != len(con.names):
        raise ValueError(
            f"`node_textcolors` must give one color per node ({len(con.names)}), "
            f"got {len(node_textcolors)}."
        )

    if np.mean(to_rgb(facecolor)) < 0.5 and "berlin" in matplotlib.colormaps:
        pos_neg_cmap = "berlin"
    else:
        pos_neg_cmap = "RdBu_r"
    types = np.unique(con_types)
    if ax is not None and len(types) > 1:
        raise ValueError("A single ax cannot display multiple connection types.")
    if cnorm is not None:
        vmin, vmax = cnorm.vmin, cnorm.vmax
    plots = []
    for con_type in types:
        selected = picks[con_types == con_type]
        if n_lines is not None and len(selected) > n_lines:
            strength = np.abs(data[selected])
            selected = selected[strength >= np.sort(strength)[-n_lines]]
        values = data[selected]
        type_colorbar = colorbar
        type_cnorm = None
        if isinstance(cnorm, LogNorm) and not cnorm.scaled() and not np.any(values > 0):
            # There is no log scale to infer. Map all edges to the lowest color.
            type_colorbar = False
            type_vmin, type_vmax = 0.0, 1.0
        elif cnorm is not None:
            # A shallow copy would notify the caller's callbacks on autoscaling.
            type_cnorm = copy.deepcopy(cnorm)
            type_cnorm.autoscale_None(values)
            type_vmin, type_vmax = type_cnorm.vmin, type_cnorm.vmax
        else:
            type_vmin, type_vmax = _setup_vmin_vmax(values, vmin, vmax)
        # A whole group can be clipped by an explicit limit. Keep that limit
        # fixed and extend only the automatic side of the scale.
        if type_vmin >= type_vmax:
            if vmin is not None and vmax is None:
                type_vmax = type_vmin + 0.1 * (abs(type_vmin) or 1.0)
            elif vmax is not None and vmin is None:
                type_vmin = type_vmax - 0.1 * (abs(type_vmax) or 1.0)
        type_cmap = _setup_cmap(
            colormap,
            type_vmin,
            type_vmax,
            pos_cmap="hot",
            neg_cmap="hot",
            pos_neg_cmap=pos_neg_cmap,
        )
        if type_vmin == type_vmax:
            margin = 0.1 * (abs(type_vmin) or 1.0)
            type_vmin, type_vmax = type_vmin - margin, type_vmax + margin
        if cnorm is not None:
            # The circle plot scales linearly, so apply the norm through the colormap.
            if isinstance(type_cmap, str):
                type_cmap = matplotlib.colormaps[type_cmap]
            if type_cnorm is None:
                type_cmap = ListedColormap([type_cmap(0.0)])
            else:
                type_cnorm.vmin, type_cnorm.vmax = type_vmin, type_vmax
                type_cmap = ListedColormap(
                    type_cmap(type_cnorm(np.linspace(type_vmin, type_vmax, 1024)))
                )
        group_title = title
        if len(types) > 1:
            group_title = f"{title} | {con_type}" if title else con_type
        fig, type_ax = _plot_connectivity_circle(
            con=values,
            node_names=node_names,
            indices=tuple(idx[selected] for idx in indices),
            node_angles=node_angles,
            node_width=node_width,
            node_height=node_height,
            node_colors=node_colors,
            facecolor=facecolor,
            textcolor=textcolor,
            node_edgecolor=node_edgecolor,
            linewidth=linewidth,
            colormap=type_cmap,
            vmin=type_vmin,
            vmax=type_vmax,
            colorbar=type_colorbar,
            title=group_title,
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
            for text, color in zip(type_ax.texts, node_textcolors):
                text.set_color(color)
        plots.append((fig, type_ax))
    plt_show(show)
    return plots[0] if len(plots) == 1 else plots
