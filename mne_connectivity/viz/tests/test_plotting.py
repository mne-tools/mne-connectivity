# Authors: The MNE-Connectivity developers.
#
# License: BSD-3-Clause

import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from mne.viz.utils import _fake_click
from numpy.testing import assert_allclose

from mne_connectivity import (
    Connectivity,
    EpochConnectivity,
    EpochSpectralConnectivity,
    EpochSpectroTemporalConnectivity,
    EpochTemporalConnectivity,
    SpectralConnectivity,
    SpectroTemporalConnectivity,
    TemporalConnectivity,
    plot_connectivity,
    plot_spectral_connectivity,
    plot_spectrotemporal_connectivity,
    plot_temporal_connectivity,
    seed_target_multivariate_indices,
)
from mne_connectivity.utils import (
    _check_if_multivariate_indices,
    _get_unique_multivariate_nodes_and_indices,
)

N_NODES, N_FREQS, N_TIMES = 4, 5, 3
FREQS = np.arange(5.0, 5.0 + N_FREQS)
TIMES = np.arange(N_TIMES) / 10.0
# kind -> (plot function, class, extra positional args, per-connection data shape)
PLOTTERS = dict(
    matrix=(plot_connectivity, Connectivity, (), ()),
    spectral=(plot_spectral_connectivity, SpectralConnectivity, (FREQS,), (N_FREQS,)),
    temporal=(plot_temporal_connectivity, TemporalConnectivity, (TIMES,), (N_TIMES,)),
    spectrotemporal=(
        plot_spectrotemporal_connectivity,
        SpectroTemporalConnectivity,
        (FREQS, TIMES),
        (N_FREQS, N_TIMES),
    ),
)
# kind -> epoched connectivity class
EPOCH_CLASSES = dict(
    matrix=EpochConnectivity,
    spectral=EpochSpectralConnectivity,
    temporal=EpochTemporalConnectivity,
    spectrotemporal=EpochSpectroTemporalConnectivity,
)
# kwargs cropping the data, and the resulting x-axis limits, per kind
CROP = dict(
    spectral=(dict(fmin=6.0, fmax=8.0), (6.0, 8.0)),
    temporal=(dict(tmin=0.0, tmax=0.1), (0.0, 0.1)),
)
LINE_KINDS = ("spectral", "temporal")


def make_con(
    kind,
    *,
    indices="lower",
    symmetric=True,
    consistent_diag=True,
    n_comps=1,
    n_nodes=N_NODES,
    names=None,
):
    """Create a connectivity object of the requested kind, with random data."""
    _, klass, args, dims = PLOTTERS[kind]
    comps = () if n_comps == 1 else (n_comps,)
    kwargs = dict() if n_comps == 1 else dict(components=np.arange(n_comps))

    # Handle multivariate indices
    original_n_nodes, original_indices = None, None
    if isinstance(indices, tuple) and _check_if_multivariate_indices(indices):
        # Convert multivariate indices into bivariate (unnested) format in terms of
        # the unique channel sets. Save the original indices and n_nodes to restore
        # later when constructing the connectivity object.
        original_n_nodes, original_indices = n_nodes, indices
        nodes, indices = _get_unique_multivariate_nodes_and_indices(indices)
        n_nodes = len(nodes)

    # Create random data for full connectivity
    data = np.random.default_rng(44).random((n_nodes, n_nodes, *comps, *dims))
    assert symmetric in (True, False, "unknown")
    if symmetric == "unknown":
        method = "unknown"
    elif symmetric:
        method = "coh"
        data = (data + data.transpose(1, 0, *range(2, data.ndim))) / 2.0
    else:
        method = "imcoh"
    if consistent_diag and n_nodes > 1:
        data[np.arange(n_nodes), np.arange(n_nodes)] = 0.0

    # Trim the data to the requested connections
    if indices == "explicit":  # all-to-all tuple
        indices = np.unravel_index(np.arange(n_nodes**2), (n_nodes, n_nodes))
    assert indices in ("all", "lower", "upper") or isinstance(indices, tuple)
    if isinstance(indices, tuple):
        data = data[indices]
    elif indices == "all":
        data = data.reshape((-1, *data.shape[2:]))
    elif indices == "lower":
        data = data[np.tril_indices(n_nodes, -1)]
    else:  # upper
        data = data[np.triu_indices(n_nodes, 1)]

    # Handle multivariate connectivity
    if original_indices is not None:
        # Restore the original indices and n_nodes if indices was a multivariate tuple
        n_nodes, indices = original_n_nodes, original_indices
    elif n_comps > 1:
        # Convert indices to multivariate form (may have been 'explicit')
        indices = ([[ind] for ind in indices[0]], [[ind] for ind in indices[1]])

    if names is None:
        names = [f"ch{ii}" for ii in range(n_nodes)]

    return klass(
        data, *args, n_nodes=n_nodes, names=names, indices=indices, method=method,
        **kwargs,
    )  # fmt: skip


def click_node(fig, circle_ax, node, n_nodes, button=1):
    """Left/right click on a node of the circle plot."""
    # nodes sit at radius 9-10; offset the angle slightly so that the click never
    # lands exactly on the seam of the polar axes patch (where it is not contained)
    angle = 2 * np.pi * node / n_nodes + 0.05
    _fake_click(fig, circle_ax, (angle, 9.5), xform="data", button=button)


def visible(ax):
    """Return the visibility of every line in an axes."""
    return [line.get_visible() for line in ax.lines]


def plotted_values(figs, kind):
    """Return every connectivity value shown in the figure(s), then close them."""
    figs = figs if isinstance(figs, list) else [figs]
    if kind in LINE_KINDS:
        values = [
            line.get_ydata()
            for fig in figs
            for line in fig.axes[0].lines
            if line.get_visible()
        ]
    else:  # images, in which matrix entries without a connection are masked
        values = [np.ma.compressed(fig.axes[0].images[0].get_array()) for fig in figs]
    for fig in figs:
        plt.close(fig)
    return np.sort(np.concatenate([[], *values], axis=None))  # empty if no figures


@pytest.fixture
def info():
    """Return an info with two channel types (2 EEG, 2 grad) and no bads."""
    return mne.create_info(
        ["e0", "e1", "g0", "g1"], 100.0, ["eeg", "eeg", "grad", "grad"]
    )


def test_plot_matrix_connectivity():
    """Test plotting connectivity as a matrix."""
    con = make_con("matrix")

    fig = plot_connectivity(con, show=False)
    ax = fig.axes[0]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Targets", "Seeds")
    assert ax.get_title() == f"misc ~ misc | {con.method}"
    assert ax.images[-1].colorbar.ax.get_ylabel() == "Connectivity (A.U.)"
    # Should be a square matrix spanning min-max nodes
    assert ax.get_xlim() == (-0.5, N_NODES - 0.5)
    assert ax.get_ylim() == (N_NODES - 0.5, -0.5)

    # A single self-connection should fill the whole cell.
    single = make_con("matrix", indices="all", n_nodes=1)
    ax = plot_connectivity(single, show=False).axes[0]
    assert ax.images
    for image in ax.images:
        assert_allclose(image.get_extent(), (-0.5, 0.5, -0.5, 0.5))
    for ticks in (ax.get_xticks(), ax.get_yticks()):
        assert_allclose(ticks[np.abs(ticks) <= 0.5], [0])

    # With only mirrored connections selected, no figure needs color limits.
    def unexpected_vmin(data):
        pytest.fail("No color limits should be computed for an empty plot")

    figs = plot_connectivity(
        con, picks=[0], selection="seeds", vmin=unexpected_vmin, show=False
    )
    assert figs == []

    # Check square matrix also plotted when picking subset of nodes
    picks = (1,)
    indices = np.unravel_index(np.arange(N_NODES**2), (N_NODES, N_NODES))
    for selection in ("seeds", "targets", "both"):
        fig = plot_connectivity(con, picks=picks, selection=selection, show=False)
        ax = fig.axes[0]
        # Find which connections should be plotted
        eligible_seeds = [idx for idx, seed in enumerate(indices[0]) if seed in picks]
        eligible_targets = [
            idx for idx, target in enumerate(indices[1]) if target in picks
        ]
        if selection == "both":
            eligible_cons = sorted(set(eligible_seeds) | set(eligible_targets))
        elif selection == "seeds":
            eligible_cons = eligible_seeds
        else:  # selection == "targets"
            eligible_cons = eligible_targets
        min_node = np.min([indices[0][eligible_cons], indices[1][eligible_cons]])
        max_node = np.max([indices[0][eligible_cons], indices[1][eligible_cons]])
        assert ax.get_xlim() == (min_node - 0.5, max_node + 0.5)
        assert ax.get_ylim() == (max_node + 0.5, min_node - 0.5)


@pytest.mark.parametrize("symmetric", (True, False, "unknown"))
# Lower/upper with indonsistent diag isn't a valid combination
# Multivariate (n_comps > 1) is only supported for explicit indices
@pytest.mark.parametrize(
    ["indices", "consistent_diag", "n_components"],
    [
        ("all", True, 1),
        ("all", False, 1),
        ("lower", True, 1),
        ("upper", True, 1),
        ("explicit", True, 1),
        ("explicit", True, 2),
        ("explicit", False, 1),
        ("explicit", False, 2),
    ],
)  # lower/upper with inconsistent diag isn't a valid combination
def test_plot_matrix_connectivity_visible_cons(
    indices, symmetric, consistent_diag, n_components
):
    """Test connection visibility in the matrix plots.

    Multiple components are shown as separate figures.
    """
    con = make_con(
        "matrix",
        indices=indices,
        symmetric=symmetric,
        consistent_diag=consistent_diag,
        n_comps=n_components,
    )
    n_cons = con.get_data("raveled").shape[0]
    if n_components > 1:
        components = con.coords["components"].data

    figs = plot_connectivity(con, show=False)
    if not isinstance(figs, list):
        figs = [figs]
    # One figure per component
    assert len(figs) == n_components
    for comp_idx, fig in enumerate(figs):
        ax = fig.axes[0]
        title = f"misc ~ misc | {con.method}"
        if n_components > 1:
            title += f" | Component {components[comp_idx]}"
        assert ax.get_title() == title

        # Get image data, removing masked (i.e., NaN) values for missing entries
        data = ax.images[-1].get_array().compressed()

        # Check cell contents
        if indices == "explicit":
            # Show everything for explicit indices, regardless of possible symmetry or
            # diagonal having no actual info
            assert data.size == n_cons
        else:  # lower, upper, or all
            # Full matrix of connections will be plotted for data when all-to-all
            # connectivity is present, or full matrix can be inferred from tril/triu
            # portion
            n_plotted_cons = N_NODES**2  # all cons as baseline
            n_tri_cons = N_NODES * (N_NODES - 1) // 2
            # Remove a tril/triu portion from plotted & visible when this cannot be
            # inferred
            if indices != "all" and symmetric == "unknown":
                n_plotted_cons -= n_tri_cons  # remove a tril/triu portion
            # Remove diagonal from plotted & visible when this is not informative
            if consistent_diag:
                n_plotted_cons -= N_NODES
            assert data.size == n_plotted_cons


def test_plot_matrix_connectivity_options():
    """Test the colormap, colorbar, and masking options of the matrix plot."""
    con = make_con("matrix")
    # only the lower triangle of the all-to-all data is plotted
    data = con.get_data("dense")[np.tril_indices(N_NODES, -1)]
    lo, hi = data.min(), data.max()
    mixed = np.abs(data - 0.5).max()
    raveled = con.get_data("raveled")

    plot_connectivity(con)

    def remake(con, values):  # a copy of `con` with different data
        return Connectivity(
            values,
            n_nodes=con.n_nodes,
            indices=con.indices,
            names=con.names,
            method=con.method,
        )

    for this_con, kwargs, clim, cmap in (
        (con, dict(), (lo, hi), "Reds"),  # all-positive data spans its own limits
        (con, dict(vmin=0.2, vmax=0.8, cmap="viridis"), (0.2, 0.8), "viridis"),
        (con, dict(vmin=np.min, vmax=np.max), (lo, hi), "Reds"),  # callable bounds
        (con, dict(vmin=0.2), (0.2, hi), "Reds"),  # a missing bound falls back
        (con, dict(vmax=0.8), (lo, 0.8), "Reds"),
        (remake(con, -raveled), dict(), (-hi, -lo), "Blues_r"),  # all-negative data
        (remake(con, raveled - 0.5), dict(), (-mixed, mixed), "RdBu_r"),  # symmetric
    ):
        img = plot_connectivity(this_con, show=False, **kwargs).axes[0].images[0]
        assert (img.get_clim(), img.cmap.name) == (clim, cmap), kwargs

    # nodes are labelled by name, by tick index, or not at all
    for node_labels, expected in (("names", con.names), ("ticks", ["0"]), (None, [])):
        fig = plot_connectivity(con, node_labels=node_labels, show=False)
        fig.canvas.draw()
        labels = [text.get_text() for text in fig.axes[0].get_yticklabels()]
        assert set(expected) <= set(labels)
        assert (labels == []) == (node_labels is None)

    # the colorbar can be turned off, and an explicit normalization wins
    assert len(plot_connectivity(con, colorbar=False, show=False).axes) == 1
    cnorm = LogNorm(vmin=0.1, vmax=1.0)
    fig = plot_connectivity(con, cnorm=cnorm, show=False)
    assert fig.axes[0].images[0].norm is cnorm

    # masking
    mask = np.zeros((N_NODES, N_NODES), dtype=bool)
    mask[np.tril_indices(N_NODES, -2)] = True
    ax = plot_connectivity(con, mask=mask, mask_style="both", show=False).axes[0]
    assert len(ax.images) == 2  # masked and unmasked images
    assert len(ax.collections) > 0  # contour around the mask


def test_plot_matrix_connectivity_click():
    """Test clicking cells of the matrix plot to annotate them."""
    con = make_con("matrix")
    fig = plot_connectivity(con, show=False)
    fig.canvas.draw()
    ax = fig.axes[0]
    assert len(ax.texts) == 0
    assert ax.format_xdata(0.1) and ax.format_ydata(0.2)

    _fake_click(fig, ax, (1.0, 2.0), xform="data")
    assert [text.get_text() for text in ax.texts] == ["ch2\n~\nch1"]
    assert len(ax.patches) == 1  # cell highlighted with a rectangle

    # clicking another cell replaces the previous annotation
    _fake_click(fig, ax, (0.0, 3.0), xform="data")
    assert [text.get_text() for text in ax.texts] == ["ch3\n~\nch0"]
    assert len(ax.patches) == 1

    # right-clicking clears it (twice is a no-op)
    for _ in range(2):
        _fake_click(fig, ax, (0.0, 3.0), xform="data", button=3)
        assert len(ax.texts) == 0 and len(ax.patches) == 0

    # clicks outside the axes or outside the matrix are ignored
    _fake_click(fig, fig.axes[1], (0.5, 0.5))
    _fake_click(fig, ax, (N_NODES + 1.0, 0.0), xform="data")
    assert len(ax.texts) == 0

    # Non-consecutive nodes: the lower-left cell is still seed 3, target 1.
    for mode, labels in (("ticks", ["1", "3"]), ("names", ["ch1", "ch3"])):
        fig = plot_connectivity(con, picks=[(3, 1)], node_labels=mode, show=False)
        fig.canvas.draw()
        ax = fig.axes[0]
        _fake_click(fig, ax, (0.25, 0.25), xform="ax")
        assert [text.get_text() for text in ax.texts] == ["ch3\n~\nch1"]
        for ticks in (ax.get_xticklabels(), ax.get_yticklabels()):
            assert [tick.get_text() for tick in ticks if tick.get_text()] == labels
        if mode == "ticks":
            assert (ax.format_xdata(0.1), ax.format_ydata(0.9)) == ("1", "3")


@pytest.mark.parametrize("kind", LINE_KINDS)
def test_plot_line_connectivity(kind):
    """Test plotting connectivity as lines with a circle plot overview."""
    plot_func = PLOTTERS[kind][0]
    con = make_con(kind)
    n_cons = con.get_data("raveled").shape[0]
    xvar = con.freqs if kind == "spectral" else con.times
    xlabel = "Frequency (Hz)" if kind == "spectral" else "Time (s)"

    fig = plot_func(con, show=False)
    line_ax, circle_ax = fig.axes
    assert (line_ax.get_xlabel(), line_ax.get_ylabel()) == (
        xlabel,
        "Connectivity (A.U.)",
    )
    assert line_ax.get_title() == f"misc ~ misc | {con.method}"
    assert circle_ax.get_title() == "Node selection\n(seeds and targets)"
    assert line_ax.get_xlim() == (xvar[0], xvar[-1])

    # cropping the x axis
    crop_kwargs, xlim = CROP[kind]
    fig = plot_func(con, show=False, **crop_kwargs)
    line_ax, circle_ax = fig.axes
    assert line_ax.get_xlim() == xlim

    # highlighting, both as a single (start, stop) pair and as several
    for highlight, n_extra in (((xvar[0], xvar[1]), 1), ([xvar[:2], xvar[-2:]], 2)):
        fig = plot_func(con, highlight=highlight, show=False)
        line_ax, circle_ax = fig.axes
        assert len(line_ax.collections) == n_extra

    # without interactivity the connections aren't pickable, and all are visible
    fig = plot_func(con, interactive=False, show=False)
    line_ax, circle_ax = fig.axes
    assert circle_ax.get_title() == "Nodes"
    assert visible(line_ax) == [True] * n_cons
    assert not any(line.get_picker() for line in line_ax.lines)


@pytest.mark.parametrize("kind", LINE_KINDS)
@pytest.mark.parametrize("symmetric", (True, False, "unknown"))
@pytest.mark.parametrize(
    ["indices", "consistent_diag", "n_components"],
    [
        ("all", True, 1),
        ("all", False, 1),
        ("lower", True, 1),
        ("upper", True, 1),
        ("explicit", True, 1),
        ("explicit", False, 1),
        ("explicit", True, 2),
        ("explicit", False, 2),
    ],
)  # lower/upper with inconsistent diag isn't a valid combination
def test_plot_line_connectivity_visible_cons(
    kind, indices, symmetric, consistent_diag, n_components
):
    """Test connection visibility in the line plots.

    For connectivity data that is symmetric, it is better to start with only a subset of
    the connections visible, and alter this as different nodes are selected in the
    circle plot. For symmetric lower-/upper-triangular data, we also fill in the missing
    values to improve interactive visualisation. We exclude the diagonal connections
    from plotting if they are not informative (i.e., if they are all the same value).
    """
    plot_func = PLOTTERS[kind][0]
    con = make_con(
        kind,
        indices=indices,
        symmetric=symmetric,
        consistent_diag=consistent_diag,
        n_comps=n_components,
    )
    n_cons = con.get_data("raveled").shape[0]

    fig = plot_func(con, show=False)
    line_ax, _ = fig.axes

    # Check line visibility
    if indices == "explicit":
        # Show everything for explicit indices, regardless of possible symmetry or
        # diagonal having no actual info
        assert visible(line_ax) == [True] * n_cons * n_components
    else:  # lower, upper, or all
        # Full matrix of connections will be plotted for data when all-to-all
        # connectivity is present, or full matrix can be inferred from tril/triu portion
        plot_indices = np.unravel_index(np.arange(N_NODES**2), (N_NODES, N_NODES))
        # Remove a tril/triu portion from plotted when this cannot be inferred
        if indices != "all" and symmetric == "unknown":
            if indices == "lower":
                drop_indices = np.triu_indices(N_NODES, k=1)
            else:
                drop_indices = np.tril_indices(N_NODES, k=-1)
            drop_indices = list(zip(*drop_indices))
            cons_mask = np.array(
                [ind not in drop_indices for ind in list(zip(*plot_indices))]
            )
            plot_indices = (plot_indices[0][cons_mask], plot_indices[1][cons_mask])
        # Remove diagonal from plotted when this is not informative
        if consistent_diag:
            drop_indices = list(zip(*np.diag_indices(N_NODES)))
            cons_mask = np.array(
                [ind not in drop_indices for ind in list(zip(*plot_indices))]
            )
            plot_indices = (plot_indices[0][cons_mask], plot_indices[1][cons_mask])
        visible_cons = np.ones(len(plot_indices[0]), dtype=bool)
        # Remove a tril/triu portion from visible when data is symmetric
        if symmetric is True:
            if indices == "upper":
                drop_indices = np.tril_indices(N_NODES, k=-1)
            else:  # "lower" or "all"
                drop_indices = np.triu_indices(N_NODES, k=1)
            drop_indices = list(zip(*drop_indices))
            cons_mask = np.array(
                [ind not in drop_indices for ind in list(zip(*plot_indices))]
            )
            visible_cons[~cons_mask] = False
        assert visible(line_ax) == visible_cons.tolist()


@pytest.mark.parametrize("kind", LINE_KINDS)
@pytest.mark.parametrize("ci", ("sd", "range", 95.0, None))
def test_plot_line_connectivity_combine(kind, ci):
    """Test aggregating connections in the line plots."""
    plot_func = PLOTTERS[kind][0]
    con = make_con(kind)
    data = con.get_data("dense")[np.tril_indices(N_NODES, -1)]

    fig = plot_func(con, combine="mean", ci=ci, show=False)
    line_ax = fig.axes[0]
    assert len(fig.axes) == 1  # a single (combined) connection needs no circle plot
    assert len(line_ax.lines) == 1
    assert_allclose(line_ax.lines[0].get_ydata(), data.mean(axis=0))
    assert len(line_ax.collections) == (0 if ci is None else 1)

    # a callable combine is used as-is
    fig = plot_func(con, combine=lambda x: np.max(x, axis=0), ci=None, show=False)
    line_ax = fig.axes[0]
    assert_allclose(line_ax.lines[0].get_ydata(), data.max(axis=0))


def test_plot_line_connectivity_interactive():
    """Test selecting nodes in the circle plot and connections in the line plot."""
    con = make_con("spectral")
    fig = plot_spectral_connectivity(con, show=False)
    line_ax, circle_ax = fig.axes
    fig.canvas.draw()
    indices = np.unravel_index(np.arange(N_NODES**2), (N_NODES, N_NODES))
    diag_mask = indices[0] == indices[1]
    indices = (indices[0][~diag_mask], indices[1][~diag_mask])  # remove diagonal
    start = visible(line_ax)

    for node in range(N_NODES):
        click_node(fig, circle_ax, node, N_NODES)
        assert visible(line_ax) == list(indices[0] == node), f"node {node}"
        # the connection labels are hidden again on selection
        assert all(text.get_alpha() == 0 for text in line_ax.texts)
    click_node(fig, circle_ax, 0, N_NODES, button=3)  # right click resets
    assert visible(line_ax) == start

    # clicks away from the nodes, with another button, or outside the circle plot
    # do nothing
    _fake_click(fig, circle_ax, (0.05, 5.0), xform="data")
    click_node(fig, circle_ax, 1, N_NODES, button=2)
    _fake_click(fig, line_ax, (0.5, 0.5))
    assert visible(line_ax) == start

    # clicking a connection labels it, clicking elsewhere hides the label
    line = line_ax.lines[0]
    _fake_click(fig, line_ax, (line.get_xdata()[1], line.get_ydata()[1]), xform="data")
    (text,) = line_ax.texts
    assert (text.get_text(), text.get_alpha()) == ("ch1 ~ ch0", 1.0)
    _fake_click(fig, line_ax, (0.01, 0.99))
    assert text.get_alpha() == 0.0


@pytest.mark.parametrize("selection, selected", [("seeds", "ch2"), ("targets", "ch2")])
@pytest.mark.parametrize("colors", ("auto", "global", "relative"))
@pytest.mark.parametrize("symmetric", (True, False))
def test_plot_line_connectivity_selection(selection, selected, colors, symmetric):
    """Test restricting the plotted (and selectable) connections to picked channels."""
    # Note: using 'lower' indices, so 'upper' portion will be inferred in plots
    con = make_con("spectral", symmetric=symmetric)
    picks = ["ch1", "ch2"]
    unselectable = ["ch0", "ch3"]
    fig = plot_spectral_connectivity(
        con, picks=picks, selection=selection, colors=colors, cmap="viridis",
        show=False,
    )  # fmt: skip
    line_ax, circle_ax = fig.axes
    fig.canvas.draw()
    # For tril indices, ch1 appears 1x in seeds, 2x in targets; ch2 appears 2x in seeds,
    # 1x in targets. Because we fill missing 'upper' values to get full matrix, ch1 &
    # ch2 both end up appearing 3x in seeds, 3x in targets (so 6 connections total)
    n_picked_cons = 6
    assert len(line_ax.lines) == n_picked_cons
    # Afterinferring missing portions, the picked connections exist between all 4 chans
    node_names = [text.get_text() for text in circle_ax.texts]
    assert len(node_names) == 4

    # nodes that cannot act as the selected role are drawn faded out
    alphas = [node.get_alpha() for node in circle_ax.containers[0]]
    assert [
        name for name, alpha in zip(node_names, alphas) if alpha is not None
    ] == unselectable

    # clicking a faded node does nothing; a selectable one isolates its connections
    visible_before = visible(line_ax)
    click_node(fig, circle_ax, node_names.index(unselectable[0]), len(node_names))
    assert visible(line_ax) == visible_before
    click_node(fig, circle_ax, node_names.index(selected), len(node_names))
    assert sum(visible(line_ax)) == 3  # 3 cons per channel (as seed or target)


def test_plot_line_connectivity_colors():
    """Test which coloring of the connections ``colors='auto'`` uses."""

    def line_colors(con, colors, **kwargs):
        fig = plot_spectral_connectivity(con, colors=colors, show=False, **kwargs)
        line_colors = [line.get_color() for line in fig.axes[0].lines]
        plt.close(fig)
        return line_colors

    symmetric = make_con("spectral")  # lower-triangular, filled in to a full matrix
    for con, kwargs, expected in (
        (symmetric, dict(), "relative"),  # full matrix, explored interactively
        (symmetric, dict(picks=["ch1", "ch2"]), "global"),
        (symmetric, dict(picks=((1, 0), (2, 0), (3, 1))), "global"),
        (symmetric, dict(interactive=False), "global"),
        (make_con("spectral", indices="explicit"), dict(), "global"),
    ):
        other = "global" if expected == "relative" else "relative"
        auto = line_colors(con, "auto", **kwargs)
        assert auto == line_colors(con, expected, **kwargs), kwargs
        assert auto != line_colors(con, other, **kwargs), kwargs  # schemes differ


def test_plot_spectrotemporal_connectivity():
    """Test plotting spectro-temporal connectivity as images."""
    con = make_con("spectrotemporal")
    data = con.get_data("raveled")
    n_cons = data.shape[0]

    # Connections are averaged by default, giving one figure instead of one each
    fig = plot_spectrotemporal_connectivity(con, show=False)
    ax = fig.axes[0]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Time (s)", "Frequency (Hz)")
    assert ax.get_title() == f"misc ~ misc | combined nodes (n={n_cons}) | coh"
    assert_allclose(ax.images[0].get_array(), data.mean(axis=0))

    # Check without combining connections, which gives one figure per connection
    figs = plot_spectrotemporal_connectivity(con, combine=None, show=False)
    assert len(figs) == n_cons
    indices = np.tril_indices(N_NODES, -1)  # explicit "lower" indices
    for fig, seed, target in zip(figs, indices[0], indices[1], strict=True):
        assert fig.axes[0].get_title() == f"misc ~ misc | ch{seed} ~ ch{target} | coh"


@pytest.mark.parametrize("symmetric", (True, False, "unknown"))
@pytest.mark.parametrize(
    ["indices", "consistent_diag", "n_components"],
    [
        ("all", True, 1),
        ("all", False, 1),
        ("lower", True, 1),
        ("upper", True, 1),
        ("explicit", True, 1),
        ("explicit", False, 1),
        ("explicit", True, 2),
        ("explicit", False, 2),
    ],
)  # lower/upper with inconsistent diag isn't a valid combination
def test_plot_spectrotemporal_connectivity_visible_cons(
    indices, symmetric, consistent_diag, n_components
):
    """Test connection visibility in spectro-temporal plots."""
    n_nodes = 3  # fewer nodes to reduce number of opened figures
    con = make_con(
        "spectrotemporal",
        indices=indices,
        symmetric=symmetric,
        consistent_diag=consistent_diag,
        n_comps=n_components,
        n_nodes=n_nodes,
    )
    n_cons = con.get_data("raveled").shape[0]
    components = con.coords["components"].data if n_components > 1 else None

    figs_combined = plot_spectrotemporal_connectivity(con, show=False)
    figs_all = plot_spectrotemporal_connectivity(con, combine=None, show=False)

    if indices == "explicit":
        # Show everything for explicit indices, regardless of possible symmetry or
        # diagonal having no actual info
        n_plotted_cons = n_cons * n_components
        n_combined_cons = n_cons
    else:
        # Full matrix of connections will be plotted for data when all-to-all
        # connectivity is present, or full matrix can be inferred from tril/triu portion
        # and it is asymmetric. If full matrix is inferred from tril/triu portion and it
        # is symmetric, only the tril/triu portion is plotted.
        n_plotted_cons = n_combined_cons = n_nodes**2  # all cons as baseline
        n_tri_cons = n_nodes * (n_nodes - 1) // 2
        if indices != "all" and symmetric is not False:
            n_plotted_cons -= n_tri_cons  # remove a tril/triu portion
            n_combined_cons -= n_tri_cons
        # Symmetric portions aren't included when combining connections
        if indices == "all" and symmetric is True:
            n_combined_cons -= n_tri_cons  # remove a tril/triu portion
        if consistent_diag:
            n_plotted_cons -= n_nodes  # remove diagonal
            n_combined_cons -= n_nodes
        n_plotted_cons *= n_components  # each component is plotted separately

    if n_components > 1:
        assert len(figs_combined) == n_components  # one figure per component
        assert len(figs_all) == n_plotted_cons  # one figure per con * comp
        for comp_idx, comp in enumerate(components):
            assert (
                f"combined nodes ({comp}; n={n_combined_cons})"
                in figs_combined[comp_idx].axes[0].get_title()
            )
            assert "combined nodes" not in figs_all[comp_idx].axes[0].get_title()
    else:
        assert isinstance(figs_combined, Figure)  # single figure, returned directly
        assert len(figs_all) == n_plotted_cons  # one figure per connection
        assert (
            f"combined nodes (n={n_combined_cons})" in figs_combined.axes[0].get_title()
        )
        assert "combined nodes" not in figs_all[0].axes[0].get_title()


def test_plot_spectrotemporal_connectivity_options():
    """Test the options of the spectro-temporal connectivity plot."""
    con = make_con("spectrotemporal")

    # cropping in time and frequency, masking, and a log-spaced frequency axis
    mask = np.zeros((N_FREQS, N_TIMES), dtype=bool)
    mask[1:, 1:] = True
    fig = plot_spectrotemporal_connectivity(
        con, fmin=6.0, fmax=8.0, tmin=0.0, tmax=0.1, mask=mask, mask_style="mask",
        mask_cmap=None, colorbar=False, show=False,
    )  # fmt: skip
    ax = fig.axes[0]
    assert ax.images[0].get_array().shape == (3, 2)  # cropped
    assert len(ax.images) == 2 and len(ax.get_figure().axes) == 1  # masked, no cbar
    fig = plot_spectrotemporal_connectivity(con, yscale="log", show=False)
    ax = fig.axes[0]
    assert ax.get_yscale() == "log"


def test_plot_spectrotemporal_connectivity_combine():
    """Test aggregating connections in the spectro-temporal plots."""
    con = make_con("spectrotemporal")
    data = con.get_data("raveled")

    fig = plot_spectrotemporal_connectivity(con, combine="mean", show=False)
    assert isinstance(fig, Figure)  # single figure, returned directly
    ax = fig.axes[0]
    assert_allclose(ax.images[0].get_array(), data.mean(axis=0))
    expected_title = f"misc ~ misc | combined nodes (n={data.shape[0]}) | {con.method}"
    assert ax.get_title() == expected_title

    # a callable combine is used as-is
    fig = plot_spectrotemporal_connectivity(
        con, combine=lambda x: np.max(x, axis=0), show=False
    )
    assert isinstance(fig, Figure)  # single figure, returned directly
    ax = fig.axes[0]
    assert_allclose(ax.images[0].get_array(), data.max(axis=0))
    assert ax.get_title() == expected_title


@pytest.mark.parametrize("kind", list(PLOTTERS))
def test_plot_connectivity_channel_types(kind, info):
    """Test splitting figures by channel type and dropping bad channels."""
    plot_func = PLOTTERS[kind][0]
    con = make_con(kind, names=info["ch_names"])

    types = ["EEG ~ EEG", "Gradiometers ~ EEG", "Gradiometers ~ Gradiometers"]
    figs = plot_func(con, info=info, show=False)
    axes = [fig.axes[0] for fig in figs]
    assert len(figs) == len(axes) == len(types)
    assert [ax.get_title().split(" | ")[0] for ax in axes] == types
    if kind == "matrix":
        # Gradiometer seeds and EEG targets occupy the lower-left block.
        matrix = axes[1].images[0].get_array()
        assert_allclose(matrix[2:, :2].filled(np.nan), con.get_data("dense")[2:, :2])

    # dropping a bad EEG channel leaves only one EEG node, so no EEG ~ EEG figure
    info["bads"] = ["e1"]
    figs = plot_func(con, info=info, show=False)
    axes = [fig.axes[0] for fig in figs]
    assert len(figs) == len(axes) == len(types) - 1
    assert [ax.get_title().split(" | ")[0] for ax in axes] == types[1:]

    # bad channels that are not in the connectivity data are ignored
    info_extra = mne.create_info(
        info["ch_names"] + ["x"], 100.0, ["eeg", "eeg", "grad", "grad", "eeg"]
    )
    info_extra["bads"] = ["e1", "x"]
    figs = plot_func(con, info=info_extra, show=False)
    assert [fig.axes[0].get_title().split(" | ")[0] for fig in figs] == types[1:]


@pytest.mark.parametrize("kind", list(PLOTTERS))
@pytest.mark.parametrize("form", ("dense", "ragged", "masked"))
def test_plot_connectivity_multivariate(kind, form):
    """Test plotting multivariate connectivity with components and node aliases."""
    plot_func = PLOTTERS[kind][0]
    aliases = {(0, 1): "left", (2, 3, 4): "right"}
    if form == "dense":  # a single pair of equally sized nodes, in both directions
        indices = (np.array([[0, 1], [2, 3]]), np.array([[2, 3], [0, 1]]))
        aliases = {(0, 1): "left", (2, 3): "right"}
    elif form == "ragged":  # nodes of unequal size, giving 2 x 2 = 4 connections
        indices = seed_target_multivariate_indices(
            [[0, 1], [2, 3, 4]], [[2, 3, 4], [0, 1]]
        )
    else:  # the same nodes, padded out into a rectangular masked array
        indices = tuple(
            np.ma.masked_values(idcs, -1)
            for idcs in ([[0, 1, -1], [2, 3, 4]], [[2, 3, 4], [0, 1, -1]])
        )
    n_cons = len(indices[0])
    n_components = 2
    con = make_con(
        kind, indices=indices, n_comps=n_components, n_nodes=5, symmetric=False
    )  # do not use symmetric, otherwise lines overlap when picking
    components = con.coords["components"].data

    figs = plot_func(con, node_aliases=aliases, show=False)
    if kind in ["matrix", "spectrotemporal"]:  # one fig per component
        axes = [fig.axes[0] for fig in figs]
        assert len(figs) == n_components
        for ax, comp in zip(axes, components, strict=True):
            if kind == "matrix":
                title = f"misc ~ misc | {con.method} | Component {comp}"
            else:
                title = (
                    f"misc ~ misc | combined nodes ({comp}; n={n_cons}) | {con.method}"
                )
            assert ax.get_title() == title
    else:  # line plots allow multiple components per fig
        assert isinstance(figs, Figure)  # single figure, returned directly
        axes = figs.axes
        if kind in LINE_KINDS:
            # each component of each connection is drawn as its own line
            assert len(axes[0].lines) == n_cons * 2
            figs.canvas.draw()
            _fake_click(figs, axes[0], axes[0].lines[0].get_xydata()[1], xform="data")
            assert axes[0].texts[0].get_text() == "left ~ right (0)"


@pytest.mark.parametrize("kind", list(PLOTTERS))
@pytest.mark.parametrize("form", ("bivariate", "dense", "ragged", "masked"))
def test_plot_connectivity_picks_indices(kind, form):
    """Test picking the connections to plot by their seed and target indices."""
    plot_func = PLOTTERS[kind][0]
    # picks (not in the stored order), the connections they refer to, and a connection
    # that is not stored but resembles one that is
    if form == "bivariate":  # both directions are stored between ch0 and ch1
        indices = (np.array([0, 1, 1, 2]), np.array([1, 0, 3, 3]))
        picks, picked = [(2, 3), (1, 0)], [3, 1]
        missing = [(3, 2)]  # the reverse of a stored connection
    elif form == "dense":
        indices = (np.array([[0, 1], [2, 3]]), np.array([[2, 3], [0, 1]]))
        picks, picked = [([2, 3], [0, 1])], [1]
        missing = [([0, 3], [2, 1])]  # shares channels with a stored connection
    elif form == "ragged":  # nodes of unequal size, giving 2 x 2 = 4 connections
        indices = seed_target_multivariate_indices(
            [[0, 1], [2, 3, 4]], [[2, 3, 4], [0, 1]]
        )
        picks, picked = [([2, 3, 4], [0, 1]), ([0, 1], [2, 3, 4])], [3, 0]
        missing = [([0, 1], [2, 3])]  # the target is a subset of a stored node
    else:  # the same nodes, padded out into a rectangular masked array
        indices = tuple(
            np.ma.masked_values(idcs, -1)
            for idcs in ([[0, 1, -1], [2, 3, 4]], [[2, 3, 4], [0, 1, -1]])
        )
        picks, picked = [([2, 3, 4], [0, 1])], [1]
        missing = [([0, 1], [2, 3])]  # the target is a subset of a stored node
    is_multivar = form != "bivariate"
    con = make_con(
        kind, indices=indices, n_comps=2 if is_multivar else 1, n_nodes=5,
        symmetric=False,
    )  # fmt: skip
    expected = np.sort(con.get_data("raveled")[picked], axis=None)
    kwargs = dict(show=False)
    if kind == "spectrotemporal":
        kwargs["combine"] = None  # plot connections individually, not their average

    # exactly the picked connections are plotted
    figs = plot_func(con, picks=picks, **kwargs)
    assert_allclose(plotted_values(figs, kind), expected)

    # `selection` and `exclude` apply to channels, so do not change which connections
    # are plotted; non-default `exclude` always warns, but non-default `selection`
    # doesn't warn for line plots, as it still controls which nodes can be selected in
    # the circle plot of line plots
    for selection in ("seeds", "targets"):
        if kind in ("matrix", "spectrotemporal"):
            with pytest.warns(
                RuntimeWarning, match="The `selection` parameter is ignored"
            ):
                figs = plot_func(con, picks=picks, selection=selection, **kwargs)
                assert_allclose(plotted_values(figs, kind), expected)
        else:
            figs = plot_func(con, picks=picks, selection=selection, **kwargs)
            assert_allclose(plotted_values(figs, kind), expected)
    with pytest.warns(RuntimeWarning, match="The `exclude` parameter is ignored"):
        figs = plot_func(con, picks=picks, exclude=["ch2"], **kwargs)  # ch2 is picked
    assert_allclose(plotted_values(figs, kind), expected)

    # picks must match the format of the connectivity data
    if is_multivar:  # the first channel of each node
        wrong_picks = [tuple(node[0] for node in idcs) for idcs in picks]
        match = "data is multivariate, but got bivariate picks"
    else:  # single-channel nodes
        wrong_picks = [tuple([node] for node in idcs) for idcs in picks]
        match = "data is bivariate, but got multivariate picks"
    with pytest.raises(ValueError, match=match):
        plot_func(con, picks=wrong_picks, **kwargs)
    with pytest.raises(
        ValueError, match="not found in the indices of the connectivity object"
    ):
        plot_func(con, picks=missing, **kwargs)

    # tuples in picks must have length 2 (for seed and target indices)
    with pytest.raises(ValueError, match="each tuple must have length 2"):
        plot_func(con, picks=[(0, 1), (0, 1, 2)], **kwargs)

    # picks using con.indices format is caught
    with pytest.raises(ValueError, match="`picks` should be an array-like of tuples"):
        plot_func(con, picks=con.indices, **kwargs)


@pytest.mark.parametrize("kind", list(PLOTTERS))
@pytest.mark.parametrize("indices", ("lower", "all"))
def test_plot_connectivity_picks_indices_symmetric(kind, indices):
    """Test picking connections that duplicate others in symmetric connectivity."""
    plot_func = PLOTTERS[kind][0]
    con = make_con(kind, indices=indices)  # symmetric
    dense = con.get_data("dense")  # upper triangle is filled in for "lower"
    kwargs = dict(show=False)
    if kind == "spectrotemporal":
        kwargs["combine"] = None  # plot connections individually, not their average

    # (0, 1) duplicates (1, 0), so is hidden or skipped when plotting all connections,
    # but is plotted when requested, alone or alongside the connection it duplicates
    for plot_picks in ([(0, 1)], [(1, 0), (0, 1)]):
        figs = plot_func(con, picks=plot_picks, **kwargs)
        con_picks = tuple(pick for pick in zip(*plot_picks))
        assert_allclose(
            plotted_values(figs, kind), np.sort(dense[con_picks], axis=None)
        )

    # the diagonal is dropped as uninformative (it is all zeros), so cannot be picked
    with pytest.raises(ValueError, match="self-connections may be dropped"):
        plot_func(con, picks=[(0, 0)], **kwargs)


@pytest.mark.parametrize(
    "kind, kwargs, error, match",
    [
        # checks specific to these functions
        ("spectral", dict(con=0), TypeError, "instance of SpectralConnectivity"),
        ("matrix", dict(complex=True), ValueError, "complex-valued connectivity"),
        ("spectral", dict(bad_info=True), ValueError, "Missing channels"),
        ("spectral", dict(node_aliases={9: "x"}), ValueError, "must be present in"),
        ("spectral", dict(ci=101.0), ValueError, "must be > 0 and <= 100"),
        ("spectral", dict(highlight=[1.0, 2.0, 3.0]), ValueError, "shape \\(2,\\)"),
        (
            "spectrotemporal",
            dict(mask=np.zeros((2, 2), dtype=bool)),
            ValueError,
            "Mask shape .* does not match data shape",
        ),
        # one representative check per set of allowed option values
        ("spectral", dict(selection="bad"), ValueError, "the 'selection' parameter"),
        ("spectral", dict(combine="bad"), ValueError, "the 'combine' parameter"),
        ("matrix", dict(node_labels="bad"), ValueError, "the 'node_labels' parameter"),
    ],
)
def test_plot_connectivity_errors(kind, kwargs, error, match):
    """Test the input validation of the connectivity plotting functions."""
    plot_func, klass, args, _ = PLOTTERS[kind]
    con = kwargs.pop("con", None)
    if con is None:
        con = make_con(kind)
        if kwargs.pop("complex", False):
            con = klass(
                con.get_data("raveled") * 1j,
                *args,
                n_nodes=N_NODES,
                indices=con.indices,
                names=con.names,
            )
    if kwargs.pop("bad_info", False):
        kwargs["info"] = mne.create_info(["other"], 1.0, "misc")
    with pytest.raises(error, match=match):
        plot_func(con, show=False, **kwargs)


@pytest.mark.parametrize("kind", list(PLOTTERS))
def test_plot_connectivity_epoched(kind):
    """Test that epoched connectivity is plotted as its average over epochs."""
    plot_func, _, args, _ = PLOTTERS[kind]
    con = make_con(kind)
    data = con.get_data("raveled")
    epoched = EPOCH_CLASSES[kind](
        np.stack([2 * data, 0 * data]),  # averages to the data of `con`
        *args,
        n_nodes=con.n_nodes,
        names=con.names,
        indices=con.indices,
        method=con.method,
    )

    def drawn(figs):
        """Get the data drawn in the images and lines of the figures."""
        axes = [
            ax
            for fig in (figs if isinstance(figs, list) else [figs])
            for ax in fig.axes
        ]
        images = [
            np.ma.filled(im.get_array().astype(float), np.nan)
            for ax in axes
            for im in ax.images
        ]
        lines = [line.get_ydata() for ax in axes for line in ax.lines]
        return images + lines

    want, got = drawn(plot_func(con, show=False)), drawn(plot_func(epoched, show=False))
    assert len(got) == len(want) > 0
    for got_data, want_data in zip(got, want):
        assert_allclose(got_data, want_data)
