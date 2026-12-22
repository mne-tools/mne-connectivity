# Authors: Alexandre Gramfort <alexandre.gramfort@inria.fr>
#          Denis Engemann <denis.engemann@gmail.com>
#          Martin Luessi <mluessi@nmr.mgh.harvard.edu>
#
# License: Simplified BSD


import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.colors import TwoSlopeNorm, to_hex
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from matplotlib.projections.polar import PolarAxes
from mne.viz import circular_layout

from mne_connectivity import Connectivity
from mne_connectivity.viz import plot_circle_connectivity


@pytest.mark.parametrize("limit", [None, 1])
def test_circle_connection_types(sensor_pairs, limit):
    """Each figure contains only the edges of its connection type."""
    con, info, expected, data = sensor_pairs
    angles = 90 * np.array([["A~B", "A-B", "C"].index(name) for name in con.names])
    result = con.plot_circle(
        info=info, node_angles=angles, node_width=1, n_lines=limit, show=False
    )
    plots = result if isinstance(result, list) else [result]
    assert len({fig for fig, ax in plots}) == len(expected)
    assert {ax.get_title() for _, ax in plots} == expected.keys()
    for fig, ax in plots:
        drawn = [
            tuple(sorted(np.rint(p.get_path().vertices[[0, -1], 0] / (np.pi / 2))))
            for p in ax.patches
            if isinstance(p, PathPatch)
        ]
        edges = expected[ax.get_title()]
        # Edges are listed strongest first (0.95, 0.75, 0.5).
        assert sorted(drawn) == edges[:limit]
        weights = [data[edge] for edge in edges[:limit]]
        low, high = min(weights), max(weights)
        if low == high:
            low, high = low * 0.9, high * 1.1
        assert fig.axes[1].get_ylim() == pytest.approx((low, high))
    if len(expected) > 1:
        with pytest.raises(ValueError, match="single ax"):
            con.plot_circle(info=info, ax=ax, show=False)


def test_circle_type_colormaps():
    """Choose automatic colors by type and honor explicit limits for every type."""
    from mne import create_info

    info = create_info(["A", "B", "C"], 100, ["eeg", "eeg", "dbs"])
    con = Connectivity(
        np.array([0.8, -0.5, 0.4]),
        n_nodes=3,
        names=info.ch_names,
        indices=([0, 0, 1], [1, 2, 2]),
    )
    plots = con.plot_circle(info=info, facecolor="white", show=False)
    cmaps = {ax.get_title(): fig.axes[1]._colorbar.cmap.name for fig, ax in plots}
    assert cmaps == {"EEG ~ EEG": "hot", "EEG ~ DBS": "RdBu_r"}
    plots = con.plot_circle(info=info, vmin=-1, vmax=1, colormap="viridis", show=False)
    for fig, _ in plots:
        assert fig.axes[1].get_ylim() == (-1, 1)
        assert fig.axes[1]._colorbar.cmap.name == "viridis"

    # Each type autoscales independently without changing the caller's norm.
    norm = mpl.colors.Normalize()
    norm.callbacks.connect("changed", lambda: pytest.fail("Caller norm notified"))
    colors = ["red", "green", "blue"]
    plots = con.plot_circle(info=info, cnorm=norm, node_textcolors=colors, show=False)
    limits = {"EEG ~ EEG": (0.72, 0.88), "EEG ~ DBS": (-0.5, 0.4)}
    assert norm.vmin is None and norm.vmax is None
    for fig, ax in plots:
        assert fig.axes[1].get_ylim() == pytest.approx(limits[ax.get_title()])
        assert [text.get_color() for text in ax.texts] == colors
        if ax.get_title() == "EEG ~ EEG":  # single edge at the center of the scale
            np.testing.assert_allclose(
                _line_colors(ax)[0], mpl.colormaps["hot"](0.5), atol=0.015
            )


@pytest.mark.parametrize(
    "limits, title, endpoint",
    [
        ({"vmin": 0.5}, "EEG ~ DBS", 0.0),
        ({"vmin": 0.2}, "EEG ~ DBS", 0.0),
        ({"vmax": 0.5}, "EEG ~ EEG", 1.0),
        ({"vmax": 0.9}, "EEG ~ EEG", 1.0),
    ],
)
@pytest.mark.parametrize("norm_cls", [None, mpl.colors.Normalize, mpl.colors.LogNorm])
def test_circle_one_sided_limits(limits, title, endpoint, norm_cls):
    """Groups outside or on the fixed limit use the correct end of the colormap."""
    from mne import create_info

    info = create_info(["A", "B", "C"], 100, ["eeg", "eeg", "dbs"])
    con = Connectivity(
        np.array([0.9, 0.2]), n_nodes=3, names=info.ch_names, indices=([0, 0], [1, 2])
    )
    norm = norm_cls(**limits) if norm_cls is not None else None
    kwargs = dict(cnorm=norm) if norm is not None else limits
    plots = con.plot_circle(info=info, colormap="viridis", show=False, **kwargs)
    if norm is not None:
        assert (norm.vmin, norm.vmax) == (limits.get("vmin"), limits.get("vmax"))
    fig, ax = next(plot for plot in plots if plot[1].get_title() == title)
    np.testing.assert_allclose(_line_colors(ax)[0], mpl.colormaps["viridis"](endpoint))
    low, high = fig.axes[1].get_ylim()
    assert low < high
    assert (low if endpoint == 0 else high) == next(iter(limits.values()))


@pytest.mark.parametrize("limits", [{}, {"vmax": 1}, {"vmin": 0.1, "vmax": 1}])
def test_circle_log_norm_nonpositive_group(limits):
    """Keep nonpositive edges without inventing logarithmic limits for their type."""
    from mne import create_info

    info = create_info(list("ABCD"), 100, ["eeg", "eeg", "eeg", "dbs"])
    con = Connectivity(
        np.array([0.9, 0.2, 0.0, -0.3]),
        n_nodes=4,
        names=info.ch_names,
        indices=([0, 0, 1, 2], [1, 2, 3, 3]),
    )
    norm = mpl.colors.LogNorm(**limits)
    cmap = mpl.colormaps["viridis"].with_extremes(under="red")
    plots = con.plot_circle(info=info, cnorm=norm, colormap=cmap, show=False)
    assert (norm.vmin, norm.vmax) == (limits.get("vmin"), limits.get("vmax"))
    groups = {ax.get_title(): (fig, ax) for fig, ax in plots}
    fig, ax = groups["EEG ~ DBS"]
    np.testing.assert_allclose(_line_colors(ax), cmap([0.0, 0.0]))
    if norm.scaled():
        assert fig.axes[1].get_ylim() == (0.1, 1)
    else:
        assert len(fig.axes) == 1
    fig, _ = groups["EEG ~ EEG"]
    expected = (limits.get("vmin", 0.2), limits.get("vmax", 0.9))
    assert fig.axes[1].get_ylim() == pytest.approx(expected, abs=1e-14)


def test_plot_circle_connectivity():
    """Test plotting connectivity circle."""
    node_order = [
        "frontalpole-lh",
        "parsorbitalis-lh",
        "lateralorbitofrontal-lh",
        "rostralmiddlefrontal-lh",
        "medialorbitofrontal-lh",
        "parstriangularis-lh",
        "rostralanteriorcingulate-lh",
        "temporalpole-lh",
        "parsopercularis-lh",
        "caudalanteriorcingulate-lh",
        "entorhinal-lh",
        "superiorfrontal-lh",
        "insula-lh",
        "caudalmiddlefrontal-lh",
        "superiortemporal-lh",
        "parahippocampal-lh",
        "middletemporal-lh",
        "inferiortemporal-lh",
        "precentral-lh",
        "transversetemporal-lh",
        "posteriorcingulate-lh",
        "fusiform-lh",
        "postcentral-lh",
        "bankssts-lh",
        "supramarginal-lh",
        "isthmuscingulate-lh",
        "paracentral-lh",
        "lingual-lh",
        "precuneus-lh",
        "inferiorparietal-lh",
        "superiorparietal-lh",
        "pericalcarine-lh",
        "lateraloccipital-lh",
        "cuneus-lh",
        "cuneus-rh",
        "lateraloccipital-rh",
        "pericalcarine-rh",
        "superiorparietal-rh",
        "inferiorparietal-rh",
        "precuneus-rh",
        "lingual-rh",
        "paracentral-rh",
        "isthmuscingulate-rh",
        "supramarginal-rh",
        "bankssts-rh",
        "postcentral-rh",
        "fusiform-rh",
        "posteriorcingulate-rh",
        "transversetemporal-rh",
        "precentral-rh",
        "inferiortemporal-rh",
        "middletemporal-rh",
        "parahippocampal-rh",
        "superiortemporal-rh",
        "caudalmiddlefrontal-rh",
        "insula-rh",
        "superiorfrontal-rh",
        "entorhinal-rh",
        "caudalanteriorcingulate-rh",
        "parsopercularis-rh",
        "temporalpole-rh",
        "rostralanteriorcingulate-rh",
        "parstriangularis-rh",
        "medialorbitofrontal-rh",
        "rostralmiddlefrontal-rh",
        "lateralorbitofrontal-rh",
        "parsorbitalis-rh",
        "frontalpole-rh",
    ]
    label_names = [
        "bankssts-lh",
        "bankssts-rh",
        "caudalanteriorcingulate-lh",
        "caudalanteriorcingulate-rh",
        "caudalmiddlefrontal-lh",
        "caudalmiddlefrontal-rh",
        "cuneus-lh",
        "cuneus-rh",
        "entorhinal-lh",
        "entorhinal-rh",
        "frontalpole-lh",
        "frontalpole-rh",
        "fusiform-lh",
        "fusiform-rh",
        "inferiorparietal-lh",
        "inferiorparietal-rh",
        "inferiortemporal-lh",
        "inferiortemporal-rh",
        "insula-lh",
        "insula-rh",
        "isthmuscingulate-lh",
        "isthmuscingulate-rh",
        "lateraloccipital-lh",
        "lateraloccipital-rh",
        "lateralorbitofrontal-lh",
        "lateralorbitofrontal-rh",
        "lingual-lh",
        "lingual-rh",
        "medialorbitofrontal-lh",
        "medialorbitofrontal-rh",
        "middletemporal-lh",
        "middletemporal-rh",
        "paracentral-lh",
        "paracentral-rh",
        "parahippocampal-lh",
        "parahippocampal-rh",
        "parsopercularis-lh",
        "parsopercularis-rh",
        "parsorbitalis-lh",
        "parsorbitalis-rh",
        "parstriangularis-lh",
        "parstriangularis-rh",
        "pericalcarine-lh",
        "pericalcarine-rh",
        "postcentral-lh",
        "postcentral-rh",
        "posteriorcingulate-lh",
        "posteriorcingulate-rh",
        "precentral-lh",
        "precentral-rh",
        "precuneus-lh",
        "precuneus-rh",
        "rostralanteriorcingulate-lh",
        "rostralanteriorcingulate-rh",
        "rostralmiddlefrontal-lh",
        "rostralmiddlefrontal-rh",
        "superiorfrontal-lh",
        "superiorfrontal-rh",
        "superiorparietal-lh",
        "superiorparietal-rh",
        "superiortemporal-lh",
        "superiortemporal-rh",
        "supramarginal-lh",
        "supramarginal-rh",
        "temporalpole-lh",
        "temporalpole-rh",
        "transversetemporal-lh",
        "transversetemporal-rh",
    ]

    group_boundaries = [0, len(label_names) / 2]
    node_angles = circular_layout(
        label_names, node_order, start_pos=90, group_boundaries=group_boundaries
    )
    dense = np.random.default_rng(0).standard_normal((68, 68))
    con = Connectivity(
        (dense + dense.T).ravel(), n_nodes=68, names=label_names, indices="all"
    )
    plot_circle_connectivity(con, n_lines=300, node_angles=node_angles, title="test")

    # the plot_circle method of connectivity containers returns the figure and axes
    con = Connectivity(
        data=np.array([0.25, 0.5, 0.75]),
        n_nodes=3,
        names=["a", "b", "c"],
        indices="lower",
        method="coh",
    )
    fig, ax = con.plot_circle(show=False)
    assert isinstance(fig, Figure)
    assert isinstance(ax, PolarAxes)

    # picks keeps the connections involving any of the picked channels
    _, ax = plot_circle_connectivity(con, picks=["a"], show=False)
    assert len(_line_colors(ax)) == 2  # a~b and a~c

    # node names come from con.names, or from node_aliases
    _, ax = plot_circle_connectivity(con, node_aliases={0: "x"}, show=False)
    assert [text.get_text() for text in ax.texts] == ["x", "b", "c"]

    # node_textcolors gives one color per node name; other text keeps textcolor
    colors = ["red", "green", "blue"]
    _, ax = plot_circle_connectivity(
        con, node_textcolors=colors, textcolor="yellow", title="t", show=False
    )
    assert [to_hex(text.get_color()) for text in ax.texts] == list(map(to_hex, colors))
    assert to_hex(ax.title.get_color()) == to_hex("yellow")
    with pytest.raises(ValueError, match="one color per node"):
        plot_circle_connectivity(con, node_textcolors=["red"], show=False)

    # only bivariate Connectivity objects are accepted as data
    with pytest.raises(TypeError, match="must be an instance of Connectivity"):
        plot_circle_connectivity(np.zeros((3, 3)))
    multivar = Connectivity(
        np.array([0.5]),
        n_nodes=4,
        names=["a", "b", "c", "d"],
        indices=(np.array([[0, 1]]), np.array([[2, 3]])),
        method="cacoh",
    )
    with pytest.raises(ValueError, match="Multivariate connectivity is not supported"):
        plot_circle_connectivity(multivar)

    pytest.raises(
        ValueError, circular_layout, label_names, node_order, group_boundaries=[-1]
    )
    pytest.raises(
        ValueError, circular_layout, label_names, node_order, group_boundaries=[20, 0]
    )


def _line_colors(ax):
    """Get the colors of the connection lines, in drawing order."""
    return np.array([p.get_edgecolor() for p in ax.patches if isinstance(p, PathPatch)])


def test_plot_circle_connectivity_colormap():
    """Test automatic colormap and color limits of the circle plot."""
    names = ["a", "b", "c"]

    def lower(values):
        return Connectivity(np.array(values), n_nodes=3, names=names, indices="lower")

    # lines are drawn in order of increasing absolute value: 0.25, 0.5, -1
    con = lower([-1, 0.5, 0.25])

    # mixed signs: diverging colormap with limits symmetric around zero, with a dark
    # center on the default black background...
    _, ax = plot_circle_connectivity(con, show=False)
    cmap = mpl.colormaps["berlin"]
    want = cmap(np.array([0.625, 0.75, 0.0]))  # (value + 1) / 2
    np.testing.assert_allclose(_line_colors(ax), want)

    # ...and a light center on a light background
    _, ax = plot_circle_connectivity(con, facecolor="white", show=False)
    want = mpl.colormaps["RdBu_r"](np.array([0.625, 0.75, 0.0]))
    np.testing.assert_allclose(_line_colors(ax), want)

    # symmetric limits also apply to a user-specified colormap...
    _, ax = plot_circle_connectivity(con, colormap="viridis", show=False)
    want = mpl.colormaps["viridis"](np.array([0.625, 0.75, 0.0]))
    np.testing.assert_allclose(_line_colors(ax), want)

    # ...but not when the user gives the limits
    _, ax = plot_circle_connectivity(con, vmin=-1, vmax=0.5, show=False)
    want = cmap(np.array([1.25 / 1.5, 1.0, 0.0]))  # (value + 1) / 1.5
    np.testing.assert_allclose(_line_colors(ax), want)

    # self-connections and the duplicate half of symmetric data are not plotted, so
    # they do not set the limits
    dense = np.array([[5.0, -1, 0.5], [-1, 5.0, 0.25], [0.5, 0.25, 5.0]])
    with_diag = Connectivity(dense.ravel(), n_nodes=3, names=names, indices="all")
    _, ax = plot_circle_connectivity(with_diag, show=False)
    np.testing.assert_allclose(_line_colors(ax), cmap(np.array([0.625, 0.75, 0.0])))

    # An explicit upper-triangle pick survives the mask, but only once.
    _, ax = plot_circle_connectivity(with_diag, picks=[(0, 1), (0, 1)], show=False)
    assert len(_line_colors(ax)) == 1

    # only the n_lines strongest connections are drawn, so weak values of the other
    # sign that are not drawn do not make the data count as two-sided
    weak_neg = lower([0.5, 0.25, -0.1])
    _, ax_auto = plot_circle_connectivity(weak_neg, n_lines=2, show=False)
    _, ax_hot = plot_circle_connectivity(
        weak_neg, n_lines=2, colormap="hot", show=False
    )
    np.testing.assert_array_equal(_line_colors(ax_auto), _line_colors(ax_hot))

    # one-signed data keeps the previous default colormap and limits
    pos = lower([1, 0.5, 0.25])
    _, ax_auto = plot_circle_connectivity(pos, show=False)
    _, ax_hot = plot_circle_connectivity(pos, colormap="hot", show=False)
    np.testing.assert_array_equal(_line_colors(ax_auto), _line_colors(ax_hot))

    # ...unless the requested limits span zero
    _, ax = plot_circle_connectivity(pos, vmin=-1, vmax=1, show=False)
    want = cmap(np.array([0.625, 0.75, 1.0]))  # (value + 1) / 2
    np.testing.assert_allclose(_line_colors(ax), want)

    # the same applies to explicit indices
    explicit = Connectivity(
        np.array([-1, 0.5, 0.25]),
        n_nodes=3,
        names=names,
        indices=([1, 2, 2], [0, 0, 1]),
    )
    _, ax = plot_circle_connectivity(explicit, show=False)
    want = cmap(np.array([0.625, 0.75, 0.0]))
    np.testing.assert_allclose(_line_colors(ax), want)

    # cnorm sets the color scaling (ignoring vmin and vmax), without being modified
    norm = TwoSlopeNorm(vcenter=0.0)
    _, ax = plot_circle_connectivity(con, cnorm=norm, vmin=-5, vmax=5, show=False)
    want = cmap(TwoSlopeNorm(0.0, vmin=-1, vmax=0.5)(np.array([0.25, 0.5, -1])))
    np.testing.assert_allclose(_line_colors(ax), want, atol=0.005)
    assert norm.vmin is None and norm.vmax is None
