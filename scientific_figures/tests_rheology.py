"""
Checks manuscript rheology rendering without private literature-budget inputs.
"""

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.cm import ScalarMappable

from scientific_figures.load_signals import LoadMapContext, plot_fingerprint_panels
from scientific_figures.maps import continuous_colorbar
from scientific_figures.radial_profiles import plot_asthenosphere_variations
from scientific_figures.rheology import (
    FAMILY_COLORS,
    distribution,
    draw_love_comparison,
    plot_processing_distributions,
)
from scientific_figures.tidal_comparison import draw_tidal_comparison, tidal_k2


def test_half_violin_boxplot_statistics() -> None:
    """
    Keeps the density to the right and includes extreme samples in full-range whiskers.
    """

    figure, axis = plt.subplots()
    values = np.array([0, 1, 2, 3, 4, 5, 100])
    distribution(axis, values, 2, FAMILY_COLORS["Combined"])
    vertices = np.asarray(axis.collections[0].get_paths()[0].vertices)
    assert np.min(vertices[:, 0]) >= 2
    assert np.max(vertices[:, 0]) > 2
    whiskers = np.concatenate([np.asarray(line.get_ydata()) for line in axis.lines[:2]])
    assert np.max(whiskers) == 100
    assert np.min(whiskers) == 0
    np.testing.assert_array_equal(np.asarray(axis.lines[-1].get_ydata()), [3, 3])
    plt.close(figure)


def test_supplementary_processing_layout() -> None:
    """
    Keeps all families vertically aligned and retains outlying stages and explicit reference stars.
    """

    ensemble = xr.Dataset(
        {
            "trend": (("sample", "stage"), np.arange(20).reshape(4, 5) / 10 + 1),
            "family": ("sample", list(FAMILY_COLORS)),
        },
        coords={"stage": ["initial", "pole", "reestimation", "degree_one", "leakage"]},
    )
    figure = plot_processing_distributions(ensemble, "Processing", {"Elastic": np.arange(5) + 2})
    axes = figure.axes
    assert len(axes) == 4
    assert all(axis.get_position().x0 == axes[0].get_position().x0 for axis in axes)
    assert axes[0].get_position().y0 > axes[1].get_position().y0
    assert axes[0].get_ylim()[1] > 6
    assert axes[-1].get_xticklabels()[0].get_text() == "Initial signal"
    assert axes[0].get_legend() is not None
    plt.close(figure)


def test_colorbar_gradient_tracks_orientation() -> None:
    """
    Keeps saturation colors at both ends of horizontal and vertical continuous fills.
    """

    for orientation in ("horizontal", "vertical"):

        figure, axis = plt.subplots()
        colorbar = figure.colorbar(
            ScalarMappable(), ax=axis, orientation=orientation, extend="both"
        )
        continuous_colorbar(colorbar)
        figure.canvas.draw()
        pixels = np.asarray(colorbar.ax.images[0].get_array())
        gradient = pixels[:, 0] if orientation == "vertical" else pixels[0]
        np.testing.assert_allclose(gradient[0], colorbar.cmap(0.0))
        np.testing.assert_allclose(gradient[-1], colorbar.cmap(1.0))
        assert gradient.shape == (2048, 4)
        plt.close(figure)


def test_tidal_model_and_signed_observations() -> None:
    """
    Uses numerical calibration and explicitly supplied signed observational bounds.
    """

    periods = np.geomspace(0.03, 100, 100)
    values = tidal_k2(periods, elastic_k2=0.3, sensitivity=-0.0006)
    assert np.isfinite(values).all() and (np.imag(values) < 0).all()
    observations = np.array(
        [
            [18.6, 0.335, -0.024, 0.030, 0.008],
            [13.66 / 365.25, 0.31, -0.002, 0.004, 0.003],
            [27.55 / 365.25, 0.306, -0.001, 0.006, 0.004],
        ]
    )
    figure, axes = plt.subplots(1, 2)
    draw_tidal_comparison(
        axes, periods, values / 0.3, observations=observations, observation_elastic_k2=0.3
    )
    np.testing.assert_allclose(
        np.asarray(axes[0].containers[0].lines[0].get_ydata(), dtype=float), [0.335 / 0.3]
    )
    np.testing.assert_allclose(
        np.asarray(axes[1].containers[0].lines[0].get_ydata(), dtype=float), [-0.024 / 0.3]
    )
    monthly = axes[1].containers[2].lines[2][0].get_segments()[0][:, 1]
    np.testing.assert_allclose(monthly, [(-0.001 - 0.004) / 0.3, (-0.001 + 0.004) / 0.3])
    plt.close(figure)


def test_fingerprint_shared_absolute_scale_and_separate_difference_bars() -> None:
    """
    Shares ±1 for absolute terms while retaining independently scaled bottom differences.
    """

    field = xr.DataArray(
        np.ones((18, 36)) / 100,
        dims=("lat", "lon"),
        coords={"lat": np.linspace(-85, 85, 18), "lon": np.arange(0, 360, 10)},
        attrs={"units": "mm yr-1"},
    )
    ocean = xr.ones_like(field, dtype=bool)
    panels = [
        (f"{model}: {term}", field / (10 if model == "Anelastic − elastic" else 1))
        for model in ("Elastic", "Anelastic", "Anelastic − elastic")
        for term in ("geoid", "obd")
    ]
    figure = plot_fingerprint_panels(panels, LoadMapContext(ocean, xr.ones_like(field), ocean))

    try:

        assert len(figure.axes) == 9
        assert all(
            axis.collections[0].norm.vmin == -1 and axis.collections[0].norm.vmax == 1
            for axis in figure.axes[:4]
        )
        assert "vertical displacement" in figure.axes[1].get_title(loc="left")
        vertical = figure.axes[6].get_position()
        assert vertical.height > vertical.width
        assert figure.axes[0].get_position().x1 < vertical.x0
        assert vertical.x1 < figure.axes[1].get_position().x0

        for axis, colorbar_axis in zip(figure.axes[4:6], figure.axes[7:9], strict=True):

            assert colorbar_axis.get_position().y1 < axis.get_position().y0
            assert colorbar_axis.get_position().width > colorbar_axis.get_position().height

    finally:

        plt.close(figure)


def test_asthenosphere_legend_duplicates() -> None:
    """
    Retains distinct depth intervals while labeling each weak viscosity only once.
    """

    models = {
        "VM7-1e19": (
            (
                "ASTHENOSPHERE",
                np.array([100, 200]),
                {"eta_pa_s": np.array([1e19, 1e19])},
            ),
        ),
        "other-1e19": (
            (
                "ASTHENOSPHERE",
                np.array([100, 250]),
                {"eta_pa_s": np.array([1e19, 1e19])},
            ),
        ),
        "other-2e19": (
            (
                "ASTHENOSPHERE",
                np.array([100, 250]),
                {"eta_pa_s": np.array([2e19, 2e19])},
            ),
        ),
    }
    figure, axis = plt.subplots()

    try:

        plot_asthenosphere_variations(axis, models)
        unused_handles, labels = axis.get_legend_handles_labels()
        assert len(axis.lines) == 3
        assert len(labels) == len(set(labels)) == 2
        np.testing.assert_array_equal(axis.lines[1].get_ydata(), [100, 250])

    finally:

        plt.close(figure)


def test_supplied_comparison_normalization() -> None:
    """
    Uses supplied complex samples directly while preserving observational normalization.
    """

    periods = np.array([0.03, 1.0, 100.0])
    values = np.array([1.01 - 0.01j, 1.1 - 0.02j, 1.2 - 0.03j])
    figure, axes = plt.subplots(1, 2)
    comparison = xr.Dataset(
        {
            "response": (("sample", "boundary", "component"), (values * 0.25)[:, None, None]),
            "elastic": (("elastic_degree", "boundary", "component"), np.array([[[0.25]]])),
        },
        coords={
            "degree": ("sample", [2, 2, 2]),
            "period_years": ("sample", periods),
            "elastic_degree": [2],
            "boundary": ["potential"],
            "component": ["k"],
        },
    )
    comparison.attrs["tidal_observations"] = [
        [18.6, 0.335, -0.024, 0.03, 0.008],
        [13.66 / 365.25, 0.31, -0.002, 0.004, 0.003],
        [27.55 / 365.25, 0.306, -0.001, 0.006, 0.004],
    ]
    comparison.attrs["observation_elastic_k2"] = 0.3
    draw_love_comparison(axes, comparison)
    np.testing.assert_allclose(axes[0].lines[0].get_ydata(), np.real(values))
    np.testing.assert_allclose(axes[1].lines[0].get_ydata(), np.imag(values))
    np.testing.assert_allclose(axes[0].lines[0].get_xdata(), periods)
    assert axes[0].lines[0].get_label() == r"Tidal rheology ($\alpha = 0.26$)"
    np.testing.assert_allclose(
        np.asarray(axes[0].containers[0].lines[0].get_ydata(), dtype=float), [0.335 / 0.3]
    )
    plt.close(figure)
