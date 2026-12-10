"""
Loads explicitly selected, byte-verified historical and prepared contemporary inputs.
"""

import csv
import json
from io import StringIO
from pathlib import Path

import numpy as np
import xarray as xr

from .contracts import HistoryPolicy, InputProvenance, RunSpec
from .history_uncertainty import ensemble_history_bounds
from .verification import file_digest

__all__ = [
    "bundled_sources",
    "bundled_ensemble",
    "read_conservative_history",
    "verify_source",
    "read_history",
    "read_pole",
    "load_inputs",
    "validate_prepared_inputs",
    "decode_binary_flags",
]


def bundled_sources() -> tuple[InputProvenance, ...]:
    """
    Returns installed source identities without depending on the working directory.
    """

    directory = Path(__file__).resolve().parent / "data"
    records = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    result = []

    for record in records:

        citation = (
            "IERS EOP C01 IAU2000, bundled snapshot; IERS Conventions (2010), 2018 update"
            if record["role"] == "pole_c01"
            else "Frederikse et al. (2020), The causes of sea-level rise since 1900; source README"
        )
        result.append(
            InputProvenance(
                path=directory / record["file"],
                sha256=record["sha256"],
                size_bytes=record["size_bytes"],
                role=record["role"],
                citation=citation,
                transformations=("Original bytes verified against the source input manifest.",),
            )
        )

    return tuple(result)


def verify_source(source: InputProvenance) -> None:
    """
    Rejects missing or changed input bytes before parsing.
    """

    if source.path.stat().st_size != source.size_bytes or file_digest(source.path) != source.sha256:

        raise ValueError(f"Input size or SHA256 mismatch: {source.path}.")


def read_conservative_history(source: InputProvenance) -> xr.Dataset:
    """
    Returns crossed marginal level envelopes from the original sum and steric columns.
    """

    verify_source(source)

    with source.path.open(encoding="utf-8", newline="") as stream:

        reader = csv.DictReader(stream)
        rows = list(reader)

    return conservative_history_rows(rows)


def conservative_history_rows(rows: list[dict[str, str]]) -> xr.Dataset:
    """
    Derives the unchanged crossed marginal envelopes from already-consumed CSV rows.
    """

    years = np.array([float(row[""]) for row in rows], dtype=np.float64)
    components = {
        (component, case): np.array(
            [float(row[f"{component} [{case}]"].replace(",", ".")) for row in rows],
            dtype=np.float64,
        )
        for component in ("Sum of contributors", "Steric")
        for case in ("lower", "mean", "upper")
    }
    series = {
        "lower": components["Sum of contributors", "lower"] - components["Steric", "upper"],
        "mean": components["Sum of contributors", "mean"] - components["Steric", "mean"],
        "upper": components["Sum of contributors", "upper"] - components["Steric", "lower"],
    }

    if years.size != 119 or not np.array_equal(years, np.arange(1900, 2019)):

        raise ValueError("Frederikse Global source must contain annual years 1900 through 2018.")

    if not all(np.isfinite(values).all() for values in series.values()):

        raise ValueError("Historical source contains nonfinite values.")

    offset = float(series["mean"][-17:].mean())
    return xr.Dataset(
        {
            "history_mm": (
                ("case", "year"),
                np.stack([series[case] - offset for case in ("lower", "mean", "upper")]),
                {"units": "mm"},
            )
        },
        coords={"case": ["lower", "mean", "upper"], "year": years},
        attrs={
            "history_method": "conservative",
            "reference_period": "2002–2018",
            "common_offset_subtracted_mm": offset,
            "uncertainty_scope": "crossed marginal level envelopes; no stated coverage",
        },
    )


def bundled_ensemble() -> InputProvenance:
    """
    Returns the pinned portable joint ensemble used by the default statistical history methods.
    """

    return next(source for source in bundled_sources() if source.role == "frederikse_ensemble")


def read_history(
    source: InputProvenance,
    policy: HistoryPolicy,
    ensemble_source: InputProvenance | None = None,
) -> xr.Dataset:
    """
    Selects one pointwise history scenario, then shifts that load path to zero in 1900.
    """

    if policy.history_case not in ("mean", "lower", "upper"):

        raise ValueError("History case must be mean, lower or upper.")

    verify_source(source)

    if policy.history_method == "conservative":

        histories = read_conservative_history(source)

    elif policy.history_method in ("percentile", "sigma", "minmax"):

        if ensemble_source is None:

            original = next(item for item in bundled_sources() if item.role == "frederikse_csv")

            if source.sha256 != original.sha256:

                raise ValueError(
                    "A different historical CSV requires its explicitly paired ensemble."
                )

            ensemble_source = bundled_ensemble()

        verify_source(ensemble_source)

        with xr.open_dataset(ensemble_source.path) as dataset:

            histories = ensemble_history_bounds(dataset[["Barystatic"]], policy.history_method)

        histories.attrs["history_ensemble_sha256"] = ensemble_source.sha256

    else:

        raise ValueError(
            "Unknown or legacy history uncertainty method; create an explicit current policy."
        )

    return selected_history(histories, source, policy)


def selected_history(
    histories: xr.Dataset, source: InputProvenance, policy: HistoryPolicy
) -> xr.Dataset:
    """
    Applies one selected history path's original 1900 baseline to in-memory bounds.
    """

    selected = histories.history_mm.sel(case=policy.history_case, drop=True)
    offset = float(selected.values[0])
    history = (selected - offset).assign_attrs(
        units="mm",
        case=policy.history_case,
        load_path_offset_mm=offset,
        history_method=policy.history_method,
    )
    return xr.Dataset(
        {"history_mm": history},
        attrs={
            **histories.attrs,
            "history_source_sha256": source.sha256,
            "load_baseline": (
                "selected path shifted to zero in 1900; labels refer to paper-reference levels"
            ),
        },
    )


def read_pole(source: InputProvenance) -> xr.Dataset:
    """
    Retains C01 arcseconds and errors; secular-pole subtraction belongs to preparation.
    """

    verify_source(source)

    return pole_from_text(source.path.read_text(encoding="utf-8"), source)


def pole_from_text(content: str, source: InputProvenance) -> xr.Dataset:
    """
    Decodes retained C01 text with the same units, columns and epoch requirements.
    """

    header = content.splitlines()[0] if content else ""

    if 'x(")' not in header or 'y(")' not in header:

        raise ValueError("C01 header must declare x and y in arcseconds.")

    values = np.loadtxt(StringIO(content), comments="#", dtype=np.float64)

    if values.ndim != 2 or values.shape[1] != 11 or not np.isfinite(values).all():

        raise ValueError("Expected finite eleven-column C01 input.")

    if not np.all(np.diff(values[:, 0]) > 0) or values[0, 0] != 1900:

        raise ValueError("C01 epochs must increase uniquely from 1900.")

    return xr.Dataset(
        {
            name: ("pole_epoch", values[:, column], {"units": "arcsec"})
            for name, column in (
                ("pole_x_arcsec", 1),
                ("pole_x_error_arcsec", 2),
                ("pole_y_arcsec", 3),
                ("pole_y_error_arcsec", 4),
            )
        },
        coords={"pole_epoch": values[:, 0]},
        attrs={
            "pole_source_sha256": source.sha256,
            "pole_epoch_units": "365.25-day years",
        },
    )


def load_inputs(spec: RunSpec) -> tuple[xr.Dataset, tuple[InputProvenance, ...]]:
    """
    Loads frozen sources; prepared NetCDFs retain their labelled native and quadrature grids.
    """

    sources = {source.role: source for source in spec.inputs.sources}

    if len(sources) != len(spec.inputs.sources):

        raise ValueError("Input source roles must be unique.")

    if any(
        value.strip().lower() in ("", "unknown", "unspecified", "none")
        for value in (
            spec.inputs.pole_correction_provenance,
            spec.inputs.ocean_pole_correction_provenance,
        )
    ):

        raise ValueError("Input solid-Earth and ocean pole correction provenance is required.")

    for role in ("frederikse_csv", "pole_c01", "contemporary", "spatial_masks"):

        if role not in sources:

            raise ValueError(f"Missing frozen input role: {role}.")

    for source in spec.inputs.sources:

        verify_source(source)

    if (
        spec.settings.history.history_method in ("percentile", "sigma", "minmax")
        and "frederikse_ensemble" not in sources
    ):

        raise ValueError("Statistical histories require a pinned frederikse_ensemble input.")

    parts = [
        read_history(
            sources["frederikse_csv"], spec.settings.history, sources.get("frederikse_ensemble")
        ),
        read_pole(sources["pole_c01"]),
    ]

    for role in ("contemporary", "spatial_masks"):

        with xr.open_dataset(sources[role].path) as dataset:

            loaded = dataset.load()

            if role == "contemporary":

                names = {
                    name: target
                    for name, target in (
                        ("time", "observation"),
                        ("ewh", "contemporary_ewh"),
                    )
                    if name in loaded
                }
                loaded = loaded.rename(names)

            for name in (
                ("interpolated",) if role == "contemporary" else ("ocean", "ocean_buffered")
            ):

                if name in loaded:

                    loaded[name] = decode_binary_flags(loaded[name])

            parts.append(loaded)

    result = xr.merge(parts, join="exact", compat="identical", combine_attrs="drop_conflicts")

    if "contemporary_ewh" not in result or "interpolated" not in result:

        raise ValueError("Prepared contemporary input requires EWH and interpolation flags.")

    validate_prepared_inputs(result)
    return result, spec.inputs.sources


def validate_prepared_inputs(inputs: xr.Dataset) -> None:
    """
    Rejects ambiguous native/quadrature grids and invalid source flags without resampling.
    """

    if inputs.contemporary_ewh.attrs.get("units") != "mm":

        raise ValueError("Prepared contemporary EWH must declare mm.")

    if (
        inputs.contemporary_ewh.dims != ("observation", "lat", "lon")
        or not np.isfinite(inputs.contemporary_ewh.values).all()
    ):

        raise ValueError("Contemporary EWH requires observation, lat, lon dimensions.")

    if inputs.interpolated.dims != ("observation",) or inputs.interpolated.dtype != np.dtype(bool):

        raise ValueError("Prepared interpolation flags must be Boolean on observation dates.")

    for name in ("ocean", "cell_area_m2"):

        if name not in inputs or inputs[name].dims not in (
            ("lat", "lon"),
            ("quad_lat", "quad_lon"),
        ):

            raise ValueError("Prepared masks require labelled ocean and cell_area_m2 on one grid.")

    if inputs.ocean.dims != inputs.cell_area_m2.dims or inputs.ocean.dtype != np.dtype(bool):

        raise ValueError("Ocean mask must be Boolean on the quadrature cell-area grid.")

    if (
        inputs.cell_area_m2.attrs.get("units") != "m2"
        or not np.isfinite(inputs.cell_area_m2.values).all()
        or np.any(inputs.cell_area_m2.values <= 0)
    ):

        raise ValueError("Quadrature cell areas require finite positive m2.")


def decode_binary_flags(values: xr.DataArray) -> xr.DataArray:
    """
    Decodes explicit serialized zero/one flags while rejecting ambiguous numeric values.
    """

    if values.dtype == np.dtype(bool):

        return values

    if values.dtype.kind not in "iu" or not np.isin(values.values, [0, 1]).all():

        raise ValueError("Serialized flags must be Boolean or integer zero/one values.")

    return values.astype(bool)
