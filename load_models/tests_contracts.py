"""
Checks shared harmonic boundaries and analytic fixtures without reading scientific inputs.
"""

import hashlib
import json
from dataclasses import replace
from math import factorial
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from load_models.compact import (
    validate_compact,
    validate_history_batch,
    validate_response_batch,
    validate_spectral_batch,
)
from load_models.contracts import (
    BatchPolicy,
    CompactPayload,
    CompactReference,
    CompactRunResult,
    CompactRunSpec,
    CompactStage,
    EwhReference,
    HarmonicConvention,
    HistoryBatch,
    HistoryPolicy,
    InputProvenance,
    ModelSelection,
    NormalizationReport,
    NormalizationStep,
    ReconstructionSettings,
    ResponseBatch,
    ResponseSource,
    RunInputs,
    RunSpec,
    SpatialPolicy,
    SpectralBatch,
    TimePolicy,
    validate_harmonics,
)
from load_models.packing import batch_slices, mode_indices, pack_block, unpack_block
from load_models.product_codec import decode, encode
from load_models.spectral import (
    FourierGeometry,
    OwnedSpectrum,
    SamplingPlan,
    forward_block,
    historical_trend,
    inverse_block,
    sample_block,
)
from load_models.study_collection import producer_recipe_digest, verify_task_identity
from load_models.study_records import Json, digest


def harmonic_fixture() -> xr.DataArray:
    """
    Builds a labelled, triangular degree-two payload shared by stage contract tests.
    """

    values = np.zeros((9, 2, 3, 3), dtype=np.complex128)
    values[1, 0, 1, 0] = 2 - 1j
    values[-1, 0, 1, 0] = 2 + 1j

    return xr.DataArray(
        values,
        dims=("frequency", "cs", "degree", "order"),
        coords={
            "frequency": np.fft.fftfreq(9),
            "cs": ["C", "S"],
            "degree": np.arange(3),
            "order": np.arange(3),
        },
        attrs={"units": "mm"},
    )


def test_harmonic_payload() -> None:
    """
    Accepts finite triangular harmonics without changing their coefficients or conventions.
    """

    coefficients = harmonic_fixture()
    original = coefficients.copy(deep=True)
    validate_harmonics(coefficients, "frequency")
    xr.testing.assert_identical(coefficients, original)
    time_values = coefficients.copy(data=np.real(np.fft.ifft(coefficients.values, axis=0)))
    validate_harmonics(time_values.rename(frequency="time"), "time")
    assert HarmonicConvention(reference_frame="ALNA isomorphic").mass_convention == "preserve"
    assert HarmonicConvention("ALNA isomorphic", mass_convention="zero").mass_convention == "zero"


@pytest.mark.parametrize("invalid_case", ["triangle", "sine_zero", "nan", "precision", "units"])
def test_reject_invalid_coefficients(invalid_case: str) -> None:
    """
    Fails invalid harmonic values before they can enter a scientific solve.
    """

    coefficients = harmonic_fixture()

    if invalid_case == "triangle":

        coefficients.values[0, 0, 0, 2] = 1

    elif invalid_case == "sine_zero":

        coefficients.values[0, 1, 1, 0] = 1

    elif invalid_case == "nan":

        coefficients.values[0, 0, 1, 1] = np.nan

    elif invalid_case == "precision":

        coefficients = coefficients.astype(np.complex64)

    else:

        coefficients.attrs["units"] = "cm"

    with pytest.raises(ValueError):

        validate_harmonics(coefficients, "frequency")


@pytest.mark.parametrize("invalid_case", ["dimensions", "coordinate", "degree", "cs"])
def test_reject_invalid_coordinates(invalid_case: str) -> None:
    """
    Rejects ambiguous axis order, missing labels, and unsupported coordinate encodings.
    """

    coefficients = harmonic_fixture()

    if invalid_case == "dimensions":

        coefficients = coefficients.transpose("cs", "frequency", "degree", "order")

    elif invalid_case == "coordinate":

        coefficients = coefficients.drop_vars("order")

    elif invalid_case == "degree":

        coefficients = coefficients.assign_coords(degree=[1, 2, 3])

    else:

        coefficients = coefficients.assign_coords(cs=["S", "C"])

    with pytest.raises(ValueError):

        validate_harmonics(coefficients, "frequency")


def test_phase_fixture() -> None:
    """
    Distinguishes a lagging response from its conjugate with an analytic odd-length signal.
    """

    fixture_path = Path(__file__).parent / "fixtures" / "contracts_v1.json"
    phase = json.loads(fixture_path.read_text(encoding="utf-8"))["phase"]
    count = phase["sample_count"]
    bin_number = phase["positive_bin"]
    angle = 2 * np.pi * bin_number * np.arange(count) / count
    spectrum = np.fft.fft(np.cos(angle))
    response = np.zeros(count, dtype=np.complex128)
    response[bin_number] = complex(phase["response_real"], phase["response_imag"])
    response[-bin_number] = response[bin_number].conjugate()
    result = np.fft.ifft(spectrum * response)
    expected = phase["expected_cosine"] * np.cos(angle) + phase["expected_sine"] * np.sin(angle)
    np.testing.assert_allclose(result.real, expected, atol=2e-15)
    np.testing.assert_allclose(result.imag, 0, atol=2e-15)
    assert np.max(np.abs(np.fft.ifft(spectrum * response.conjugate()).real - expected)) > 0.9


def test_complex_degree_one_fixture() -> None:
    """
    Independently recovers four complex unknowns with square-root area weights.
    """

    fixture_path = Path(__file__).parent / "fixtures" / "contracts_v1.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))["degree_one"]
    latitudes, longitudes = np.meshgrid(
        np.deg2rad(fixture["latitude_degrees"]),
        np.deg2rad(fixture["longitude_degrees"]),
        indexing="ij",
    )
    basis = np.stack(
        [
            np.sqrt(3) * np.sin(latitudes),
            np.sqrt(3) * np.cos(latitudes) * np.cos(longitudes),
            np.sqrt(3) * np.cos(latitudes) * np.sin(longitudes),
            np.ones_like(latitudes),
        ],
        axis=-1,
    ).reshape(-1, 4)
    factor = 1 - fixture["density_ratio"] * (
        1
        + complex(fixture["k1_real"], fixture["k1_imag"])
        - complex(fixture["h1_real"], fixture["h1_imag"])
    )
    matrix = basis.astype(np.complex128)
    matrix[:, :3] *= factor
    weights = np.sqrt(np.cos(latitudes.ravel()))
    prescribed = np.array(fixture["solution_real"]) + 1j * np.array(fixture["solution_imag"])
    weighted_matrix = weights[:, None] * matrix
    observation = weights * (matrix @ prescribed)
    solution, _, rank, singular = np.linalg.lstsq(weighted_matrix, observation, rcond=None)
    assert rank == 4
    assert singular[0] / singular[-1] < 2
    np.testing.assert_allclose(solution, prescribed, atol=1e-14)


def test_twenty_degree_coordinate_rank() -> None:
    """
    Rejects the nominal degree-nine limit using the actual cell-centre design matrix.
    """

    latitude, longitude = np.meshgrid(
        np.deg2rad(np.arange(80, -90, -20)),
        np.deg2rad(np.arange(-170, 180, 20)),
        indexing="ij",
    )
    argument = np.sin(latitude)

    for limit, expected_rank in [(8, 81), (9, 98)]:

        columns = []

        for degree in range(limit + 1):

            for order in range(degree + 1):

                normalization = np.sqrt(
                    (2 * degree + 1)
                    * (2 if order else 1)
                    * factorial(degree - order)
                    / factorial(degree + order)
                )
                derivative = np.polynomial.legendre.Legendre.basis(degree).deriv(order)(argument)
                polynomial = normalization * np.cos(latitude) ** order * derivative
                columns.append((polynomial * np.cos(order * longitude)).ravel())

                if order:

                    columns.append((polynomial * np.sin(order * longitude)).ravel())

        matrix = np.stack(columns, axis=1)
        assert np.linalg.matrix_rank(matrix) == expected_rank

        if limit == 8:

            assert np.linalg.cond(matrix) < 3


def test_frame_invariance_and_normalization_fixture() -> None:
    """
    Preserves the sea-level factor under translation and checks the denominator update sign.
    """

    height = -0.3 - 0.02j
    potential = 0.1 - 0.03j
    translated_height = height - potential
    np.testing.assert_allclose(1 - translated_height, 1 + potential - height, atol=1e-15)
    fixture_path = Path(__file__).parent / "fixtures" / "contracts_v1.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))["normalization"]
    denominator = fixture["initial_denominator"]
    processed = fixture["processed_numerator"] / denominator
    denominator *= processed / fixture["target_mm_per_year"]
    assert denominator == fixture["expected_next_denominator"]
    expected_trend = fixture["expected_next_trend_mm_per_year"]
    assert fixture["processed_numerator"] / denominator == expected_trend


def compact_spec_fixture(directory: Path) -> RunSpec:
    """
    Constructs scientific settings with real hashed synthetic source bytes.
    """

    source_path = directory / "compact-source.txt"
    source_path.write_text("synthetic compact foundation\n", encoding="utf-8")
    source = InputProvenance(
        source_path.resolve(),
        hashlib.sha256(source_path.read_bytes()).hexdigest(),
        source_path.stat().st_size,
        "synthetic",
        "analytic foundation",
        (),
    )
    response = ResponseSource(source, source, "explicit synthetic elastic", True)
    selection = ModelSelection(response, response, "synthetic")
    reference = EwhReference(
        xr.DataArray(np.zeros(3, np.float32), dims="degree", coords={"degree": np.arange(3)}),
        6371000.0,
        5514.0,
        1000.0,
        source,
        "synthetic",
    )
    scientific = RunSpec(
        "compact-fixture",
        "monthly",
        RunInputs((source,), selection, reference, reference, "synthetic pole", "retained"),
        HarmonicConvention("synthetic"),
        ReconstructionSettings(
            HistoryPolicy("mean", None, None, 0.0),
            TimePolicy(2629800.0),
            SpatialPolicy(2, (-60.0, 0.0, 60.0), (-120.0, 0.0, 120.0), 0.01),
        ),
    )
    return scientific


def compact_payload_fixture(dates: np.ndarray, geometry: FourierGeometry) -> CompactPayload:
    """
    Supplies independent compact physical fields, original observations and small diagnostics.
    """

    names = ("history", "pole_tide", "reestimation", "degree_one", "leakage")
    data = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    fields = xr.Dataset(
        {
            name: (("date", "packed_row", "packed_col"), data.copy(), {"units": "mm"})
            for name in (*names, "geoid", "obd")
        },
        coords={"date": dates, "packed_row": np.arange(3), "packed_col": np.arange(3)},
    )
    fields["residual"] = (
        ("date", "point"),
        np.zeros((3, 2), np.float32),
        {"units": "mm"},
    )
    fields = fields.assign_coords(point=[0, 1])
    observations = xr.Dataset(
        {
            "original": fields.history.copy(deep=True),
            "interpolated": ("date", np.array([False, True, False])),
        }
    )
    masks = xr.Dataset(
        {
            "ocean": (("lat", "lon"), [[True, True]]),
            "degree_one": (("lat", "lon"), [[True, True]]),
            "leakage": (("lat", "lon"), [[True, True]]),
            "area": (("lat", "lon"), [[1.0, 1.0]], {"units": "m2"}),
        },
        coords={"lat": [0.0], "lon": [-90.0, 90.0]},
        attrs={"trial": 1, "threshold_mm_per_year": 12.0},
    )
    mask_hash = hashlib.sha256(np.array([True, True]).tobytes()).hexdigest()
    masks.attrs["sha256"] = mask_hash

    for name, producing_stage in (("degree_one", "reestimation"), ("leakage", "degree_one")):

        masks[name].attrs = {
            "sha256": mask_hash,
            "trial": 1,
            "threshold_mm_per_year": 12.0,
            "producing_stage": producing_stage,
        }
    diagnostics = xr.Dataset(
        {
            "rank": ("positive_frequency", np.full(4, 4, np.int32)),
            "condition": ("positive_frequency", np.ones(4, np.float32)),
        },
        coords={"positive_frequency": geometry.frequencies[1:]},
    )
    stages = tuple(CompactStage(name, name, ("ocean",), ("rank", "condition")) for name in names)
    return CompactPayload(
        stages,
        fields,
        observations,
        masks,
        diagnostics,
        xr.Dataset(
            {
                "join_offsets": fields.history.isel(date=0, drop=True).copy(deep=True),
                "contemporary_trend": fields.history.isel(date=0, drop=True).assign_attrs(
                    units="mm/year"
                ),
            }
        ),
    )


def compact_fixture(directory: Path) -> CompactRunResult:
    """
    Constructs the shared executable v2 result without importing numerical pipeline tests.
    """

    scientific = compact_spec_fixture(directory)
    geometry = FourierGeometry(9, 2629800.0, 0.0, "2003-01-01", 4, 2, (0.0, 7889400.0))
    dates = np.array(["2003-01-01", "2003-02-01", "2003-03-01"], dtype="datetime64[s]")
    elapsed = (dates - dates[0]) / np.timedelta64(1, "s") / geometry.time_step_seconds
    left = np.floor(elapsed).astype(np.int64)
    sampling = SamplingPlan(dates, left, elapsed - left)
    payload = compact_payload_fixture(dates, geometry)
    mask_hash = str(payload.masks.attrs["sha256"])
    report = NormalizationReport(
        1.0,
        (NormalizationStep(1, 1.0, 1.0, 0.0, mask_hash, mask_hash),),
        True,
        "converged",
    )
    return CompactRunResult(
        CompactRunSpec(scientific),
        geometry,
        sampling,
        BatchPolicy(2, 2, 2),
        CompactReference(
            scientific.convention,
            scientific.inputs.selected_ewh_reference,
            scientific.inputs.sources,
        ),
        payload,
        report,
    )


@pytest.mark.parametrize("limit", [0, 1, 2, 7])
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_packed_roundtrip(limit: int, dtype: type) -> None:
    """
    Covers every valid C/S mode, including both sectorials, across bounded partitions.
    """

    modes = (limit + 1) ** 2
    packed = np.arange(5 * modes, dtype=np.float32).reshape(5, modes).astype(dtype)

    if dtype == np.complex64:

        packed += np.complex64(2j) * packed

    lookup = mode_indices(limit)
    assert len({tuple(row) for row in lookup}) == modes

    for width in (1, 2, 5):

        restored = []

        for block in batch_slices(5, width):

            rectangular = unpack_block(packed[block], limit, width)
            assert rectangular.dtype == dtype
            restored.append(pack_block(rectangular, width))

        np.testing.assert_array_equal(np.concatenate(restored), packed)

    if limit:

        assert (0, limit, limit) in [tuple(row) for row in lookup]
        assert (1, limit, limit) in [tuple(row) for row in lookup]

    with pytest.raises(ValueError, match="bounded"):

        unpack_block(packed, limit, 4)


@pytest.mark.parametrize("count", [9, 15])
def test_positive_fft_phase_dc_and_batches(count: int) -> None:
    """
    Preserves odd N, nonzero DC, phase sign, separate C/S components and borrowed sources.
    """

    geometry = FourierGeometry(count, 2.0, -8.0, "1900-01-01", (count - 1) // 2, 2, (-6.0, 0.0))
    angle = 2 * np.pi * np.arange(count) / count
    values = np.stack([2 + np.cos(angle), np.sin(angle), np.cos(2 * angle)], axis=1).astype(
        np.float32
    )
    original = values.copy()

    for width in (1, 2, 3):

        recovered = []

        for block in batch_slices(3, width):

            spectrum = forward_block(values[:, block], geometry, width)
            assert spectrum.dtype == np.complex64
            assert spectrum.shape[0] == count // 2 + 1
            restored = inverse_block(spectrum, geometry, width)
            assert restored.shape[0] == count
            assert restored.dtype == np.float32
            recovered.append(restored)

        np.testing.assert_allclose(
            np.concatenate(recovered, axis=1),
            values,
            atol=8 * float(np.spacing(np.float32(1))),
        )

    spectrum = forward_block(values[:, :1], geometry, 1)
    spectrum[0] = 0
    spectrum[1:] *= np.complex64(0.5 - 0.25j)
    expected = 0.5 * np.cos(angle) + 0.25 * np.sin(angle)
    np.testing.assert_allclose(inverse_block(spectrum, geometry, 1)[:, 0], expected, atol=1e-6)
    np.testing.assert_array_equal(values, original)
    spectrum[0] = 1j

    with pytest.raises(ValueError, match="real DC"):

        inverse_block(spectrum, geometry, 1)

    with pytest.raises(ValueError, match="batch"):

        forward_block(values, geometry, 2)


def test_compact_fixture_boundary_and_codec(tmp_path: Path) -> None:
    """
    Round-trips standalone v2 contracts without numerical consumers or changes to v1 readers.
    """

    result = compact_fixture(tmp_path)
    validate_compact(result)
    arrays: dict[str, np.ndarray] = {}

    def store(array: np.ndarray) -> str:
        """
        Copies small fixture arrays to an in-memory codec boundary.
        """

        key = str(len(arrays))
        arrays[key] = array.copy()
        return key

    restored = decode(encode(result, store), arrays.__getitem__)
    assert isinstance(restored, CompactRunResult)
    validate_compact(restored)
    xr.testing.assert_identical(restored.payload.fields, result.payload.fields)
    np.testing.assert_array_equal(restored.sampling.dates, result.sampling.dates)
    assert sum(array.nbytes for array in arrays.values()) > result.payload.fields.nbytes


def test_sampling_trends_ownership_and_invalid_bounds(tmp_path: Path) -> None:
    """
    Checks date interpolation, historical scalar reduction and explicit workspace retirement.
    """

    result = compact_fixture(tmp_path)
    geometry = result.geometry
    values = np.repeat(np.arange(9, dtype=np.float32)[:, None], 2, axis=1)
    sampled = sample_block(values, result.sampling, geometry)
    expected = result.sampling.left_index + result.sampling.right_weight
    np.testing.assert_allclose(sampled[:, 0], expected, atol=1e-6)
    np.testing.assert_allclose(historical_trend(values, np.arange(9, dtype=float)), [1.0, 1.0])
    owner = OwnedSpectrum.allocate(geometry, 2)
    borrowed = owner.values
    transferred = owner.take()
    assert transferred is borrowed and owner.values is None

    with pytest.raises(ValueError, match="transferred"):

        owner.take()

    batch = SpectralBatch(0, 2, 0, 2, np.zeros((2, 2), np.complex64))
    validate_spectral_batch(batch, geometry, 9)

    with pytest.raises(ValueError, match="batch"):

        validate_spectral_batch(replace(batch, mode_stop=3), geometry, 9)

    with pytest.raises(ValueError, match="sampling"):

        replace(result.sampling, right_weight=np.ones(3) * 2).validate(geometry)

    with pytest.raises(ValueError, match="schema"):

        validate_compact(replace(result, spec=replace(result.spec, schema_version=1)))


def history_batch_fixture(geometry: FourierGeometry, start: int, stop: int) -> HistoryBatch:
    """
    Supplies owned analytic history data and scalar slopes for arbitrary packed-mode partitions.
    """

    values = (
        np.arange(geometry.sample_count)[:, None] * np.arange(start + 1, stop + 1)[None, :]
    ).astype(np.float32)
    return HistoryBatch(start, stop, values, np.arange(start + 1, stop + 1, dtype=np.float64))


def response_batch_fixture(selection: ModelSelection, frequencies: np.ndarray) -> ResponseBatch:
    """
    Supplies complex frequency-dependent h/l/k responses distinct from the elastic reference.
    """

    values = np.empty((len(frequencies), 2, 3, 3), np.complex64)
    values[:] = np.arange(18).reshape(2, 3, 3) * np.float32(0.01)
    values.imag = np.arange(1, len(frequencies) + 1)[:, None, None, None] * np.float32(-0.001)
    labelled = xr.DataArray(
        values,
        dims=("frequency", "degree", "boundary", "component"),
        coords={
            "frequency": frequencies,
            "degree": [1, 2],
            "boundary": ["load", "shear", "potential"],
            "component": ["h", "l", "k"],
        },
    )
    return ResponseBatch(
        labelled,
        labelled.isel(frequency=0, drop=True).copy(data=values[0].real.astype(np.complex64)),
        xr.Dataset(),
        replace(selection, response=replace(selection.response, elastic=False)),
    )


def test_history_and_response_boundary_fixtures(tmp_path: Path) -> None:
    """
    Exercises executable downstream batch contracts and rejects dtype, bounds and DC confusion.
    """

    result = compact_fixture(tmp_path)
    history = history_batch_fixture(result.geometry, 2, 4)
    validate_history_batch(history, result.geometry, 9)
    response = response_batch_fixture(
        result.spec.scientific.inputs.response, result.geometry.frequencies[1:]
    )
    validate_response_batch(response, result.geometry.frequencies[1:])

    with pytest.raises(ValueError, match="history"):

        validate_history_batch(
            replace(history, values=history.values.astype(np.float64)), result.geometry, 9
        )

    with pytest.raises(ValueError, match="positive"):

        validate_response_batch(response, result.geometry.frequencies)

    with pytest.raises(ValueError, match="complex64"):

        validate_response_batch(
            replace(response, values=response.values.astype(np.complex128)),
            result.geometry.frequencies[1:],
        )


@pytest.mark.parametrize(
    "damage", ["mask", "dates", "precision", "diagnostics", "normalization", "reference"]
)
def test_compact_rejects_invalid_boundary(tmp_path: Path, damage: str) -> None:
    """
    Rejects incomplete publication metadata and malformed compact scientific payloads.
    """

    result = compact_fixture(tmp_path)

    if damage == "mask":

        result.payload.masks.degree_one.attrs.pop("producing_stage")

    elif damage == "dates":

        result = replace(
            result, sampling=replace(result.sampling, left_index=np.zeros(3, np.int64))
        )

    elif damage == "precision":

        result.payload.fields["geoid"] = result.payload.fields.geoid.astype(np.float64)

    elif damage == "diagnostics":

        result.payload.diagnostics["rank"][:] = 3

    elif damage == "normalization":

        step = replace(
            result.normalization.steps[-1],
            processed_trend_mm_per_year=1.1,
            residual_mm_per_year=0.1,
        )
        result = replace(result, normalization=replace(result.normalization, steps=(step,)))

    else:

        stages = (
            replace(result.payload.stages[0], mask_names=("missing",)),
            *result.payload.stages[1:],
        )
        result = replace(result, payload=replace(result.payload, stages=stages))

    with pytest.raises(ValueError):

        validate_compact(result)


@pytest.mark.parametrize("threshold", [0.0, -1.0, np.nan, np.inf])
def test_selection_threshold_hyperparameter(threshold: float) -> None:
    """
    Rejects invalid fixed selection hyperparameters at the shared policy boundary.
    """

    with pytest.raises(ValueError, match="finite and positive"):

        SpatialPolicy(2, (0.0,), (0.0,), 0.01, threshold)


@pytest.mark.parametrize("group", ("model", "components", "integration"))
def test_producer_recipe_reference_time_default(group: str) -> None:
    """
    Matches ALNA's omitted/false flag identity while preserving an enabled reference-time flag.
    """

    recipe = {
        "rheologies": [{"parameters": [], "model": {"use_adimensionalization_tau_0": False}}],
        "elastic_references": [],
        "integration": {"use_adimensionalization_tau_0": False},
    }
    omitted = {
        "rheologies": [{"parameters": [], "model": {}}],
        "elastic_references": [],
        "integration": {},
    }
    original = json.dumps(recipe)
    assert producer_recipe_digest(recipe) == digest(omitted)
    assert json.dumps(recipe) == original
    enabled = json.loads(original)
    enabled["rheologies"][0]["model"]["use_adimensionalization_tau_0"] = True
    assert producer_recipe_digest(enabled) != digest(omitted)

    task: dict[str, Json] = {
        "schema": "alna.study.identity/v1",
        "kind": "reference",
        "profiles": {},
        "model": {},
        "components": {},
        "parameters": [],
        "integration": {},
        "periods_years": {},
    }
    expected_id = "alna-" + digest(task)
    task[group] = {"use_adimensionalization_tau_0": False}
    verify_task_identity(task, expected_id)
    task[group] = {"use_adimensionalization_tau_0": True}

    with pytest.raises(ValueError, match="scientific task identity mismatch"):

        verify_task_identity(task, expected_id)
