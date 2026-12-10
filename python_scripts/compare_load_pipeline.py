"""
Measures transferred pipeline and reference products numerically.
"""

import argparse
from pathlib import Path

from load_models.comparison import pipeline_products, reference_values, saved_product
from load_models.contracts import CompactRunResult
from load_models.numerical_comparison import compare_values, ocean_trends
from load_models.study_records import canonical, mapping, owned_path, read_json, strings
from load_models.workflow_revisions import current_revision


def reference_products(root: Path) -> dict[str, Path]:
    """
    Indexes both native reference products using portable scientific task factors.
    """

    root = current_revision(root)
    tasks = strings(mapping(read_json(root / "study.json"))["requested_task_ids"])

    if len(tasks) != 2:

        raise ValueError("Reference comparison requires the rheology and elastic pair.")
    products: dict[str, Path] = {}

    for task in tasks:

        record = mapping(read_json(owned_path(root, f"tasks/{task}.json")))
        record["product"] = mapping(record["product"])["selector"]
        key = canonical(
            {
                name: record[name]
                for name in ("target_id", "product", "mode", "lia", "frederikse_canonical")
            }
        ).decode()

        if key in products:

            raise ValueError("Duplicate scientific reference case.")
        products[key] = owned_path(root, f"completions/{task}.json")

    return products


def reference_product(completion_path: Path) -> CompactRunResult:
    """
    Verifies transferred native product bytes and attempt evidence without producer paths.
    """

    return saved_product(completion_path)


def compare_results(
    local: dict[str, Path], cluster: dict[str, Path], atol: float, rtol: float
) -> tuple[list[str], list[str]]:
    """
    Measures one verified product pair at a time, including saved-field ocean mean trends.
    """

    if local.keys() != cluster.keys():

        raise ValueError("Local and cluster scientific inventories differ.")
    failures, reports = [], []

    for key, path in local.items():

        first, second = reference_product(path), reference_product(cluster[key])
        reports.append(f"Case {key}")

        for name in ("geometry", "sampling", "payload", "normalization"):

            changed, measured = compare_values(
                getattr(first, name), getattr(second, name), name, atol, rtol
            )
            failures.extend(f"{key}: {item}" for item in changed)
            reports.extend(measured)

        for name in ("mode", "settings"):

            if getattr(first.spec.scientific, name) != getattr(second.spec.scientific, name):

                failures.append(f"{key}: {name} differs")
        changed, measured = compare_values(
            reference_values(first), reference_values(second), "ewh_reference", atol, rtol
        )
        failures.extend(f"{key}: {item}" for item in changed)
        reports.extend(measured)

        if first.reference.convention != second.reference.convention:

            failures.append(f"{key}: convention differs")
        reports.extend(ocean_report(first, second))
    return failures, reports


def ocean_report(first: CompactRunResult, second: CompactRunResult) -> list[str]:
    """
    Shows absolute ocean slopes alongside signed differences for every retained load field.
    """

    left, right = ocean_trends(first), ocean_trends(second)
    return [
        f"ocean_trend.{name} [mm/year, 2003–2022, 300 km buffer]: "
        f"local={float(left[name]):.12g}, cluster={float(right[name]):.12g}, "
        f"delta={float(right[name])-float(left[name]):.9g}"
        for name in left.data_vars
    ]


def main() -> None:
    """
    Reads explicitly selected run roots, leaving both output trees unchanged.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local", type=Path, help="Local full_pipeline_test_* study root.")
    parser.add_argument("cluster", type=Path, help="Transferred full_pipeline_test_* study root.")
    parser.add_argument("--local-reference", type=Path, help="Local reference study root.")
    parser.add_argument("--cluster-reference", type=Path, help="Transferred reference study root.")
    parser.add_argument(
        "--atol", type=float, default=0.0, help="Absolute array tolerance in native units."
    )
    parser.add_argument(
        "--rtol", type=float, default=0.0, help="Relative array tolerance against local values."
    )
    parser.add_argument(
        "--output", type=Path, help="Save the full numerical text report to a new file."
    )
    arguments = parser.parse_args()

    if not 0 <= arguments.atol < float("inf") or not 0 <= arguments.rtol < float("inf"):

        parser.error("Tolerances must be finite and nonnegative.")

    if (arguments.local_reference is None) != (arguments.cluster_reference is None):

        parser.error("Supply both reference roots together.")

    try:

        differences, reports = compare_results(
            pipeline_products(arguments.local),
            pipeline_products(arguments.cluster),
            arguments.atol,
            arguments.rtol,
        )

        if arguments.local_reference is not None:

            changed, measured = compare_results(
                reference_products(arguments.local_reference),
                reference_products(arguments.cluster_reference),
                arguments.atol,
                arguments.rtol,
            )
            differences.extend(changed)
            reports.extend(measured)

        report = "Delta = cluster minus local; numeric metrics use native units.\n" + "\n".join(
            reports
        )
        print(report, flush=True)

        if arguments.output is not None:

            with arguments.output.open("x", encoding="utf-8") as stream:

                stream.write(report + "\n")

    except (OSError, ValueError, KeyError, TypeError) as error:

        parser.exit(2, f"Comparison could not verify complete outputs: {error}\n")

    if differences:

        parser.exit(1, "Scientific differences:\n" + "\n".join(differences) + "\n")
    print("PASS: all configured scientific products agree within the selected tolerances.")

    if arguments.local_reference is not None:

        print("PASS: both native reference products agree within the selected tolerances.")


if __name__ == "__main__":

    main()
