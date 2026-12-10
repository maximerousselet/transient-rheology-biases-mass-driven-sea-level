"""
Compares processed GRACE arrays numerically and retains legacy manifest creation.
"""

import argparse
import json
from pathlib import Path
from uuid import uuid4

from grace_product_hashes import (
    ProductInput,
    build_manifest,
    numerical_comparison,
    numerical_products,
    registered_products,
    study_evidence,
    study_products,
)
from symbolic_base_models import output_directory


def main(arguments: list[str] | None = None) -> None:
    """
    Reads products without reprocessing and writes a fresh manifest or compares existing manifests.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    verbs = parser.add_subparsers(dest="command", required=True)
    create = verbs.add_parser("hash")
    create.add_argument(
        "--mission-root", type=Path, default=output_directory("pygfotoolbox") / "GRACE(-FO)"
    )
    selection = create.add_mutually_exclusive_group()
    selection.add_argument(
        "--study",
        type=Path,
        help="Hash exactly the original GRACE inputs recorded by this load study.",
    )
    selection.add_argument(
        "--file",
        type=Path,
        action="append",
        help="Select explicit NetCDF products; repeat for several files.",
    )
    create.add_argument(
        "--output", type=Path, help="New manifest path; existing files are preserved."
    )
    create.add_argument("--grace-stage", choices=("ddk5", "both"), default="both")
    add_comparison_options(verbs.add_parser("compare"))
    args = parser.parse_args(arguments)

    execute(parser, args)


def add_comparison_options(compare: argparse.ArgumentParser) -> None:
    """
    Adds numerical comparison selections and explicit tolerances.
    """

    compare.add_argument("first", type=Path)
    compare.add_argument("second", type=Path)
    compare.add_argument(
        "--strict-bytes", action="store_true", help="Retired; use numerical tolerances instead."
    )
    compare.add_argument(
        "--local-root", type=Path, help="Find manifest products under this local root."
    )
    compare.add_argument(
        "--cluster-root", type=Path, help="Find manifest products under this backup root."
    )
    compare.add_argument("--atol", type=float, default=0.0)
    compare.add_argument("--rtol", type=float, default=0.0)


def execute(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """
    Executes the selected read-only comparison or legacy manifest writer.
    """

    try:

        if args.command == "compare":

            if not 0 <= args.atol < float("inf") or not 0 <= args.rtol < float("inf"):

                raise ValueError("Tolerances must be finite and nonnegative.")
            left = numerical_products(args.first, args.local_root)
            right = numerical_products(args.second, args.cluster_root)
            differences, reports = numerical_comparison(left, right, args.atol, args.rtol)
            print("Differences = second minus first; metrics use each variable's native units.")
            print("\n".join(reports), flush=True)

            if args.strict_bytes:

                raise ValueError(
                    "--strict-bytes is retired; numerical comparison reads actual arrays."
                )

            if differences:

                parser.exit(1, "Outside tolerance:\n" + "\n".join(differences) + "\n")
            print("PASS: decoded arrays agree within the selected numerical tolerances.")
            return
        products = (
            study_products(args.study)
            if args.study is not None
            else (
                [ProductInput(path) for path in args.file]
                if args.file
                else registered_products(
                    args.mission_root, "ddk5" if args.grace_stage == "ddk5" else None
                )
            )
        )
        manifest = build_manifest(products)

        if args.study is not None:

            manifest["study"] = study_evidence(args.study)
        destination = args.output or args.mission_root / "hash_manifests" / f"{uuid4().hex}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)

        with destination.open("x", encoding="utf-8") as stream:

            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write("\n")
        print(destination.resolve())
        records = manifest["products"]
        assert isinstance(records, dict)

        if any(
            isinstance(record, dict) and record.get("matches_recorded_input") is False
            for record in records.values()
        ):

            parser.exit(
                1,
                "Manifest written, but a product differs from its "
                "recorded study/registration hash.\n",
            )

    except (OSError, ValueError, KeyError, TypeError) as error:

        parser.exit(2, f"GRACE fingerprinting failed: {error}\n")


if __name__ == "__main__":

    main()
