"""
Compares actual local and transferred GRACE products, including buffered-ocean mean trends.
"""

import argparse

from hash_grace_products import add_comparison_options, execute


def main() -> None:
    """
    Compares explicit products or manifest-selected files without creating hashes.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    add_comparison_options(parser)
    arguments = parser.parse_args()
    arguments.command = "compare"
    execute(parser, arguments)


if __name__ == "__main__":

    main()
