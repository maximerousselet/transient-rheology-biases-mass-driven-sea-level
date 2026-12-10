from __future__ import annotations

import os
from typing import TYPE_CHECKING, overload

import pandas as pda

from ...config import _LE_filter_dir, input_cache_dir as cache_dir

if TYPE_CHECKING:
    from pyGFOToolbox import GRACECollectionSH

here_dir = os.path.dirname(os.path.abspath(__file__))
LE_filter_dir = _LE_filter_dir


def read_le_filter(le_ddk_filter_level: int) -> pda.DataFrame:
    le_ddk_filter_level_available = os.listdir(LE_filter_dir)
    filename = f"coefficients_LE_FILTER_DDK{le_ddk_filter_level:1d}.csv"

    cached_filter = os.path.join(cache_dir, filename)
    if os.path.isfile(cached_filter):
        return pda.read_csv(cached_filter, index_col=[0, 1, 2])

    if filename in le_ddk_filter_level_available:
        return pda.read_csv(os.path.join(LE_filter_dir, filename), index_col=[0, 1, 2])
    else:
        raise ValueError(
            "Asked LE filter is not available. Current available LE filters are: {}".format(
                le_ddk_filter_level_available
            )
        )


@overload
def apply_le_filter(
    grace_collection_sh: GRACECollectionSH, le_ddk_filter_level: int
) -> GRACECollectionSH: ...
@overload
def apply_le_filter(
    grace_collection_sh: list[GRACECollectionSH], le_ddk_filter_level: int
) -> list[GRACECollectionSH]: ...
def apply_le_filter(
    grace_collection_sh: GRACECollectionSH | list[GRACECollectionSH], le_ddk_filter_level: int = 7
) -> GRACECollectionSH | list[GRACECollectionSH]:

    if isinstance(grace_collection_sh, list):
        return [
            apply_le_filter(grace_collection, le_ddk_filter_level=le_ddk_filter_level)
            for grace_collection in grace_collection_sh
        ]

    else:
        grace_collection_sh_filtered = grace_collection_sh.copy()

        grace_collection_sh_filtered.data = _core_apply_le_filter(
            grace_collection_sh_filtered.data, le_ddk_filter_level
        )

        grace_collection_sh_filtered.processing += [f"LE (DDK{le_ddk_filter_level:1d}) filtered"]
        grace_collection_sh_filtered.update()

        return grace_collection_sh_filtered


def _core_apply_le_filter(grace_sh: pda.DataFrame, le_ddk_filter_level: int) -> pda.DataFrame:

    deg_min = grace_sh.index.get_level_values("degree").min()
    deg_max = grace_sh.index.get_level_values("degree").max()

    coefficient = read_le_filter(le_ddk_filter_level).loc["GRACE"].loc[deg_min:deg_max, :]

    return grace_sh / coefficient
