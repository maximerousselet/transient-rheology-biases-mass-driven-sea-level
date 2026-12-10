from __future__ import annotations

import os
import pickle
from copy import deepcopy
from multiprocessing import Pool as Pool_multi
from typing import TYPE_CHECKING, overload

import numpy as np
import pandas as pda
from pathos.multiprocessing import ProcessingPool as Pool_pathos
from tqdm.autonotebook import tqdm

from pyGFOToolbox.config import _apply_ddk_filter_dir
from pyGFOToolbox.utils.utils_fct import worker_multi_args

if TYPE_CHECKING:
    from pyGFOToolbox import GRACECollectionSH

here_dir = os.path.dirname(os.path.abspath(__file__))
apply_ddk_filter_dir = _apply_ddk_filter_dir


def read_ddk_filter(ddk_filter_level: int) -> np.ndarray:
    if ddk_filter_level >= 1 and ddk_filter_level <= 8:
        return pickle.load(
            open(os.path.join(apply_ddk_filter_dir, f"DDK{ddk_filter_level:1d}.ddk"), "rb")
        )
    else:
        raise ValueError("The DDK filter level must be between 1 and 8")


@overload
def apply_ddk_filter(
    grace_collection_sh: GRACECollectionSH, ddk_filter_level: int
) -> GRACECollectionSH: ...
@overload
def apply_ddk_filter(
    grace_collection_sh: list[GRACECollectionSH], ddk_filter_level: int
) -> list[GRACECollectionSH]: ...
def apply_ddk_filter(
    grace_collection_sh: GRACECollectionSH | list[GRACECollectionSH], ddk_filter_level: int
) -> GRACECollectionSH | list[GRACECollectionSH]:

    if isinstance(grace_collection_sh, list):
        return [
            apply_ddk_filter(grace_collection, ddk_filter_level=ddk_filter_level)
            for grace_collection in grace_collection_sh
        ]

    else:
        grace_collection_sh_filtered = grace_collection_sh.copy()
        dates = grace_collection_sh_filtered.data.index.get_level_values("date").unique()

        queue = []
        for date in dates:
            queue.append(
                (
                    _pool_apply_ddk_filter,
                    [grace_collection_sh_filtered.data.loc[date:date, :, :], ddk_filter_level],
                )
            )

        with Pool_multi(os.cpu_count()) as pool:
            results = list(
                tqdm(
                    pool.imap_unordered(worker_multi_args, queue),
                    total=len(queue),
                    smoothing=0,
                    desc=f"Applying DDK{ddk_filter_level:1d} filter on {', '.join(grace_collection_sh_filtered.releases):}...",
                )
            )

        grace_collection_sh_filtered.data = pda.concat(
            results, names=["date", "degree", "order"]
        ).sort_index()
        grace_collection_sh_filtered.processing += [f"DDK{ddk_filter_level:1d} filtered"]
        return grace_collection_sh_filtered


def _pool_apply_ddk_filter(grace_monthly_sh: pda.DataFrame, ddk_filter_level: int) -> pda.DataFrame:

    W = read_ddk_filter(ddk_filter_level)

    l = grace_monthly_sh.index.get_level_values("degree")
    m = grace_monthly_sh.index.get_level_values("order")

    deg_max = int(np.max(l))
    xlm = np.zeros((2, deg_max + 1, deg_max + 1))
    for i in range(len(l)):
        xlm[0, l[i], m[i]] = grace_monthly_sh.C.values[i]
        xlm[1, l[i], m[i]] = grace_monthly_sh.S.values[i]

    xlm[0, 2 : deg_max + 1, 0] = np.dot(
        W[0, 0].T[: deg_max - 1, : deg_max - 1], xlm[0, 2 : deg_max + 1, 0]
    )
    xlm[0, 2 : deg_max + 1, 1] = np.dot(
        W[0, 1].T[: deg_max - 1, : deg_max - 1], xlm[0, 2 : deg_max + 1, 1]
    )
    xlm[1, 2 : deg_max + 1, 1] = np.dot(
        W[1, 1].T[: deg_max - 1, : deg_max - 1], xlm[1, 2 : deg_max + 1, 1]
    )
    for i in range(2, deg_max + 1):
        xlm[0, i : deg_max + 1, i] = np.dot(
            W[0, i].T[: deg_max + 1 - i, : deg_max + 1 - i], xlm[0, i : deg_max + 1, i]
        )
        xlm[1, i : deg_max + 1, i] = np.dot(
            W[1, i].T[: deg_max + 1 - i, : deg_max + 1 - i], xlm[1, i : deg_max + 1, i]
        )

    data = []
    if "date" in grace_monthly_sh.index.names:
        date = grace_monthly_sh.index.get_level_values("date").unique().to_list()
        assert len(date) == 1, "The input DataFrame must contain only one date"
        date = date[0]

        for i in range(len(l)):
            data.append([date, l[i], m[i], xlm[0, l[i], m[i]], xlm[1, l[i], m[i]]])
        return (
            pda.DataFrame(data, columns=["date", "degree", "order", "C", "S"])
            .set_index(["date", "degree", "order"])
            .sort_index()
        )

    else:
        for i in range(len(l)):
            data.append([l[i], m[i], xlm[0, l[i], m[i]], xlm[1, l[i], m[i]]])
        return (
            pda.DataFrame(data, columns=["degree", "order", "C", "S"])
            .set_index(["degree", "order"])
            .sort_index()
        )
