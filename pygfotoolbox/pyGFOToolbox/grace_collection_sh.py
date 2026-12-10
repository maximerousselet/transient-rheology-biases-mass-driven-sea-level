from __future__ import annotations

import datetime
import os
from copy import deepcopy
from multiprocessing import get_context
from typing import TYPE_CHECKING, Self

import numpy as np
import pandas as pda
import xarray as xr
from tqdm.autonotebook import tqdm

from .config import _Lover_number_file
from .grace_collection import GRACECollection
from .grace_sh_file import GRACESHFile
from .sh import ewh_sh2ewh_grid, geopotential_sh2ewh_sh
from .utils.utils_fct import worker_multi_args

if TYPE_CHECKING:
    from . import GRACECollectionGrid

here_dir = os.path.dirname(os.path.abspath(__file__))


class GRACECollectionSH(GRACECollection):
    data: pda.DataFrame

    def __init__(self, in_dir: str = "") -> None:
        super().__init__()
        self.lmin: int = 0
        self.lmax: int = 0

        if in_dir:
            self.from_grace_sh_files(in_dir)

    def __str__(self) -> str:
        desc_string_list = super().__str__().split("\n")

        i = 0
        while "Unit" not in desc_string_list[i]:
            i += 1

        desc_string_list.insert(i + 1, "{:>25} : {}".format("lmax", self.lmax))
        desc_string_list.insert(i + 1, "{:>25} : {}".format("lmin", self.lmin))
        desc_string = "\n".join(desc_string_list)

        return desc_string

    def from_grace_sh_files(self, in_dir: str) -> None:
        grace_sh_files, missions = [], []
        for file in os.listdir(in_dir):
            grace_sh_files.append(GRACESHFile(os.path.join(in_dir, file)))

            assert grace_sh_files[-1].is_from_same_dataset(
                grace_sh_files[0]
            ), "All files must be from the same dataset"

            if grace_sh_files[-1].mission not in missions:
                missions.append(grace_sh_files[-1].mission)

        grace_sh_files = list(filter(lambda x: x.middle_month_date.day == 15, grace_sh_files))

        self.type = grace_sh_files[0].type
        self.missions = missions
        self.centers = [grace_sh_files[-1].centre]
        self.releases = ["{} {}".format(grace_sh_files[-1].centre, grace_sh_files[-1].release)]
        self.format = "Spherical Harmonics coefficients"
        self.unit = "Stockes Coefficients [no unit]"
        self.lmax = grace_sh_files[0].lmax

        if len(grace_sh_files) > 1:
            # Spawn avoids forking after numerical libraries have started threads.
            with get_context("spawn").Pool(os.cpu_count()) as pool:
                data = list(
                    tqdm(
                        pool.imap_unordered(GRACESHFile.read_data, grace_sh_files),
                        desc="Reading data for {}".format(self.releases[0]),
                        total=len(grace_sh_files),
                        smoothing=0,
                    )
                )

            self.data = pda.concat(data).sort_index()
            self.update()

            date_min = self.date[0]
            date_max = self.date[-1]

            for year in range(date_min.year, date_max.year + 1):
                for month in range(1, 13):
                    date = datetime.date(year, month, 15)
                    if date not in self.date and date >= date_min and date <= date_max:
                        self.missing_date.append(date)

    def merge(self, other) -> None:
        assert self.type == other.type, "Both collections must have the same type"
        assert self.format == other.format, "Both collections must have the same format"
        assert self.centers == other.centers, "Both collections must have the same center"
        assert self.unit == other.unit, "Both collections must have the same unit"
        assert self.lmin == other.lmin, "Both collections must have the same lmin"
        assert self.lmax == other.lmax, "Both collections must have the same lmax"

        self.missions.extend(other.missions)
        self.releases.extend(other.releases)
        self.data = pda.concat([self.data, other.data]).sort_index()
        self.update()

    def update(self) -> None:
        if "date" in self.data.index.names:
            self.date = self.data.index.get_level_values("date").unique().tolist()
        self.missions = list(sorted(list(set(self.missions))))
        self.releases = list(sorted(list(set(self.releases))))
        self.lmin = self.data.index.get_level_values("degree").min()
        if self.data.index.names != ["date", "degree", "order"] or self.data.index.names != [
            "degree",
            "order",
        ]:
            if "date" in self.data.index.names:
                self.data = self.data.reset_index().set_index(["date", "degree", "order"])
            else:
                self.data = self.data.reset_index().set_index(["degree", "order"])
        self.data = self.data.sort_index()
        super().update()

    def remove_mean(self):
        self.data = self.data - self.data.groupby(["degree", "order"]).mean()
        self.processing += ["Remove temporal mean"]
        self.update()

    def __to_sh_ewh(
        self, inplace: bool = False, love_number_file: str = _Lover_number_file
    ) -> Self:
        self_data = self.copy()
        self_data.data = geopotential_sh2ewh_sh(self_data.data, love_number_file=love_number_file)

        self_data.unit = "Equivalent Water Height [cm]"
        self_data.processing += ["Converted to EWH"]
        self_data.update()
        if inplace:
            self = self_data.copy()
            self.update()
        return self_data

    @classmethod
    def read_xyz(cls, filename: str) -> Self:
        self = super().read_xyz(filename)

        with open(filename, "r") as f:
            lines = f.readlines()
            i = 0
            while lines[i].startswith("#") and i < len(lines):
                i += 1

        self.data = (
            pda.read_csv(filename, sep=",", header=i, index_col=[0, 1, 2])
            .sort_index()
            .reset_index()
        )
        self.data["date"] = list(
            map(lambda x: datetime.datetime.strptime(x, "%Y-%m-%d").date(), self.data.date.values)
        )
        self.data = self.data.set_index(["date", "degree", "order"]).sort_index()
        self.update()
        return self

    def to_grid(
        self,
        interval: float = 1,
        lat_max: float = 89.5,
        lat_min: float = -89.5,
        lon_max: float = 179.5,
        lon_min: float = -179.5,
        love_number_file: str = _Lover_number_file,
        inplace: bool = False,
    ) -> GRACECollectionGrid:
        from pyGFOToolbox import GRACECollectionGrid

        self_ewh = self.__to_sh_ewh(love_number_file=love_number_file, inplace=False)

        queue = []
        for date in self_ewh.data.index.get_level_values("date").unique().to_list():
            queue.append(
                [
                    ewh_sh2ewh_grid,
                    (self_ewh[date].data, interval, lat_max, lat_min, lon_max, lon_min),
                ]
            )
        grid_list = []
        # Spawn avoids inheriting numerical-library thread locks in child processes.
        with get_context("spawn").Pool(os.cpu_count()) as pool:
            grid_list = list(
                tqdm(
                    pool.imap(worker_multi_args, queue, chunksize=5),
                    desc=f"Converting {', '.join(self_ewh.releases):} to EWH Grid...",
                    total=len(queue),
                    smoothing=0,
                )
            )

        self_grid = GRACECollectionGrid()

        self_grid.name = deepcopy(self_ewh.name)
        self_grid.missions = deepcopy(self_ewh.missions)
        self_grid.type = deepcopy(self_ewh.type)
        self_grid.centers = deepcopy(self_ewh.centers)
        self_grid.releases = deepcopy(self_ewh.releases)
        self_grid.processing = deepcopy(self_ewh.processing)

        self_grid.unit = "Equivalent Water Height [cm]"
        self_grid.format = "Grid"
        self_grid.processing += ["Converted to Grid"]
        self_grid.data = xr.DataArray(
            np.array(grid_list),
            dims=["date", "lat", "lon"],
            coords={
                "date": self_ewh.date,
                "lat": grid_list[0].lat.values,
                "lon": grid_list[0].lon.values,
            },
        )
        self_grid.update()

        if inplace:
            self.unit = self_grid.unit
            self.format = self_grid.format
            self.processing = self_grid.processing
            self.__class__ = GRACECollectionGrid
            self.data = self_grid.data  # type: ignore
            self.update()
        return self_grid

    def to_xyz(self, filename: str, header: str = "") -> None:
        self.data.to_csv(filename, sep=",", header=True, index=True)

        super().to_xyz(filename, header)
