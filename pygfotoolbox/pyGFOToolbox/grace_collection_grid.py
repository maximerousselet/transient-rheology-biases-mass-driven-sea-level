from __future__ import annotations

import datetime
import os
from copy import deepcopy
from math import ceil

import matplotlib as mpl
import numpy as np
import pandas as pda
import xarray as xr
from pathos.multiprocessing import ProcessingPool as Pool_pathos
from tqdm.autonotebook import tqdm
from typing_extensions import Self

from .analysis import model_poly1_n_2sins
from .grace_collection import GRACECollection
from .plot import plot_grid_time_series, plot_map
from .utils import date_datetime2decimal_year, large_cmap


class GRACECollectionGrid(GRACECollection):
    data: xr.DataArray

    def __init__(self) -> None:
        super().__init__()

    def __str__(self) -> str:
        return super().__str__()

    def update(self) -> None:
        if min(self.data.lon.values) == 0 and max(self.data.lon.values) == 360:

            idx_0_180 = self.data.lon <= 180
            data_0_180 = self.data[:, :, idx_0_180].rename("EWH")

            idx__180_0 = (self.data.lon >= 180) & (self.data.lon < 360)
            data__180_0 = (
                self.data[:, :, idx__180_0]
                .assign_coords(lon=(self.data[:, :, idx__180_0].lon - 360))
                .rename("EWH")
            )

            self.data = xr.merge([data__180_0, data_0_180]).EWH

        self.date = self.data.date.values.tolist()
        if not isinstance(self.date, list):
            self.date = [self.date]
            self.data.drop("date")
            self.data = self.data.sortby("lat", ascending=False).sortby("lon", ascending=True)
        else:
            self.data = self.data.sortby(["date", "lon"], ascending=True).sortby(
                "lat", ascending=False
            )
        self.date = list(sorted(list(set(self.date))))
        super().update()

    def plot_map(
        self,
        mtype: str,
        show: bool = False,
        filename: str | None = None,
        region: list[int] = [-180, 180, -90, 90],
        cmap: mpl.colormaps | str = large_cmap,
        vmin: int | None = None,
        vmax: int | None = None,
        engine: str = "cartopy",
    ) -> None:
        plot_map(
            self,
            mtype=mtype,
            show=show,
            filename=filename,
            region=region,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            engine=engine,
        )

    def plot_ts(
        self,
        *grace_collection_grid_list: GRACECollectionGrid,
        lon: int,
        lat: int,
        show: bool = False,
        filename: str | None = None,
    ) -> None:
        plot_grid_time_series(
            self, *grace_collection_grid_list, lon=lon, lat=lat, show=show, filename=filename
        )

    def model(self) -> xr.Dataset:
        decimal_years = np.vectorize(date_datetime2decimal_year)(self.data.date.values)

        lons, lats = [], []
        for lon in self.data.lon.values:
            for lat in self.data.lat.values:
                lons.append(lon)
                lats.append(lat)

        with Pool_pathos(os.cpu_count()) as p:
            results = list(
                tqdm(
                    p.uimap(
                        self.__pool_model,
                        lons,
                        lats,
                        [decimal_years] * len(lons),
                        chunksize=ceil(len(lons) / os.cpu_count()),
                    ),
                    desc="Computing model for each point",
                    total=len(lons),
                    smoothing=0,
                )
            )

        return (
            pda.DataFrame(results)
            .set_index(["lat", "lon"])
            .sort_index()
            .to_xarray()
            .sortby("lat", ascending=False)
            .sortby("lon", ascending=True)
        )

    def __pool_model(self, lon: float, lat: float, decimal_years: np.ndarray) -> dict:
        model, _ = model_poly1_n_2sins(self.data.sel(lat=lat, lon=lon).values, decimal_years)
        model["lon"] = lon
        model["lat"] = lat
        return model

    def remove_mean(self) -> None:
        self.data = self.data - self.data.mean(dim="date")
        self.processing.append("Remove temporal mean")
        self.update()

    def to_xyz(self, filename: str, header: str = "") -> None:
        self.data.to_dataframe(name="EWH").to_csv(filename, sep=";", header=True, index=True)
        super().to_xyz(filename, header)

    @classmethod
    def read_xyz(cls, filename: str) -> Self:
        self = super().read_xyz(filename)

        with open(filename, "r") as f:
            lines = f.readlines()
            i = 0
            while lines[i].startswith("#") and i < len(lines):
                i += 1

        self.data = pda.read_csv(filename, sep=",", header=i, index_col=[0, 1, 2]).to_xarray().EWH
        self.data["date"] = list(
            map(lambda x: datetime.datetime.strptime(x, "%Y-%m-%d").date(), self.data.date.values)
        )
        self.update()
        return self


def grace_grid2mean(grace_collection_grid_list: list[GRACECollectionGrid]) -> GRACECollectionGrid:

    grace_grid_mean = grace_collection_grid_list[0].copy()
    temp_processing = {", ".join(grace_grid_mean.releases): grace_grid_mean.processing}
    temp_data = [grace_grid_mean.data]

    for grace_collection_grid in grace_collection_grid_list[1:]:
        assert (
            grace_collection_grid_list[0].missions == grace_collection_grid.missions
        ), "Missions of the datasets must be the same"
        assert (
            grace_collection_grid_list[0].type == grace_collection_grid.type
        ), "Type of the datasets must be the same (GSM, GAA, GAC, ...)"
        assert (
            grace_collection_grid_list[0].format == grace_collection_grid.format
        ), "Format of the datasets must be the same (Grid, SH, ...)"
        assert (
            grace_collection_grid_list[0].unit == grace_collection_grid.unit
        ), "Unit of the datasets must be the same"

    for grace_collection_grid in grace_collection_grid_list[1:]:
        grace_grid_mean.centers += deepcopy(grace_collection_grid.centers)
        grace_grid_mean.releases += deepcopy(grace_collection_grid.releases)
        grace_grid_mean.missing_date += deepcopy(grace_collection_grid.missing_date)
        grace_grid_mean.interpolated_date = np.hstack(
            [grace_grid_mean.interpolated_date, grace_collection_grid.interpolated_date]
        )

        if len(tuple(grace_grid_mean.outliers_date.sizes.values())) != 0:
            grace_grid_mean.outliers_date = xr.merge(
                [grace_grid_mean.outliers_date, deepcopy(grace_collection_grid.outliers_date)]
            )

        temp_processing[", ".join(grace_collection_grid.releases)] = deepcopy(
            grace_collection_grid.processing
        )
        temp_data.append(deepcopy(grace_collection_grid.data))

    grace_grid_mean.centers = list(set(grace_grid_mean.centers))
    grace_grid_mean.releases = list(set(grace_grid_mean.releases))
    grace_grid_mean.processing = [temp_processing, "Average datasets"]
    grace_grid_mean.missing_date = list(set(grace_grid_mean.missing_date))
    grace_grid_mean.interpolated_date = list(set(grace_grid_mean.interpolated_date))
    grace_grid_mean.data = xr.concat(temp_data, dim="name").mean(dim="name")
    grace_grid_mean.update()

    return grace_grid_mean
