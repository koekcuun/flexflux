#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec  2 14:02:06 2024

@author: cuunkoek
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

import preprocessing as sf_prepro

# %%


def generate_latlons(coords_section, res):
    """Generate latitude and longitude indices for a transect between two geographical
    points.
    """
    lon_diff = np.abs(coords_section[1] - coords_section[3])
    lat_diff = np.abs(coords_section[0] - coords_section[2])
    if lon_diff >= lat_diff:
        # transect primarily along the longitude axis
        # generate a range of longitudes with a step size of the resolution, match the
        # latitudes
        lon = np.linspace(coords_section[1], coords_section[3], int(lon_diff / res) + 1)
        lat = np.linspace(coords_section[0], coords_section[2], len(lon))
    else:
        # transect primarily along the latitude axis
        # generate a range of latitudes with a step size of the resolution, match the
        # longitudes
        lat = np.linspace(coords_section[0], coords_section[2], int(lat_diff / res) + 1)
        lon = np.linspace(coords_section[1], coords_section[3], len(lat))
    return lat, lon


def def_latlons(strait, coords, res=0.1):
    """Run generate_indices() on latlon coordinates, either from a predefined strait
    or from coordinates provided by the user.
    """
    # use a resolution of 0.1 always to not miss any cells
    lat_list = []
    lon_list = []
    for coords_section in coords:
        lats_temp, lons_temp = generate_latlons(coords_section, res)
        lat_list.append(lats_temp)
        lon_list.append(lons_temp)
    lat = np.concatenate(lat_list)
    lon = np.concatenate(lon_list)
    return lat, lon


def distance(lat1, lon1, lat2, lon2):
    """
    Distance calculation as used in
    great_circle_calculator.great_circle_calculator.distance_between_points

    Parameters
    ----------
    lat1, lon1 : float
        reference lat and lon
    lat2. lon2 : float / array
        lat(s) and lon(s) to which the distance should be calculated

    Returns
    -------
    dist : float / array
        distance in kilometers

    """
    R = 6371
    lat1r = np.radians(lat1)
    lon1r = np.radians(lon1)
    lat2r = np.radians(lat2)
    lon2r = np.radians(lon2)
    d_lat, d_lon = lat2r - lat1r, lon2r - lon1r
    a = np.sin(d_lat / 2) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(d_lon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    dist = R * c
    return dist


def select_first_point(lat_start, lon_start, dataset):
    """
    Selection of the nearest gridpoint within a selection window of 1 degree
    around a point on a line.

    """

    # selection window
    delta = 1

    # filter the dataset based on the selection window
    filtered = dataset.where(
        (dataset.lat > (lat_start - delta))
        & (dataset.lat < (lat_start + delta))
        & (dataset.lon > (lon_start - delta))
        & (dataset.lon < (lon_start + delta)),
        drop=True,
    )

    # use the distance function to calculate distances
    dist = distance(lat_start, lon_start, filtered.lat, filtered.lon)

    if np.all(np.isnan(dist)):
        print("selection window doesn’t contain any valid points")
        return None, None

    min_dist = dist.where(dist == np.nanmin(dist), drop=True)

    # if two cells have the minimum distance, select the first
    return min_dist.x[0].item(), min_dist.y[0].item()


def select_next_points(Tdataset, x_1, y_1, lat_2, lon_2):
    """
    Selection of the grid cell that is closest to the next point on a reference
    line.

    """

    # select adjoining points/gridboxes
    cell_1 = Tdataset.sel(x=x_1, y=y_1)
    lat_1 = cell_1.lat.values
    lon_1 = cell_1.lon.values

    # check for the grid boundaries
    if y_1 + 1 >= len(Tdataset.y) - 1:
        above = cell_1
    else:
        above = Tdataset.isel(x=x_1, y=y_1 + 1)
    lat_above = above.lat.values
    lon_above = above.lon.values

    if y_1 == 0:
        below = cell_1
    else:
        below = Tdataset.isel(x=x_1, y=y_1 - 1)
    lat_below = below.lat.values
    lon_below = below.lon.values

    if x_1 == 0:
        left = cell_1
    else:
        left = Tdataset.isel(x=x_1 - 1, y=y_1)
    lat_left = left.lat.values
    lon_left = left.lon.values

    if x_1 + 1 >= len(Tdataset.x) - 1:
        right = cell_1
    else:
        right = Tdataset.isel(x=x_1 + 1, y=y_1)
    lat_right = right.lat.values
    lon_right = right.lon.values

    # calculate distance:
    distances = {
        "mid": distance(lat_2, lon_2, lat_1, lon_1),
        "above": distance(lat_2, lon_2, lat_above, lon_above),
        "below": distance(lat_2, lon_2, lat_below, lon_below),
        "left": distance(lat_2, lon_2, lat_left, lon_left),
        "right": distance(lat_2, lon_2, lat_right, lon_right),
    }

    movement_map = {
        "mid": (x_1, y_1),
        "above": (x_1, y_1 + 1),
        "below": (x_1, y_1 - 1),
        "left": (x_1 - 1, y_1),
        "right": (x_1 + 1, y_1),
    }

    return movement_map[min(distances, key=distances.get)]


def reformat_coords(user_coords):
    """Convert coordinates from user-provided format to the format needed by functions
    here internally.

    Parameters
    ----------
    user_coords : list
        Coordinates of waypoints along the transect as
            [[lat0, lon0], [lat1, lon1], [lat2, lon2] ...]

    Returns
    -------
    list
        Coordinates as required by internal functions:
            [[lat0, lon0, lat1, lon1], [lat1, lon1, lat2, lon2], ...]
    """
    coords = []
    for i in range(len(user_coords) - 1):
        coords.append([*user_coords[i], *user_coords[i + 1]])
    return coords


def get_uv_indices(Tdataset, strait, coords, res=0.1):
    # u_transport, v_transport,
    """
    Run the functions check_res(), def_indices(), select_first_point(),
    select_next_points()

    """

    # get the resolution and the latitudes and longitudes
    lat, lon = def_latlons(strait, coords, res=res)

    # create a new empty dataset to store the indices in
    indices = pd.DataFrame(columns=["x", "y"], index=range(len(lon)))

    # select the first and the next x and y indices of the cells crossed by the
    # transect
    for i in range(len(lon)):
        if i == 0:
            x_1, y_1 = select_first_point(coords[0][0], coords[0][1], Tdataset)
            indices.loc[i] = [x_1, y_1]
        else:
            x_2, y_2 = select_next_points(Tdataset, x_1, y_1, lat[i], lon[i])

            # to provide circle:
            if x_2 == len(Tdataset.x) - 1:
                print("circle")
                x_2 = 0
            elif y_2 == len(Tdataset.y) - 1 and y_1 == len(Tdataset.y) - 1:
                warnings.warn(
                    "Attention: Strait crossing the northern boundary -"
                    + " make sure correct indices are chosen!"
                )
                y_2 = len(Tdataset.y) - 1
                x_2 = len(Tdataset.x) - 1 - indices[i - 1, 0]
            indices.loc[i] = [x_2, y_2]
            x_1 = x_2
            y_1 = y_2

    # remove duplicates:
    indices = indices.drop_duplicates().copy()
    # if first and last point of indices are the same:
    if indices.head(1).values.all() == indices.tail(1).values.all():
        indices = indices.drop(indices.tail(1).index).copy()
    assert indices.shape[0] > 1, (
        "Transect contains only a single grid cell, so flow direction is undefined"
        + " - try making it longer."
    )
    # allocting if a u point or a v point are taken:
    indices["lat"] = np.nan
    indices["lon"] = np.nan
    indices["u_v"] = ""
    indices["dir_u"] = np.nan
    indices["dir_v"] = np.nan
    indices["dist_x"] = np.nan
    indices["dist_y"] = np.nan
    indices = indices.reset_index(drop=True)

    for i in range(len(indices)):
        x1 = indices.x.loc[i]
        y1 = indices.y.loc[i]
        lat1 = Tdataset.sel(x=x1, y=y1).lat.item()
        lon1 = Tdataset.sel(x=x1, y=y1).lon.item()
        # For the first point in the transect only
        if i == 0:
            x2 = indices.x.loc[i + 1]
            y2 = indices.y.loc[i + 1]
            lat2 = Tdataset.sel(x=x2, y=y2).lat.item()
            lon2 = Tdataset.sel(x=x2, y=y2).lon.item()
            # second cell below or above first cell
            if x2 == x1:
                # transect is over y-axis | so use x-velocity -> (uo)
                u_v = "u"
                dist_x = 0
                dist_y = distance(lat1, lon1, lat2, lon2)
                # ^ for the first cell, we don't have a previous cell, so we assume
                #   distance to the next cell centre corresponds to the edge length
                if y2 > y1:
                    # increase in y, so transect direction is upwards, so to get uo
                    # to the right of the transect: uo
                    dir_u = 1
                    dir_v = 0
                elif y2 < y1:
                    # decrease in y, so transect direction is downwards, uo is directed
                    # to the right of the transect: -uo
                    dir_u = -1
                    dir_v = 0
            # second cell left or right from first cell
            elif y2 == y1:
                # transect is over x-axis - so use y-velocity ^ (vo)
                u_v = "v"
                dist_x = distance(lat1, lon1, lat2, lon2)
                dist_y = 0
                # ^ for the first cell, we don't have a previous cell, so we assume
                #   distance to the next cell centre corresponds to the edge length
                if x2 > x1:
                    # increase in x, so transect is towards the right, vo is directed
                    # to the right of the transect (downwards): -vo
                    dir_u = 0
                    dir_v = -1
                elif x2 < x1:
                    # decrease in x, so transect is towards the right, so to get vo
                    # to the right (upwards) of the transect: vo
                    dir_u = 0
                    dir_v = 1
        # For the final point in the transect only
        elif i == len(indices) - 1:
            x0 = indices.x.loc[i - 1]
            y0 = indices.y.loc[i - 1]
            lat0 = Tdataset.sel(x=x0, y=y0).lat.item()
            lon0 = Tdataset.sel(x=x0, y=y0).lon.item()
            # penultimate cell below or above final cell
            if x0 == x1:
                # transect is over y-axis | so use x-velocity -> (uo)
                u_v = "u"
                dist_x = 0
                dist_y = distance(lat0, lon0, lat1, lon1)
                if y1 > y0:
                    # increase in y, so transect direction is upwards, so to get uo
                    # to the right of the transect: uo
                    dir_u = 1
                    dir_v = 0
                elif y1 < y0:
                    # decrease in y, so transect direction is downwards, uo is directed
                    # to the right of the transect: -uo
                    dir_u = -1
                    dir_v = 0
            # penultimate cell left or right from final cell
            elif y1 == y0:
                # transect is over x-axis - so use y-velocity ^ (vo)
                u_v = "v"
                dist_x = distance(lat0, lon0, lat1, lon1)
                dist_y = 0
                if x1 > x0:
                    # increase in x, so transect is towards the right, vo is directed
                    # to the right of the transect (downwards): -vo
                    dir_u = 0
                    dir_v = -1
                elif x1 < x0:
                    # decrease in x, so transect is towards the right, so to get vo
                    # to the right (upwards) of the transect: vo
                    dir_u = 0
                    dir_v = 1
        # For all other points in the transect after the first one
        else:
            x0 = indices.x.loc[i - 1]
            y0 = indices.y.loc[i - 1]
            x2 = indices.x.loc[i + 1]
            y2 = indices.y.loc[i + 1]
            lat0 = Tdataset.sel(x=x0, y=y0).lat.item()
            lon0 = Tdataset.sel(x=x0, y=y0).lon.item()
            lat2 = Tdataset.sel(x=x2, y=y2).lat.item()
            lon2 = Tdataset.sel(x=x2, y=y2).lon.item()
            if (x0 == x1) & (y1 == y2):  # up/down then left/right
                dist_x = distance(lat1, lon1, lat2, lon2)
                dist_y = distance(lat0, lon0, lat1, lon1)
                if (y0 < y1) & (x1 < x2):  # up then right
                    u_v = ""
                    dir_u = 0
                    dir_v = 0
                elif (y0 < y1) & (x1 > x2):  # up then left
                    u_v = "uv"
                    dir_u = 1
                    dir_v = 1
                elif (y0 > y1) & (x1 < x2):  # down then right
                    u_v = "uv"
                    dir_u = -1
                    dir_v = -1
                elif (y0 > y1) & (x1 > x2):  # down then left
                    u_v = ""
                    dir_u = 0
                    dir_v = 0
            elif (y0 == y1) & (x1 == x2):  # left/right then up/down
                dist_x = distance(lat0, lon0, lat1, lon1)
                dist_y = distance(lat1, lon1, lat2, lon2)
                if (x0 < x1) & (y1 < y2):  # right then up
                    u_v = "uv"
                    dir_u = 1
                    dir_v = -1
                elif (x0 > x1) & (y1 < y2):  # left then up
                    u_v = ""
                    dir_u = 0
                    dir_v = 0
                elif (x0 < x1) & (y1 > y2):  # right then down
                    u_v = ""
                    dir_u = 0
                    dir_v = 0
                elif (x0 > x1) & (y1 > y2):  # left then down
                    u_v = "uv"
                    dir_u = -1
                    dir_v = 1
            elif x0 == x1 == x2:  # up/down then up/down
                dist_x = 0
                dist_y = distance(lat0, lon0, lat2, lon2) / 2
                u_v = "u"
                if y0 < y2:  # up then up
                    dir_u = 1
                    dir_v = 0
                # case ↓
                elif y0 > y2:  # down then down
                    dir_u = -1
                    dir_v = 0
            elif y0 == y1 == y2:  # left/right then left/right
                dist_x = distance(lat0, lon0, lat2, lon2) / 2
                dist_y = 0
                u_v = "v"
                if x0 < x2:  # right then right
                    dir_u = 0
                    dir_v = -1
                if x0 > x2:  # left then left
                    dir_u = 0
                    dir_v = 1
        indices.loc[i] = [x1, y1, lat1, lon1, u_v, dir_u, dir_v, dist_x, dist_y]
    return indices


def indices_plot(indices, ds, var, model, strait, x_range, y_range):
    """
    Create a plot of the indices on a map.

    """

    fig, ax = plt.subplots(dpi=300)

    plt.pcolormesh((ds[var] / ds[var]), cmap="tab20c")

    plt.xticks(np.arange(x_range[0] - 5, x_range[1] + 5, 1), minor=True)
    plt.yticks(np.arange(y_range[0] - 5, y_range[1] + 5, 1), minor=True)
    plt.xticks(np.arange(x_range[0] - 5, x_range[1] + 5, 2))
    plt.yticks(np.arange(y_range[0] - 5, y_range[1] + 5, 2))

    plt.xlim(x_range[0] - 5, x_range[1] + 5)
    plt.ylim(y_range[0] - 5, y_range[1] + 5)

    u_indices = indices.loc[indices.u_v.isin(["u", "u, v"])]
    v_indices = indices.loc[indices.u_v.isin(["v", "u, v"])]

    plt.scatter(
        u_indices.x, u_indices.y, color="tab:red", s=250, marker="_", zorder=5
    )  # "$\u2191$")
    plt.scatter(
        v_indices.x, v_indices.y, color="tab:red", s=250, marker="|", zorder=5
    )  # "$\u2192$")

    plt.title(model + " " + strait, fontsize=14)
    plt.ylabel("y", fontsize=14)
    plt.xlabel("x", fontsize=14)

    plt.grid(which="both", axis="both", zorder=-1)

    plt.show()


def calc_dxdy(u, v):
    """
    Calculate distances between grid points in x and y directions, on the u and v grid.

    Parameters:
        u, v (xarray.DataArray): Velocity data.

    Returns:
        dx, dy (xarray.Dataset): Distances in meters.
    """

    dx = xr.zeros_like(v[["vo"]], dtype=float).rename(
        {"vo": "dxv"}
    )  # Create empty arrays for dx
    dy = xr.zeros_like(u[["uo"]], dtype=float).rename(
        {"uo": "dyu"}
    )  # Create empty arrays for dy
    dx.dxv.attrs = {
        "long_name": "x distance between grid points",
        "units": "m",
        "description": "Distance between x grid points (v-grid).",
    }
    dy.dyu.attrs = {
        "long_name": "y distance between grid points",
        "units": "m",
        "description": "Distance between y grid points (u-grid).",
    }
    for i in u.y.values[0:-1]:
        lat1 = (u.sel(y=i).coords["lat"] + u.sel(y=i - 1).coords["lat"]) / 2
        lon1 = (u.sel(y=i).coords["lon"] + u.sel(y=i - 1).coords["lon"]) / 2
        lat2 = (u.sel(y=i).coords["lat"] + u.sel(y=i + 1).coords["lat"]) / 2
        lon2 = (u.sel(y=i).coords["lon"] + u.sel(y=i + 1).coords["lon"]) / 2
        dy.loc[{"y": i}] = distance(lat1, lon1, lat2, lon2) * 1000  # convert to meters
    for j in u.x.values[0:-1]:
        lat1 = (v.sel(x=j).coords["lat"] + v.sel(x=j - 1).coords["lat"]) / 2
        lon1 = (v.sel(x=j).coords["lon"] + v.sel(x=j - 1).coords["lon"]) / 2
        lat2 = (v.sel(x=j).coords["lat"] + v.sel(x=j + 1).coords["lat"]) / 2
        lon2 = (v.sel(x=j).coords["lon"] + v.sel(x=j + 1).coords["lon"]) / 2
        dx.loc[{"x": j}] = distance(lat1, lon1, lat2, lon2) * 1000  # convert to meters
    return dx, dy


def calc_dz_faces(deltaz):
    print("calc dz at cell faces")
    deltazu = xr.zeros_like(deltaz)
    deltazv = xr.zeros_like(deltaz)

    for i in range(len(deltaz.y) - 1):
        for j in range(len(deltaz.x) - 1):
            p = np.nansum(deltaz.isel(y=i, x=slice(j, j + 2)).values, axis=0).argmin()
            y_value = deltaz.y.isel(y=i).values
            x_value = deltaz.x.isel(x=j).values
            if p == 0:
                deltazu.loc[{"y": y_value, "x": x_value}] = deltaz.isel(y=i, x=j).values
            if p == 1:
                deltazu.loc[{"y": y_value, "x": x_value}] = deltaz.isel(
                    y=i, x=j + 1
                ).values

    for j in range(len(deltaz.x) - 1):
        for i in range(len(deltaz.y) - 1):
            p = np.nansum(deltaz.isel(y=slice(i, i + 2), x=j), axis=0).argmin()
            y_value = deltaz.y.isel(y=i).values
            x_value = deltaz.x.isel(x=j).values
            if p == 0:
                deltazv.loc[{"y": y_value, "x": x_value}] = deltaz.isel(y=i, x=j).values
            if p == 1:
                deltazv.loc[{"y": y_value, "x": x_value}] = deltaz.isel(
                    y=i + 1, x=j
                ).values

    return deltazu, deltazv


def preprocess_or_open_data(file):
    """
    Check if the input data is a string or a file, and handle accordingly.
    Preprocess the file using preprocessing.py

    """

    if isinstance(file, str):
        ds = xr.open_mfdataset(file, preprocess=sf_prepro._preprocess)
    elif isinstance(file, xr.Dataset):
        ds = sf_prepro._preprocess(file)
    else:
        raise TypeError(
            "Please provide either a string (file path) or an xarray Dataset."
        )

    return ds


def check_Arakawa(u_data, v_data, T_data, model):
    # check how the u and the v data are staggered compared to the tracer data

    u = u_data.load()
    v = v_data.load()
    t = T_data.load()

    # get the index that is the middle of y
    mid_t_index = int(len(t.y) / 2)

    mid_u_lat = u.lat[mid_t_index, 0]
    mid_u_lon = u.lon[mid_t_index, 0]
    mid_v_lat = v.lat[mid_t_index, 0]
    mid_v_lon = v.lon[mid_t_index, 0]
    mid_t_lat = t.lat[mid_t_index, 0]
    mid_t_lon = t.lon[mid_t_index, 0]

    # MPI is on an Arakawa C grid
    if model in ["MPI-ESM1-2-LR", "MPI-ESM1-2-HR"]:
        grid = "Arakawa-C"

    # u and v on the same lats and lons as tracer: Arakawa A
    elif (
        mid_u_lat == mid_v_lat
        and mid_u_lon == mid_v_lon
        and mid_u_lat == mid_t_lat
        and mid_u_lon == mid_t_lon
    ):
        grid = "Arakawa-A"

    # u and v on the same lats and lons, but not on the same lats and lons
    # as the trancer: Arakawa B
    elif (
        mid_u_lat == mid_v_lat
        and mid_u_lon == mid_v_lon
        and mid_u_lat != mid_t_lat
        and mid_u_lon != mid_t_lon
    ):
        grid = "Arakawa-B"

    # u on the same lats but not the same lons as tracer,
    # v on the same lons but not the same lats as tracer: Arakawa C
    elif (
        mid_u_lat == mid_t_lat
        and mid_v_lat != mid_t_lat
        and mid_v_lon == mid_t_lon
        and mid_u_lon != mid_t_lon
    ):
        grid = "Arakawa-C"

    # I don't exactly know how Arakawa E works.
    elif mid_u_lat == mid_t_lat == mid_v_lat and mid_u_lon != mid_t_lon != mid_v_lon:
        grid = "Arakawa-E"

    else:
        raise ValueError("Grid not recognized; please check manually.")

    return grid
