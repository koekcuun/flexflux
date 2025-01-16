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


def reformat_years(user_years):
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
    years = []

    user_years_split = user_years.split("-")
    for i in range(len(user_years_split)):
        years.append(user_years_split[i][:4] + "-" + user_years_split[i][4:])
    return years


def calc_dz(z, t):

    deptho = z["deptho"]
    lev_bnds = t["lev_bounds"]
    lev = t["lev"]

    thkcello = lev_bnds.isel(bnds=1) - lev_bnds.isel(bnds=0)
    thkcello.rename("thkcello")

    thkcello = thkcello.where(lev_bnds.isel(bnds=1) <= deptho)

    output_ds = xr.Dataset(
        {"thkcello": thkcello, "lev": lev, "x": t["x"], "y": t["y"], "deptho": deptho}
    )

    return output_ds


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
        np.isclose(mid_u_lat, mid_v_lat)
        and np.isclose(mid_u_lon, mid_v_lon)
        and np.isclose(mid_u_lat, mid_t_lat)
        and np.isclose(mid_u_lon, mid_t_lon)
    ):
        grid = "Arakawa-A"

    # u and v on the same lats and lons, but not on the same lats and lons
    # as the trancer: Arakawa B
    elif (
        np.isclose(mid_u_lat, mid_v_lat)
        and np.isclose(mid_u_lon, mid_v_lon)
        and ~np.isclose(mid_u_lat, mid_t_lat)
        and ~np.isclose(mid_u_lon, mid_t_lon)
    ):
        grid = "Arakawa-B"

    # u on the same lats but not the same lons as tracer,
    # v on the same lons but not the same lats as tracer: Arakawa C
    elif (
        np.isclose(mid_u_lat, mid_t_lat)
        and ~np.isclose(mid_v_lat, mid_t_lat)
        and np.isclose(mid_v_lon, mid_t_lon)
        and ~np.isclose(mid_u_lon, mid_t_lon)
    ):
        grid = "Arakawa-C"

    # I don't exactly know how Arakawa E works.
    elif (np.isclose(mid_u_lat, mid_t_lat) 
          and np.isclose(mid_u_lat, mid_v_lat) 
          and ~np.isclose(mid_u_lon, mid_t_lon)
          and ~np.isclose(mid_u_lon, mid_v_lon)
          ):
        grid = "Arakawa-E"

    else:
        raise ValueError("Grid not recognized; please check manually.")

    return grid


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


# def get_uv_indices(Tdataset, strait, coords, grid, res=0.1):
#     # u_transport, v_transport,
#     """
#     Run the functions check_res(), def_indices(), select_first_point(),
#     select_next_points()

#     """

#     # get the resolution and the latitudes and longitudes
#     lat, lon = def_latlons(strait, coords, res=res)

#     # create a new empty dataset to store the indices in
#     indices = pd.DataFrame(columns=["x", "y"], index=range(len(lon)))

#     # select the first and the next x and y indices of the cells crossed by the
#     # transect
#     for i in range(len(lon)):
#         if i == 0:
#             x_1, y_1 = select_first_point(coords[0][0], coords[0][1], Tdataset)
#             indices.loc[i] = [x_1, y_1]
#         else:
#             x_2, y_2 = select_next_points(Tdataset, x_1, y_1, lat[i], lon[i])

#             # to provide circle:
#             if x_2 == len(Tdataset.x) - 1:
#                 print("circle")
#                 x_2 = 0
#             elif y_2 == len(Tdataset.y) - 1 and y_1 == len(Tdataset.y) - 1:
#                 warnings.warn(
#                     "Attention: Strait crossing the northern boundary -"
#                     + " make sure correct indices are chosen!"
#                 )
#                 y_2 = len(Tdataset.y) - 1
#                 x_2 = len(Tdataset.x) - 1 - indices[i - 1, 0]
#             indices.loc[i] = [x_2, y_2]
#             x_1 = x_2
#             y_1 = y_2

#     # remove duplicates:
#     indices = indices.drop_duplicates().copy()
#     # if first and last point of indices are the same:
#     if indices.head(1).values.all() == indices.tail(1).values.all():
#         indices = indices.drop(indices.tail(1).index).copy()
#     assert indices.shape[0] > 1, (
#         "Transect contains only a single grid cell, so flow direction is undefined"
#         + " - try making it longer."
#     )
#     # allocting if a u point or a v point are taken:
#     indices["lat"] = np.nan
#     indices["lon"] = np.nan
#     indices["u_v"] = ""
#     indices["dir_u"] = np.nan
#     indices["dir_v"] = np.nan
#     indices["dist_x"] = np.nan
#     indices["dist_y"] = np.nan
#     indices = indices.reset_index(drop=True)

#     if grid in ("Arakawa-A", "Arakawa-B", "Arakawa-C"):
#         print(f'Grid is {grid}; the code works for Arakawa A at this point, ' +
#               'but we also use it for Arakawa B and C for now.')
#         for i in range(len(indices)):
#             x1 = indices.x.loc[i]
#             y1 = indices.y.loc[i]
#             lat1 = Tdataset.sel(x=x1, y=y1).lat.item()
#             lon1 = Tdataset.sel(x=x1, y=y1).lon.item()
#             # For the first point in the transect only
#             if i == 0:
#                 x2 = indices.x.loc[i + 1]
#                 y2 = indices.y.loc[i + 1]
#                 lat2 = Tdataset.sel(x=x2, y=y2).lat.item()
#                 lon2 = Tdataset.sel(x=x2, y=y2).lon.item()
#                 # second cell below or above first cell
#                 if x2 == x1:
#                     # transect is over y-axis | so use x-velocity -> (uo)
#                     u_v = "u"
#                     dist_x = 0
#                     dist_y = distance(lat1, lon1, lat2, lon2)
#                     # ^ for the first cell, we don't have a previous cell, so we assume
#                     #   distance to the next cell centre corresponds to the edge length
#                     if y2 > y1:
#                         # increase in y, so transect direction is upwards, so to get uo
#                         # to the right of the transect: uo
#                         dir_u = 1
#                         dir_v = 0
#                     elif y2 < y1:
#                         # decrease in y, so transect direction is downwards, uo is directed
#                         # to the right of the transect: -uo
#                         dir_u = -1
#                         dir_v = 0
#                 # second cell left or right from first cell
#                 elif y2 == y1:
#                     # transect is over x-axis - so use y-velocity ^ (vo)
#                     u_v = "v"
#                     dist_x = distance(lat1, lon1, lat2, lon2)
#                     dist_y = 0
#                     # ^ for the first cell, we don't have a previous cell, so we assume
#                     #   distance to the next cell centre corresponds to the edge length
#                     if x2 > x1:
#                         # increase in x, so transect is towards the right, vo is directed
#                         # to the right of the transect (downwards): -vo
#                         dir_u = 0
#                         dir_v = -1
#                     elif x2 < x1:
#                         # decrease in x, so transect is towards the right, so to get vo
#                         # to the right (upwards) of the transect: vo
#                         dir_u = 0
#                         dir_v = 1
#             # For the final point in the transect only
#             elif i == len(indices) - 1:
#                 x0 = indices.x.loc[i - 1]
#                 y0 = indices.y.loc[i - 1]
#                 lat0 = Tdataset.sel(x=x0, y=y0).lat.item()
#                 lon0 = Tdataset.sel(x=x0, y=y0).lon.item()
#                 # penultimate cell below or above final cell
#                 if x0 == x1:
#                     # transect is over y-axis | so use x-velocity -> (uo)
#                     u_v = "u"
#                     dist_x = 0
#                     dist_y = distance(lat0, lon0, lat1, lon1)
#                     if y1 > y0:
#                         # increase in y, so transect direction is upwards, so to get uo
#                         # to the right of the transect: uo
#                         dir_u = 1
#                         dir_v = 0
#                     elif y1 < y0:
#                         # decrease in y, so transect direction is downwards, uo is directed
#                         # to the right of the transect: -uo
#                         dir_u = -1
#                         dir_v = 0
#                 # penultimate cell left or right from final cell
#                 elif y1 == y0:
#                     # transect is over x-axis - so use y-velocity ^ (vo)
#                     u_v = "v"
#                     dist_x = distance(lat0, lon0, lat1, lon1)
#                     dist_y = 0
#                     if x1 > x0:
#                         # increase in x, so transect is towards the right, vo is directed
#                         # to the right of the transect (downwards): -vo
#                         dir_u = 0
#                         dir_v = -1
#                     elif x1 < x0:
#                         # decrease in x, so transect is towards the right, so to get vo
#                         # to the right (upwards) of the transect: vo
#                         dir_u = 0
#                         dir_v = 1
#             # For all other points in the transect after the first one
#             else:
#                 x0 = indices.x.loc[i - 1]
#                 y0 = indices.y.loc[i - 1]
#                 x2 = indices.x.loc[i + 1]
#                 y2 = indices.y.loc[i + 1]
#                 lat0 = Tdataset.sel(x=x0, y=y0).lat.item()
#                 lon0 = Tdataset.sel(x=x0, y=y0).lon.item()
#                 lat2 = Tdataset.sel(x=x2, y=y2).lat.item()
#                 lon2 = Tdataset.sel(x=x2, y=y2).lon.item()
#                 if (x0 == x1) & (y1 == y2):  # up/down then left/right
#                     dist_x = distance(lat1, lon1, lat2, lon2)
#                     dist_y = distance(lat0, lon0, lat1, lon1)
#                     if (y0 < y1) & (x1 < x2):  # up then right
#                         u_v = ""
#                         dir_u = 0
#                         dir_v = 0
#                     elif (y0 < y1) & (x1 > x2):  # up then left
#                         u_v = "uv"
#                         dir_u = 1
#                         dir_v = 1
#                     elif (y0 > y1) & (x1 < x2):  # down then right
#                         u_v = "uv"
#                         dir_u = -1
#                         dir_v = -1
#                     elif (y0 > y1) & (x1 > x2):  # down then left
#                         u_v = ""
#                         dir_u = 0
#                         dir_v = 0
#                 elif (y0 == y1) & (x1 == x2):  # left/right then up/down
#                     dist_x = distance(lat0, lon0, lat1, lon1)
#                     dist_y = distance(lat1, lon1, lat2, lon2)
#                     if (x0 < x1) & (y1 < y2):  # right then up
#                         u_v = "uv"
#                         dir_u = 1
#                         dir_v = -1
#                     elif (x0 > x1) & (y1 < y2):  # left then up
#                         u_v = ""
#                         dir_u = 0
#                         dir_v = 0
#                     elif (x0 < x1) & (y1 > y2):  # right then down
#                         u_v = ""
#                         dir_u = 0
#                         dir_v = 0
#                     elif (x0 > x1) & (y1 > y2):  # left then down
#                         u_v = "uv"
#                         dir_u = -1
#                         dir_v = 1
#                 elif x0 == x1 == x2:  # up/down then up/down
#                     dist_x = 0
#                     dist_y = distance(lat0, lon0, lat2, lon2) / 2
#                     u_v = "u"
#                     if y0 < y2:  # up then up
#                         dir_u = 1
#                         dir_v = 0
#                     # case ↓
#                     elif y0 > y2:  # down then down
#                         dir_u = -1
#                         dir_v = 0
#                 elif y0 == y1 == y2:  # left/right then left/right
#                     dist_x = distance(lat0, lon0, lat2, lon2) / 2
#                     dist_y = 0
#                     u_v = "v"
#                     if x0 < x2:  # right then right
#                         dir_u = 0
#                         dir_v = -1
#                     if x0 > x2:  # left then left
#                         dir_u = 0
#                         dir_v = 1

#             indices.loc[i] = [x1, y1, lat1, lon1, u_v, dir_u, dir_v, dist_x, dist_y]
#     return indices


def get_uv_indices(ti, strait, coords, Arakawa_grid, res=0.1):
    # u_transport, v_transport,
    """
    Run the functions check_res(), def_indices(), select_first_point(),
    select_next_points()

    """

    # get the resolution and the latitudes and longitudes
    lat, lon = def_latlons(strait, coords, res=res)

    # create a new empty dataset to store the indices in
    indices = pd.DataFrame(columns=["Tx", "Ty"], index=range(len(lon)))

    # select the first, last and next x and y indices of the cells crossed by the
    # transect
    for i in range(len(lon)):
        # for the first cell
        if i == 0:
            x_1, y_1 = select_first_point(coords[0][0], coords[0][1], ti)
            indices.loc[i] = [x_1, y_1]
        # for the last cell
        elif i == len(lon) -1:
            x_1, y_1 = select_first_point(coords[0][0], coords[0][1], ti)
            indices.loc[i] = [x_1, y_1]
        # for any other cell
        else:
            x_2, y_2 = select_next_points(ti, x_1, y_1, lat[i], lon[i])

            # If the transect is crossing the boundaries of the dataset
            if x_2 == len(ti.x) - 1:
                print("circle")
                x_2 = 0
            elif y_2 == len(ti.y) - 1 and y_1 == len(ti.y) - 1:
                warnings.warn(
                    "Attention: Strait crossing the northern boundary -"
                    + " make sure correct indices are chosen!"
                )
                y_2 = len(ti.y) - 1
                x_2 = len(ti.x) - 1 - indices[i - 1, 0]
            indices.loc[i] = [x_2, y_2]
            x_1 = x_2
            y_1 = y_2

    # remove consecutive duplicates:
    cols = ['Tx', 'Ty']
    indices = (indices[cols].loc[(indices[cols].shift() != indices[cols]).
                                 any(axis = 1)].reset_index(drop = True))
    
    # deal with a closed loop in the transect
    # find duplicates
    duplicates = indices[cols][indices[cols].duplicated(keep=False)]
    if len(duplicates) / 2 >= 1:
        for txty, group in duplicates.groupby(['Tx', 'Ty']):
            indices_to_drop = []
            original_index = group.index[0]
            duplicate_index = group.index[1]
            
            
            if duplicate_index - original_index <= len(indices) / 2:
                indices_to_drop = list(range(original_index + 1, duplicate_index))
            
            elif duplicate_index - original_index > len(indices) / 2:
                if (original_index == 0) & (duplicate_index == len(indices)):
                    print('keep first and last index')
                else:
                    indices_to_drop = list(range(duplicate_index + 1, len(indices)))
                    indices_to_drop.extend(list(range(original_index)))
            
            indices = indices.drop(indices_to_drop)
                
    indices = (indices[cols].loc[(indices[cols].shift() != indices[cols]).
                                 any(axis = 1)].reset_index(drop = True))            
    
    assert indices.shape[0] > 1, (
        "Transect contains only a single grid cell, so flow direction is undefined"
        + " - try making it longer."
    )
    # allocting if a u point or a v point are taken:
    indices["ux"] = np.nan
    indices["uy"] = np.nan
    indices["vx"] = np.nan
    indices["vy"] = np.nan
    indices["lat"] = np.nan
    indices["lon"] = np.nan
    indices["u_v"] = ""
    indices["dir_u"] = np.nan
    indices["dir_v"] = np.nan
    indices["dist_x"] = np.nan
    indices["dist_y"] = np.nan
    indices = indices.reset_index(drop=True)

    for i in range(len(indices)):
        Tx1 = indices.Tx.loc[i]
        Ty1 = indices.Ty.loc[i]
        lat1 = ti.sel(x=Tx1, y=Ty1).lat.item()
        lon1 = ti.sel(x=Tx1, y=Ty1).lon.item()

        # set the ux, uy, vx and vy, change them if needed
        ux1 = Tx1
        uy1 = Ty1
        vx1 = Tx1
        vy1 = Ty1

        # For the first point in the transect only
        if i == 0:
            Tx2 = indices.Tx.loc[i + 1]
            Ty2 = indices.Ty.loc[i + 1]
            lat2 = ti.sel(x=Tx2, y=Ty2).lat.item()
            lon2 = ti.sel(x=Tx2, y=Ty2).lon.item()
            # second cell below or above first cell
            if Tx2 == Tx1:
                # transect is over y-axis | so use x-velocity -> (uo)
                u_v = "u"
                dist_x = 0
                dist_y = distance(lat1, lon1, lat2, lon2)
                # ^ for the first cell, we don't have a previous cell, so we assume
                #   distance to the next cell centre corresponds to the edge length
                if Ty2 > Ty1:
                    # increase in y, so transect direction is upwards, so to get uo
                    # to the right of the transect: uo
                    dir_u = 1
                    dir_v = 0
                elif Ty2 < Ty1:
                    # decrease in y, so transect direction is downwards, uo is directed
                    # to the right of the transect: -uo
                    dir_u = -1
                    dir_v = 0
            # second cell left or right from first cell
            elif Ty2 == Ty1:
                # transect is over x-axis - so use y-velocity ^ (vo)
                u_v = "v"
                dist_x = distance(lat1, lon1, lat2, lon2)
                dist_y = 0
                # ^ for the first cell, we don't have a previous cell, so we assume
                #   distance to the next cell centre corresponds to the edge length
                if Tx2 > Tx1:
                    # increase in x, so transect is towards the right, vo is directed
                    # to the right of the transect (downwards): -vo
                    dir_u = 0
                    dir_v = -1
                elif Tx2 < Tx1:
                    # decrease in x, so transect is towards the right, so to get vo
                    # to the right (upwards) of the transect: vo
                    dir_u = 0
                    dir_v = 1
        # For the final point in the transect only
        elif i == len(indices) - 1:
            Tx0 = indices.Tx.loc[i - 1]
            Ty0 = indices.Ty.loc[i - 1]
            lat0 = ti.sel(x=Tx0, y=Ty0).lat.item()
            lon0 = ti.sel(x=Tx0, y=Ty0).lon.item()
            # penultimate cell below or above final cell
            if Tx0 == Tx1:
                # transect is over y-axis | so use x-velocity -> (uo)
                u_v = "u"
                dist_x = 0
                dist_y = distance(lat0, lon0, lat1, lon1)
                if Ty1 > Ty0:
                    # increase in y, so transect direction is upwards, so to get uo
                    # to the right of the transect: uo
                    dir_u = 1
                    dir_v = 0
                elif Ty1 < Ty0:
                    # decrease in y, so transect direction is downwards, uo is directed
                    # to the right of the transect: -uo
                    dir_u = -1
                    dir_v = 0
            # penultimate cell left or right from final cell
            elif Ty1 == Ty0:
                # transect is over x-axis - so use y-velocity ^ (vo)
                u_v = "v"
                dist_x = distance(lat0, lon0, lat1, lon1)
                dist_y = 0
                if Tx1 > Tx0:
                    # increase in x, so transect is towards the right, vo is directed
                    # to the right of the transect (downwards): -vo
                    dir_u = 0
                    dir_v = -1
                elif Tx1 < Tx0:
                    # decrease in x, so transect is towards the right, so to get vo
                    # to the right (upwards) of the transect: vo
                    dir_u = 0
                    dir_v = 1
        # For all other points in the transect after the first one
        else:
            # Tx0 = indices.Tx.loc[i - 1]
            # Ty0 = indices.Ty.loc[i - 1]
            # Tx2 = indices.Tx.loc[i + 1]
            # Ty2 = indices.Ty.loc[i + 1]
            # lat0 = Tdataset.sel(x=Tx0, y=Ty0).lat.item()
            # lon0 = Tdataset.sel(x=Tx0, y=Ty0).lon.item()
            # lat2 = Tdataset.sel(x=Tx2, y=Ty2).lat.item()
            # lon2 = Tdataset.sel(x=Tx2, y=Ty2).lon.item()
            # if (Tx0 == Tx1) & (Ty1 == Ty2):  # up/down then left/right
            #     dist_x = distance(lat1, lon1, lat2, lon2)
            #     dist_y = distance(lat0, lon0, lat1, lon1)
            #     if (Ty0 < Ty1) & (Tx1 < Tx2):  # up then right
            #         u_v = ""
            #         dir_u = 0
            #         dir_v = 0
            #     elif (Ty0 < Ty1) & (Tx1 > Tx2):  # up then left
            #         u_v = "uv"
            #         dir_u = 1
            #         dir_v = 1
            #     elif (Ty0 > Ty1) & (Tx1 < Tx2):  # down then right
            #         u_v = "uv"
            #         dir_u = -1
            #         dir_v = -1
            #     elif (Ty0 > Ty1) & (Tx1 > Tx2):  # down then left
            #         u_v = ""
            #         dir_u = 0
            #         dir_v = 0
            # elif (Ty0 == Ty1) & (Tx1 == Tx2):  # left/right then up/down
            #     dist_x = distance(lat0, lon0, lat1, lon1)
            #     dist_y = distance(lat1, lon1, lat2, lon2)
            #     if (Tx0 < Tx1) & (Ty1 < Ty2):  # right then up
            #         u_v = "uv"
            #         dir_u = 1
            #         dir_v = -1
            #     elif (Tx0 > Tx1) & (Ty1 < Ty2):  # left then up
            #         u_v = ""
            #         dir_u = 0
            #         dir_v = 0
            #     elif (Tx0 < Tx1) & (Ty1 > Ty2):  # right then down
            #         u_v = ""
            #         dir_u = 0
            #         dir_v = 0
            #     elif (Tx0 > Tx1) & (Ty1 > Ty2):  # left then down
            #         u_v = "uv"
            #         dir_u = -1
            #         dir_v = 1
            # elif Tx0 == Tx1 == Tx2:  # up/down then up/down
            #     dist_x = 0
            #     dist_y = distance(lat0, lon0, lat2, lon2) / 2
            #     u_v = "u"
            #     if Ty0 < Ty2:  # up then up
            #         dir_u = 1
            #         dir_v = 0
            #     # case ↓
            #     elif Ty0 > Ty2:  # down then down
            #         dir_u = -1
            #         dir_v = 0
            # elif Ty0 == Ty1 == Ty2:  # left/right then left/right
            #     dist_x = distance(lat0, lon0, lat2, lon2) / 2
            #     dist_y = 0
            #     u_v = "v"
            #     if Tx0 < Tx2:  # right then right
            #         dir_u = 0
            #         dir_v = -1
            #     if Tx0 > Tx2:  # left then left
            #         dir_u = 0
            #         dir_v = 1
            if Arakawa_grid == "Arakawa-A":
                (ux1, uy1, vx1, vy1, u_v, dir_u, dir_v, dist_x, dist_y) = (
                    get_uv_indices_Arakawa_A(indices, i, Tx1, Ty1, lat1, lon1, ti)
                )
            elif Arakawa_grid in ["Arakawa-B", "Arakawa-C"]:
                (ux1, uy1, vx1, vy1, u_v, dir_u, dir_v, dist_x, dist_y) = (
                    get_uv_indices_Arakawa_B_or_C(indices, i, Tx1, Ty1, lat1, lon1, ti)
                )

        indices.loc[i] = [
            Tx1,
            Ty1,
            ux1,
            uy1,
            vx1,
            vy1,
            lat1,
            lon1,
            u_v,
            dir_u,
            dir_v,
            dist_x,
            dist_y,
        ]

    indices[["ux", "uy", "vx", "vy", "dir_u", "dir_v"]] = indices[
        ["ux", "uy", "vx", "vy", "dir_u", "dir_v"]
    ].astype(int)
    
    # if first and last point of indices are the same:
    if indices.head(1).values.all() == indices.tail(1).values.all():
        indices = indices.drop(indices.tail(1).index).copy()
    
    # drop the first index
    indices = indices.drop(indices.head(1).index).reset_index(drop = True)
    
    return indices


def get_uv_indices_Arakawa_A(indices, i, Tx1, Ty1, lat1, lon1, Tdataset):
    Tx0 = indices.Tx.loc[i - 1]
    Ty0 = indices.Ty.loc[i - 1]
    Tx2 = indices.Tx.loc[i + 1]
    Ty2 = indices.Ty.loc[i + 1]
    lat0 = Tdataset.sel(x=Tx0, y=Ty0).lat.item()
    lon0 = Tdataset.sel(x=Tx0, y=Ty0).lon.item()
    lat2 = Tdataset.sel(x=Tx2, y=Ty2).lat.item()
    lon2 = Tdataset.sel(x=Tx2, y=Ty2).lon.item()

    if (Tx0 == Tx1) & (Ty1 == Ty2):  # up/down then left/right
        dist_x = distance(lat1, lon1, lat2, lon2)
        dist_y = distance(lat0, lon0, lat1, lon1)
        if (Ty0 < Ty1) & (Tx1 < Tx2):  # up then right
            u_v = ""
            dir_u = 0
            dir_v = 0
        elif (Ty0 < Ty1) & (Tx1 > Tx2):  # up then left
            u_v = "uv"
            dir_u = 1
            dir_v = 1
        elif (Ty0 > Ty1) & (Tx1 < Tx2):  # down then right
            u_v = "uv"
            dir_u = -1
            dir_v = -1
        elif (Ty0 > Ty1) & (Tx1 > Tx2):  # down then left
            u_v = ""
            dir_u = 0
            dir_v = 0
    elif (Ty0 == Ty1) & (Tx1 == Tx2):  # left/right then up/down
        dist_x = distance(lat0, lon0, lat1, lon1)
        dist_y = distance(lat1, lon1, lat2, lon2)
        if (Tx0 < Tx1) & (Ty1 < Ty2):  # right then up
            u_v = "uv"
            dir_u = 1
            dir_v = -1
        elif (Tx0 > Tx1) & (Ty1 < Ty2):  # left then up
            u_v = ""
            dir_u = 0
            dir_v = 0
        elif (Tx0 < Tx1) & (Ty1 > Ty2):  # right then down
            u_v = ""
            dir_u = 0
            dir_v = 0
        elif (Tx0 > Tx1) & (Ty1 > Ty2):  # left then down
            u_v = "uv"
            dir_u = -1
            dir_v = 1
    elif Tx0 == Tx1 == Tx2:  # up/down then up/down
        dist_x = 0
        dist_y = distance(lat0, lon0, lat2, lon2) / 2
        u_v = "u"
        if Ty0 < Ty2:  # up then up
            dir_u = 1
            dir_v = 0
        # case ↓
        elif Ty0 > Ty2:  # down then down
            dir_u = -1
            dir_v = 0
    elif Ty0 == Ty1 == Ty2:  # left/right then left/right
        dist_x = distance(lat0, lon0, lat2, lon2) / 2
        dist_y = 0
        u_v = "v"
        if Tx0 < Tx2:  # right then right
            dir_u = 0
            dir_v = -1
        if Tx0 > Tx2:  # left then left
            dir_u = 0
            dir_v = 1

    # in Arakawa A, the tracer, u and v have the same xy coordinates
    ux1 = Tx1
    uy1 = Ty1
    vx1 = Tx1
    vy1 = Ty1

    return (ux1, uy1, vx1, vy1, u_v, dir_u, dir_v, dist_x, dist_y)


def get_uv_indices_Arakawa_B_or_C(indices, i, Tx1, Ty1, lat1, lon1, Tdataset):
    # u_transport, v_transport,
    Tx0 = indices.Tx.loc[i - 1]
    Ty0 = indices.Ty.loc[i - 1]
    Tx2 = indices.Tx.loc[i + 1]
    Ty2 = indices.Ty.loc[i + 1]
    lat0 = Tdataset.sel(x=Tx0, y=Ty0).lat.item()
    lon0 = Tdataset.sel(x=Tx0, y=Ty0).lon.item()
    lat2 = Tdataset.sel(x=Tx2, y=Ty2).lat.item()
    lon2 = Tdataset.sel(x=Tx2, y=Ty2).lon.item()

    # start out with ux, uy, vx and vy having the same values as Tx and Ty,
    # replacing them if necessary.
    ux1 = Tx1
    uy1 = Ty1
    vx1 = Tx1
    vy1 = Ty1

    if (Tx0 == Tx1) & (Ty1 == Ty2):  # up/down then left/right
        dist_x = distance(lat1, lon1, lat2, lon2)
        dist_y = distance(lat0, lon0, lat1, lon1)
        if (Ty0 < Ty1) & (Tx1 < Tx2):  # up then right
            u_v = ""
            dir_u = 0
            dir_v = 0
        elif (Ty0 < Ty1) & (Tx1 > Tx2):  # up then left
            u_v = "uv"
            dir_u = 1
            dir_v = 1
        elif (Ty0 > Ty1) & (Tx1 < Tx2):  # down then right
            u_v = "uv"
            dir_u = -1
            dir_v = -1
            ux1 = Tx1 - 1
            uy1 = Ty1
            vx1 = Tx1
            vy1 = Ty1 - 1
        elif (Ty0 > Ty1) & (Tx1 > Tx2):  # down then left
            u_v = ""
            dir_u = 0
            dir_v = 0
    elif (Ty0 == Ty1) & (Tx1 == Tx2):  # left/right then up/down
        dist_x = distance(lat0, lon0, lat1, lon1)
        dist_y = distance(lat1, lon1, lat2, lon2)
        if (Tx0 < Tx1) & (Ty1 < Ty2):  # right then up
            u_v = "uv"
            dir_u = 1
            dir_v = -1
            ux1 = Tx1
            uy1 = Ty1
            vx1 = Tx1
            vy1 = Ty1 - 1
        elif (Tx0 > Tx1) & (Ty1 < Ty2):  # left then up
            u_v = ""
            dir_u = 0
            dir_v = 0
        elif (Tx0 < Tx1) & (Ty1 > Ty2):  # right then down
            u_v = ""
            dir_u = 0
            dir_v = 0
        elif (Tx0 > Tx1) & (Ty1 > Ty2):  # left then down
            u_v = "uv"
            dir_u = -1
            dir_v = 1
            ux1 = Tx1 - 1
            uy1 = Ty1
            vx1 = Tx1
            vy1 = Ty1
    elif Tx0 == Tx1 == Tx2:  # up/down then up/down
        dist_x = 0
        dist_y = distance(lat0, lon0, lat2, lon2) / 2
        u_v = "u"
        if Ty0 < Ty2:  # up then up
            dir_u = 1
            dir_v = 0
        # case ↓
        elif Ty0 > Ty2:  # down then down
            dir_u = -1
            dir_v = 0
    elif Ty0 == Ty1 == Ty2:  # left/right then left/right
        dist_x = distance(lat0, lon0, lat2, lon2) / 2
        dist_y = 0
        u_v = "v"
        if Tx0 < Tx2:  # right then right
            dir_u = 0
            dir_v = -1
        if Tx0 > Tx2:  # left then left
            dir_u = 0
            dir_v = 1

    return (ux1, uy1, vx1, vy1, u_v, dir_u, dir_v, dist_x, dist_y)
