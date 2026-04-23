# %%

import xarray as xr
import numpy as np
import xmip.preprocessing

# %% Constants

rename_dict = {
    # dim labels (order represents the priority when checking for the dim labels)
    "x": ["i", "ni", "xh", "nlon", "ncl3"],
    "y": ["j", "nj", "yh", "nlat", "ncl2"],
    "lev": ["deptht", "olevel", "zlev", "olev", "depth", "depthu", "depthv", "ncl1"],
    "bnds": ["bnds", "axis_nbounds", "d2"],
    "vertex": ["vertex", "nvertex", "vertices"],
    "time": ["time_counter"],
    # coordinate labels
    "lon": ["longitude", "nav_lon"],
    "lat": ["latitude", "nav_lat"],
    "lev_bounds": ["depth_bounds", "lev_bnds", "olevel_bounds", "zlev_bnds"],
    "lon_bounds": [
        "bounds_lon",
        "bounds_nav_lon",
        "lon_bnds",
        "x_bnds",
        "vertices_longitude",
        "longitude_bnds",
    ],
    "lat_bounds": [
        "bounds_lat",
        "bounds_nav_lat",
        "lat_bnds",
        "y_bnds",
        "vertices_latitude",
        "latitude_bnds",
    ],
    "time_bounds": ["time_bnds"],
    # variables
    "uo": ["vozocrtx"],
    "vo": ["vomecrty"],
    "thetao": ["votemper"],
    "so": ["vosaline"],
    "thkcello": ["e3t_0_field"],
}


# %% Main preprocessing function for cmip6 datasets
def preprocess(ds):
    """Check if a dataset is provided as an xarray dataset and do the following preprocessing
    steps:
    - From xmip.preprocessing:
        - rename_cmip6 TODO
        - promote_empty_dims TODO
        - broadcast_lonlat TODO
        - correct_coordinates TODO
    - Helper functions:
        - corr_lev(ds)          changes level from cm to m if necessary
        - lon_to_180(ds)        changes coordinates from 0 to 360 to -180 to 180
        - corr_xyseries(ds)     ensure dimensions have y first and x second, to match with lat, lon
        - corr_indices(ds)      TODO
        - corr_dims_latlon(ds)  ensure that latitude and longitude have dims[0] = y and dims[1] = x
        - corr_updown(ds)       TODO
        - corr_xy_points(ds)    TODO
        - drop_cyclic_points(ds)    TODO
        - drop_northsouth_duplicate_points(ds)  TODO

    Parameters
    ----------
    ds : xarray dataset

    Returns
    -------
    ds : corrected xarray dataset
    """
    if isinstance(ds, xr.Dataset):
        ds = ds.copy()
        ds = rename_time_lev(ds)
        ds = prep_time_data(ds)
        ds = xmip.preprocessing.rename_cmip6(ds, rename_dict=rename_dict)
        ds = xmip.preprocessing.promote_empty_dims(ds)
        ds = xmip.preprocessing.broadcast_lonlat(ds)
        ds = xmip.preprocessing.correct_coordinates(ds)
        ds = corr_lev(ds)
        ds = lon_to_180(ds)
        ds = corr_xyseries(ds)
        ds = corr_indices(ds)
        ds = corr_dims_latlon(ds)
        ds = corr_updown(ds)
        ds = corr_xy_points(ds)
        ds = drop_cyclic_points(ds)
        ds = drop_northsouth_duplicate_points(ds)
    else:
        raise TypeError(
            "Please provide either a string (file path) or an xarray Dataset."
        )
    return ds


# rename_cmip6 from xmip does not rename dimensions if they are CF-compliant.
# Most vertical dimensions are called 'lev', which is a generic name.
# - olevel = ocean level index
# - deptht = tracer depth
# - depthu/depthv = velocity depths
# - zlev = z-coordinate
# I still changed these names to lev, to be able to use lev in the rest of the
# code, but I do print a message if I do so.
def rename_time_lev(ds):
    rename_dict = {
        "lev": [
            "deptht",
            "olevel",
            "zlev",
            "olev",
            "depth",
            "depthu",
            "depthv",
            "ncl1",
        ],
        "time": ["time_counter"],
    }
    for i in ds.coords:
        for target, candidates in rename_dict.items():
            if i in candidates:
                ds = ds.rename({i: target})
                print(f"renamed '{i}' to '{target}'")
    return ds


def prep_time_data(ds):
    if "time" in ds:
        if ds.time.dtype != "<M8[ns]":
            datetimeindex = (
                ds.indexes["time"]
                .to_datetimeindex(unsafe=True, time_unit="ns")
                .to_period("M")
                .to_timestamp()
            )
        else:
            datetimeindex = ds.indexes["time"].to_period("M").to_timestamp()
        ds["time"] = datetimeindex
        ds = ds.drop_duplicates(dim="time")

    return ds


def corr_lev(ds):
    # if necessary, convert lev from centimeters to meters
    if "lev" in ds.dims:
        if ds.lev.units in ["centimeters", "cm"]:
            with xr.set_options(keep_attrs=True):
                ds["lev"] = ds.lev / 100
                ds["lev"].attrs["units"] = "m"
                print(
                    f"converted lev from' {ds.lev.units}' to '{ds.lev.units.replace("cm", "m")}'"
                )
    return ds


def lon_to_180(ds):
    lon = ds["lon"].where(ds["lon"] <= 180, ds["lon"] - 360)
    ds = ds.assign_coords(lon=lon)
    return ds


def corr_xyseries(ds):
    # ensure dimensions have y first and x second, to match with lat, lon
    try:
        var_name = list(ds.data_vars)[0]
        dims = list(ds[var_name].dims)

        if dims.index("x") < dims.index("y"):
            ds = ds.rename({"x": "y", "y": "x"})
    except ValueError:
        pass
    return ds


def corr_indices(ds):
    if np.sign(ds.y.min()) == -1:
        ds["y"] = np.arange(1, len(ds.y) + 1)
    if np.sign(ds.x.min()) == -1:
        ds["x"] = np.arange(1, len(ds.x) + 1)
    if ds.x.min() <= 0.9:
        ds["x"] = np.arange(1, len(ds.x) + 1)
    if ds.y.min() <= 0.9:
        ds["y"] = np.arange(1, len(ds.y) + 1)
    return ds


def corr_dims_latlon(ds):
    if ds.lon.dims != ("y", "x"):
        print("correcting lat/lon dimensions")
        ds["lon"] = ds.lon.transpose("y", "x")
        ds["lat"] = ds.lat.transpose("y", "x")
    if len(ds.lon.dims) > 2:
        ds["lon"] = ds.lon[0]
    if len(ds.lat.dims) > 2:
        ds["lat"] = ds.lat[0]
    return ds


def corr_updown(ds):
    if np.sign(ds.lat[-1, 0].values) == -1:
        ds["y"] = np.arange(len(ds.y) - 1, -1, -1)
        ds = ds.sortby("y")
    return ds


def corr_xy_points(ds):
    ds["x"] = np.arange(0, len(ds.x))
    ds["y"] = np.arange(0, len(ds.y))
    return ds


def drop_cyclic_points(ds):
    unique_values, unique_indices = np.unique(ds.lon, axis=1, return_index=True)
    ds = ds.sel(x=np.sort(unique_indices))
    return ds


def drop_northsouth_duplicate_points(ds):
    unique_values, unique_indices = np.unique(ds.lat, axis=0, return_index=True)
    ds = ds.sel(y=np.sort(unique_indices))
    return ds


# %% other preprocessing functions

# TODO check where this is used
# def corr_CMCC(ds):
#     ds=ds.rename({'x':'y','y':'x'})
#     return ds

# TODO check where this is used
# def kugel_2_kart(lat,lon):
#     '''
#     This function transforms from spherical to kartesian coordinates
#     args:
#         lat and lon
#     '''
#     radius =  6378388. # m
#     x = radius * np.cos(np.radians(lat)) * np.cos(np.radians(lon))
#     y = radius * np.cos(np.radians(lat)) * np.sin(np.radians(lon))
#     z = radius * np.sin(np.radians(lat))
#     return x,y,z

# TODO check where this is used
# def kart_2_kugel(x,y,z):
#     '''
#     This function transforms from kartesian to spherical coordinates
#     args:
#         x,y,z
#     '''
#     lat = np.degrees(np.arcsin(z/(np.sqrt(x*x+y*y+z*z))))
#     lon2 = []
#     for i in range(len(x)):
#         if x[i] > 0:
#             lon = np.degrees(np.arctan(y[i]/x[i]))
#         elif y[i] > 0:
#             lon = np.degrees(np.arctan(y[i]/x[i])) + 180
#         else:
#             lon = np.degrees(np.arctan(y[i]/x[i])) - 180
#         lon2=np.append(lon2,lon)
#     return lat,lon2


def reformat_coords(user_coords):
    """Convert coordinates from user-provided format to format needed to find indices in CMIP6 model grids.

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
    """Convert years from user-provided format to the format needed.

    Parameters
    ----------
    user_years : TODO what happens here exactly

    Returns
    -------
    years : TODO also figure out what I want here
    """
    years = []

    user_years_split = user_years.split("-")
    for i in range(len(user_years_split)):
        years.append(user_years_split[i][:4] + "-" + user_years_split[i][4:])
    return years
