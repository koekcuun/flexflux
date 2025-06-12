import xarray as xr
import numpy as np

from xmip.preprocessing import rename_cmip6,promote_empty_dims, broadcast_lonlat, correct_coordinates


def preprocess_or_open_data(file):
    """
    Check if the input data is a string or a file, and handle accordingly.
    Preprocess the file using preprocessing.py

    """

    if isinstance(file, str):
        ds = xr.open_mfdataset(file, preprocess=_preprocess)
    elif isinstance(file, xr.Dataset):
        ds = _preprocess(file)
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

#%%
def renaming_dict_exp():
    rename_dict = {
        # dim labels (order represents the priority when checking for the dim labels)
        "x": ["i", "ni", "xh", "nlon","ncl3"],
        "y": ["j", "nj", "yh", "nlat","ncl2"],
        "lev": ["deptht", "olevel", "zlev", "olev", "depth","depthu","depthv","ncl1"],
        "bnds": ["bnds", "axis_nbounds", "d2"],
        "vertex": ["vertex", "nvertex", "vertices"],
        # coordinate labels
        "lon": ["longitude", "nav_lon"],
        "lat": ["latitude", "nav_lat"],
        "lev_bounds": [
            "depth_bounds",
            "lev_bnds",
            "olevel_bounds",
            "zlev_bnds",
        ],
        "lon_bounds": [
            "bounds_lon",
            "bounds_nav_lon",
            "lon_bnds",
            "x_bnds",
            "vertices_longitude",
            "longitude_bnds"
        ],
        "lat_bounds": [
            "bounds_lat",
            "bounds_nav_lat",
            "lat_bnds",
            "y_bnds",
            "vertices_latitude",
            "latitude_bnds"
        ],
        "time_bounds": ["time_bnds"],
        # variables
        "uo": ["vozocrtx"],
        "vo": ["vomecrty"],
        "thetao": ["votemper"],
        "so": ["vosaline"],
        "thkcello": ["e3t_0_field"],
    }
    return rename_dict

def corr_lev(ds):
    # if necessary, convert lev from centimeters to meters
    if ds.lev.units in["centimeters", "cm"]:
        with xr.set_options(keep_attrs=True): 
            ds["lev"] = ds.lev / 100
            ds["lev"].attrs['units'] = "m"
    return ds
    
def lon_to_180(ds):
    lon = ds["lon"].where(ds["lon"] <= 180, ds["lon"] - 360)
    ds = ds.assign_coords(lon=lon)
    return ds

def corr_updown(ds):
    if np.sign(ds.lat[-1,0].values) == -1:
        ds['y']=np.arange(len(ds.y)-1,-1,-1)
        ds=ds.sortby('y')
    return ds

def corr_indices(ds):
    if np.sign(ds.y.min()) == -1:
        ds['y']=np.arange(1,len(ds.y)+1)
    if np.sign(ds.x.min()) == -1:
        ds['x']=np.arange(1,len(ds.x)+1)
    if ds.x.min() <= 0.9:
        ds['x']=np.arange(1,len(ds.x)+1)
    if ds.y.min() <= 0.9:
        ds['y']=np.arange(1,len(ds.y)+1)
    return ds

def corr_CMCC(ds):
    ds=ds.rename({'x':'y','y':'x'})
    return ds


def corr_xyseries(ds):
    try:
        if [i for i in ds[str([i for i in ds.data_vars][0])].dims].index("x") < [i for i in ds[str([i for i in ds.data_vars][0])].dims].index("y"):
            ds=ds.rename({'x':'y','y':'x'})
    except ValueError:
        pass
    return ds

def corr_dims_latlon(ds):
    if ds.lon.dims[0]=='x' and ds.lon.dims[1]=='y':
        print('correcting lat/lon dimensions')
        ds['lon']=ds.lon.transpose("y", "x")
        ds['lat']=ds.lat.transpose("y", "x")
    return ds

def corr_xy_points(ds):
    ds['x']=np.arange(0,len(ds.x))
    ds['y']=np.arange(0,len(ds.y))
    return ds

def corr_lonlat_dims(ds):
    if len(ds.lon.dims) > 2:
        ds['lon']=ds.lon[0]
        ds['lat']=ds.lat[0]
    return ds

def rename_time_lev(ds):
    rename_dict = {
        "lev": ["deptht", "olevel", "zlev", "olev", "depth","depthu","depthv","ncl1"],
        "time": ["time_counter"],
    }
    for i in ds.coords:
        for target, candidates in rename_dict.items():
            if i in candidates:
                ds = ds.rename({i: target})
    return ds

def drop_cyclic_points(ds):
    tt,ind=np.unique(ds.lon,axis=1,return_index=True)
    ds=ds.sel(x=np.sort(ind))
    return ds

def drop_northsouth_duplicate_points(ds):
    tt,ind=np.unique(ds.lat,axis=0,return_index=True)
    ds=ds.sel(y=np.sort(ind))
    return ds

def wrapper(ds):
    ds = ds.copy()
    ds = rename_time_lev(ds)
    ds = rename_cmip6(ds,rename_dict=renaming_dict_exp())
    ds = promote_empty_dims(ds)
    ds = broadcast_lonlat(ds)
    ds = correct_coordinates(ds)
    if 'lev' in ds.dims:
        ds = corr_lev(ds)
    ds = lon_to_180(ds)
    ds = corr_xyseries(ds)
    ds = corr_indices(ds)
    ds = corr_dims_latlon(ds)
    ds = corr_lonlat_dims(ds)
    ds = corr_updown(ds)
    ds = corr_xy_points(ds)
    ds = drop_cyclic_points(ds)
    ds = drop_northsouth_duplicate_points(ds)
    return ds

def _preprocess(ds):
    ds_processed = wrapper(ds)
    return(ds_processed)


def kugel_2_kart(lat,lon):
    '''
    This function transforms from spherical to kartesian coordinates
    args:
        lat and lon
    '''
    radius =  6378388. # m
    x = radius * np.cos(np.radians(lat)) * np.cos(np.radians(lon))
    y = radius * np.cos(np.radians(lat)) * np.sin(np.radians(lon))
    z = radius * np.sin(np.radians(lat))
    return x,y,z

def kart_2_kugel(x,y,z):
    '''
    This function transforms from kartesian to spherical coordinates
    args:
        x,y,z
    '''
    lat = np.degrees(np.arcsin(z/(np.sqrt(x*x+y*y+z*z))))
    lon2 = []
    for i in range(len(x)):
        if x[i] > 0:
            lon = np.degrees(np.arctan(y[i]/x[i]))
        elif y[i] > 0:
            lon = np.degrees(np.arctan(y[i]/x[i])) + 180
        else:
            lon = np.degrees(np.arctan(y[i]/x[i])) - 180
        lon2=np.append(lon2,lon)
    return lat,lon2



