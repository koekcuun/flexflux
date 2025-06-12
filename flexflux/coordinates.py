
import numpy as np
import xarray as xr

# %% 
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



