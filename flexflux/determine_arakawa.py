#%%

import numpy as np

#%%

def check_Arakawa(ui, vi, ti, model):
    # check how the u and the v data are staggered compared to the tracer data

    u = ui.load()
    v = vi.load()
    t = ti.load()

    # get the index that is the middle of y
    mid_t_y_idx = int(len(t.y) / 2)
    x_idx = 0
    
    mid_t_lat = t.lat.sel(y = mid_t_y_idx, x = x_idx)
    mid_t_lon = t.lon.sel(y = mid_t_y_idx, x = x_idx)

    mid_u_lat = u.lat.sel(y = mid_t_y_idx, x = x_idx)
    mid_u_lon = u.lon.sel(y = mid_t_y_idx, x = x_idx)
    mid_v_lat = v.lat.sel(y = mid_t_y_idx, x = x_idx)
    mid_v_lon = v.lon.sel(y = mid_t_y_idx, x = x_idx)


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
    elif (
        np.isclose(mid_u_lat, mid_t_lat)
        and np.isclose(mid_u_lat, mid_v_lat)
        and ~np.isclose(mid_u_lon, mid_t_lon)
        and ~np.isclose(mid_u_lon, mid_v_lon)
    ):
        grid = "Arakawa-E"

    else:
        raise ValueError("Grid not recognized; please check manually.")

    return grid