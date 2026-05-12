# %%

import numpy as np

# %%


def check_uv_convention(
    file_u_raw, file_v_raw, file_t_raw, umo_var="umo", vmo_var="vmo", t_var="thetao"
):
    """
    Determine, in the RAW file's own coordinate system, where umo/vmo live
    relative to the T-grid. Pick a deep-ocean point far from any boundary.
    """
    # Use raw dim names — don't preprocess. Find the lat/lon variable names
    # by attribute or by shape. For CMIP6 these are usually 'latitude'/'longitude'
    # or 'lat'/'lon' as 2D coords on (j, i) or (y, x).

    ut = file_u_raw[umo_var]
    vt = file_v_raw[vmo_var]
    tt = file_t_raw[t_var]

    # Pick the same logical (i, j) in each file — assumes they share the index space,
    # which CMIP6 mostly guarantees for a single model's umo/vmo/thetao.
    u_lat2d = file_u_raw.coords.get("latitude", file_u_raw.coords.get("lat"))
    u_lon2d = file_u_raw.coords.get("longitude", file_u_raw.coords.get("lon"))
    v_lat2d = file_v_raw.coords.get("latitude", file_v_raw.coords.get("lat"))
    v_lon2d = file_v_raw.coords.get("longitude", file_v_raw.coords.get("lon"))
    t_lat2d = file_t_raw.coords.get("latitude", file_t_raw.coords.get("lat"))
    t_lon2d = file_t_raw.coords.get("longitude", file_t_raw.coords.get("lon"))

    # Pick a deep-ocean point: somewhere mid-grid, mid-latitude.
    j = u_lat2d.shape[0] // 2
    i = u_lat2d.shape[1] // 2

    print(f"At raw index (j={j}, i={i}):")
    print(f"  T center : lat={float(t_lat2d[j,i]):.4f}, lon={float(t_lon2d[j,i]):.4f}")
    print(f"  umo here : lat={float(u_lat2d[j,i]):.4f}, lon={float(u_lon2d[j,i]):.4f}")
    print(f"  vmo here : lat={float(v_lat2d[j,i]):.4f}, lon={float(v_lon2d[j,i]):.4f}")

    # Compute offsets
    du_lat = float(u_lat2d[j, i] - t_lat2d[j, i])
    du_lon = float(u_lon2d[j, i] - t_lon2d[j, i])
    dv_lat = float(v_lat2d[j, i] - t_lat2d[j, i])
    dv_lon = float(v_lon2d[j, i] - t_lon2d[j, i])
    print(f"  umo offset from T: dlat={du_lat:+.4f}, dlon={du_lon:+.4f}")
    print(f"  vmo offset from T: dlat={dv_lat:+.4f}, dlon={dv_lon:+.4f}")

    # Interpret
    if (
        abs(du_lat) < 1e-4
        and abs(du_lon) < 1e-4
        and abs(dv_lat) < 1e-4
        and abs(dv_lon) < 1e-4
    ):
        print("  --> Arakawa-A (or regridded to T-grid)")
    elif (
        abs(du_lon) > 1e-3
        and abs(dv_lat) > 1e-3
        and abs(du_lat) < 1e-4
        and abs(dv_lon) < 1e-4
    ):
        side_u = "east" if du_lon > 0 else "west"
        side_v = "north" if dv_lat > 0 else "south"
        print(f"  --> Arakawa-C. umo at {side_u} T-face. vmo at {side_v} T-face.")
    elif abs(du_lat) > 1e-3 and abs(du_lon) > 1e-3:
        print("  --> Arakawa-B (u and v co-located, offset from T)")
    else:
        print("  --> Unrecognized pattern — inspect manually.")


def check_Arakawa(ui, vi, ti, model):
    # check how the u and the v data are staggered compared to the tracer data

    u = ui.load()
    v = vi.load()
    t = ti.load()

    # get the index that is the middle of y
    mid_t_y_idx = int(len(t.y) / 2)
    x_idx = 0

    mid_t_lat = t.lat.sel(y=mid_t_y_idx, x=x_idx)
    mid_t_lon = t.lon.sel(y=mid_t_y_idx, x=x_idx)

    mid_u_lat = u.lat.sel(y=mid_t_y_idx, x=x_idx)
    mid_u_lon = u.lon.sel(y=mid_t_y_idx, x=x_idx)
    mid_v_lat = v.lat.sel(y=mid_t_y_idx, x=x_idx)
    mid_v_lon = v.lon.sel(y=mid_t_y_idx, x=x_idx)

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
