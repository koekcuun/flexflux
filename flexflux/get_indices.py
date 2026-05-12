# %%

import numpy as np
import pandas as pd
import warnings
from flexflux.coordinates import distance
from flexflux.coordinates import def_latlons
import matplotlib.pyplot as plt

# %%


def select_first_last_point(lat_start, lon_start, dataset):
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

    # array of [y_pos, x_pos] pairs
    tied_positions = np.argwhere((dist == np.nanmin(dist)).values)

    # Map back to original x/y coordinate values
    candidates = [
        (int(filtered.x.values[x_pos]), int(filtered.y.values[y_pos]))
        for y_pos, x_pos in tied_positions
    ]

    # if two cells have the minimum distance, select candidate with the smallest (x,y)
    return min(candidates)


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
            x_1, y_1 = select_first_last_point(lat[0], lon[0], ti)
            indices.loc[i] = [x_1, y_1]
        # for the last cell
        elif i == len(lon) - 1:
            x_1, y_1 = select_first_last_point(lat[-1], lon[-1], ti)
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
                x_2 = len(ti.x) - 1 - indices.iloc[i - 1, 0]
            indices.loc[i] = [x_2, y_2]
            x_1 = x_2
            y_1 = y_2

    # remove consecutive duplicates:
    indices = (
        indices[["Tx", "Ty"]]
        .loc[(indices[["Tx", "Ty"]].shift() != indices[["Tx", "Ty"]]).any(axis=1)]
        .reset_index(drop=True)
    )

    # deal with a closed loop in the transect
    # find duplicates
    duplicates = indices[["Tx", "Ty"]][indices[["Tx", "Ty"]].duplicated(keep=False)]
    if len(duplicates) > 0:
        for txty, group in duplicates.groupby(["Tx", "Ty"]):
            indices_to_drop = []
            original_index = group.index[0]
            duplicate_index = group.index[1]

            # loop is shorter than half the transect
            if duplicate_index - original_index <= len(indices) / 2:
                indices_to_drop = list(range(original_index + 1, duplicate_index))

            elif duplicate_index - original_index > len(indices) / 2:
                if (original_index == 0) & (duplicate_index == len(indices)):
                    print("keep first and last index")
                else:
                    indices_to_drop = list(range(duplicate_index + 1, len(indices)))
                    indices_to_drop.extend(list(range(original_index)))

            indices = indices.drop(indices_to_drop)

    # check for consecutive duplicates again to make sure the middle cell isn't
    # included twice
    indices = (
        indices[["Tx", "Ty"]]
        .loc[(indices[["Tx", "Ty"]].shift() != indices[["Tx", "Ty"]]).any(axis=1)]
        .reset_index(drop=True)
    )

    # remove detours: three consecutive cells forming a U shape
    changed = True
    while changed:
        changed = False
        for i in range(len(indices) - 3):
            Tx0, Ty0 = indices[["Tx", "Ty"]].iloc[i]
            Tx1, Ty1 = indices[["Tx", "Ty"]].iloc[i + 1]
            Tx2, Ty2 = indices[["Tx", "Ty"]].iloc[i + 2]
            Tx3, Ty3 = indices[["Tx", "Ty"]].iloc[i + 3]
            if (Tx1 == Tx0) and (Ty2 == Ty1) and (Tx3 == Tx2) and (Ty3 == Ty0):
                indices = indices.drop(indices.index[[i + 1, i + 2]]).reset_index(
                    drop=True
                )
                changed = True
                break
            if (Ty1 == Ty0) and (Tx2 == Tx1) and (Ty3 == Ty2) and (Tx3 == Tx0):
                indices = indices.drop(indices.index[[i + 1, i + 2]]).reset_index(
                    drop=True
                )
                changed = True
                break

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
        # TODO this section needs an Arakawa A branch
        if i == 0:

            Tx2 = indices.Tx.loc[i + 1]
            Ty2 = indices.Ty.loc[i + 1]
            lat2 = ti.sel(x=Tx2, y=Ty2).lat.item()
            lon2 = ti.sel(x=Tx2, y=Ty2).lon.item()
            # second cell below or above first cell
            if Tx2 == Tx1:  # pure u segment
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
                    ux1 = Tx1 - 1  # left face of cell in x-direction
                    uy1 = Ty1
                elif Ty2 < Ty1:
                    # decrease in y, so transect direction is downwards, uo is directed
                    # to the right of the transect: -uo
                    dir_u = -1
                    dir_v = 0
                    ux1 = Tx1
                    uy1 = Ty1
            # second cell left or right from first cell
            elif Ty2 == Ty1:  # pure v segment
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
                    vx1 = Tx1
                    vy1 = Ty1
                elif Tx2 < Tx1:
                    # decrease in x, so transect is towards the right, so to get vo
                    # to the right (upwards) of the transect: vo
                    dir_u = 0
                    dir_v = 1
                    vx1 = Tx1
                    vy1 = Ty1 - 1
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
                    ux1 = Tx1 - 1  # left face of cell in x-direction
                    uy1 = Ty1
                elif Ty1 < Ty0:
                    # decrease in y, so transect direction is downwards, uo is directed
                    # to the right of the transect: -uo
                    dir_u = -1
                    dir_v = 0
                    ux1 = Tx1
                    uy1 = Ty1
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
                    vx1 = Tx1
                    vy1 = Ty1
                elif Tx1 < Tx0:
                    # decrease in x, so transect is towards the right, so to get vo
                    # to the right (upwards) of the transect: vo
                    dir_u = 0
                    dir_v = 1
                    vx1 = Tx1
                    vy1 = Ty1 - 1  # bottom face of cell in y-direction
        # For all other points in the transect after the first one
        else:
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
    if (indices.iloc[0] == indices.iloc[-1]).all():
        indices = indices.drop(indices.tail(1).index).copy()

    # drop the first index
    # indices = indices.drop(indices.head(1).index).reset_index(drop=True)

    indices_dict = {col: indices[col].to_numpy() for col in indices.columns}

    return indices, indices_dict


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
            u_v = "uv"  # TODO changed as a test
            dir_u = 1
            dir_v = -1
            ux1 = Tx1 - 1
            uy1 = Ty1
            vx1 = Tx1
            vy1 = Ty1
        elif (Ty0 < Ty1) & (Tx1 > Tx2):  # up then left
            u_v = ""  # "uv"
            dir_u = 0  # 1
            dir_v = 0  # 1
            # ux1 = Tx1 - 1  # left face of the cell in x-direction
            # uy1 = Ty1
            # vx1 = Tx1
            # vy1 = Ty1 - 1  # bottom face of the cell in y-direction
        elif (Ty0 > Ty1) & (Tx1 < Tx2):  # down then right
            u_v = ""  # "uv"
            dir_u = 0  # -1
            dir_v = 0  # -1
            # ux1 = Tx1
            # uy1 = Ty1
            # vx1 = Tx1
            # vy1 = Ty1
        elif (Ty0 > Ty1) & (Tx1 > Tx2):  # down then left
            u_v = "uv"  # TODO changed as a test
            dir_u = -1
            dir_v = 1
            ux1 = Tx1
            uy1 = Ty1
            vx1 = Tx1
            vy1 = Ty1 - 1
    elif (Ty0 == Ty1) & (Tx1 == Tx2):  # left/right then up/down (corner)
        dist_x = distance(lat0, lon0, lat1, lon1)
        dist_y = distance(lat1, lon1, lat2, lon2)
        if (Tx0 < Tx1) & (Ty1 < Ty2):  # right then up
            u_v = ""  # "uv"
            dir_u = 0  # 1
            dir_v = 0  # -1
            # ux1 = Tx1 - 1  # left face of the cell in x-direction
            # uy1 = Ty1
            # vx1 = Tx1
            # vy1 = Ty1
        elif (Tx0 > Tx1) & (Ty1 < Ty2):  # left then up
            u_v = "uv"  # TODO changed to test
            dir_u = 1
            dir_v = 1
            ux1 = Tx1 - 1
            uy1 = Ty1
            vx1 = Tx1
            vy1 = Ty1 - 1
        elif (Tx0 < Tx1) & (Ty1 > Ty2):  # right then down
            u_v = "uv"  # TODO changed to test
            dir_u = -1
            dir_v = -1
            ux1 = Tx1
            uy1 = Ty1
            vx1 = Tx1
            vy1 = Ty1
        elif (Tx0 > Tx1) & (Ty1 > Ty2):  # left then down
            u_v = ""  # "uv"
            dir_u = 0  # -1
            dir_v = 0  # 1
            # ux1 = Tx1
            # uy1 = Ty1
            # vx1 = Tx1
            # vy1 = Ty1 - 1  # bottom face of the cell in y-direction
    elif Tx0 == Tx1 == Tx2:  # up/down then up/down (pure u segment)
        dist_x = 0
        dist_y = distance(lat0, lon0, lat2, lon2) / 2
        u_v = "u"
        if Ty0 < Ty2:  # up then up
            dir_u = 1
            dir_v = 0
            ux1 = Tx1 - 1  # left face of the cell in x-direction
            uy1 = Ty1
        # case ↓
        elif Ty0 > Ty2:  # down then down
            dir_u = -1
            dir_v = 0
            ux1 = Tx1
            uy1 = Ty1
    elif Ty0 == Ty1 == Ty2:  # left/right then left/right (pure v segment)
        dist_x = distance(lat0, lon0, lat2, lon2) / 2
        dist_y = 0
        u_v = "v"
        if Tx0 < Tx2:  # right then right
            dir_u = 0
            dir_v = -1
            vx1 = Tx1
            vy1 = Ty1
        if Tx0 > Tx2:  # left then left
            dir_u = 0
            dir_v = 1
            vx1 = Tx1
            vy1 = Ty1 - 1  # bottom face of cell in y-direction

    return (ux1, uy1, vx1, vy1, u_v, dir_u, dir_v, dist_x, dist_y)


def gridselection_plot(
    plotting_ds,
    plotting_var,
    indices,
    model,
    strait,
    file_u,
    file_v,
    u_transports,
    v_transports,
    lev=False,
    time=False,
    box_bounds=None,
):

    fig, ax = plt.subplots(dpi=300)

    x_pad = (min(indices.Tx - 4), max(indices.Tx + 4))
    y_pad = (min(indices.Ty - 4), max(indices.Ty + 4))

    def select_data(ds):
        if lev:
            ds = ds.isel(lev=lev)
        else:
            if "lev" in ds.coords:
                ds = ds.sum("lev")

        if time:
            ds = ds.isel(time=time)
        else:
            if "time" in ds.coords:
                ds = ds.mean(dim="time")

        return ds

    ds_sub = select_data(plotting_ds).sel(x=slice(*x_pad), y=slice(*y_pad))

    # including gridcell boundaries
    im = ax.pcolormesh(
        ds_sub.lon,
        ds_sub.lat,
        ds_sub[plotting_var],
        shading="nearest",
        edgecolors="xkcd:dark grey",
        linewidth=0.3,
        zorder=2,
    )

    # set x markers in the cells with no data, these are the "land" cells
    for y in ds_sub.y.values:
        for x in ds_sub.x.values:
            if ~(select_data(plotting_ds)[plotting_var].sel(y=y, x=x).notnull().data):
                cell_lon = float(ds_sub.lon.sel(x=x, y=y))
                cell_lat = float(ds_sub.lat.sel(x=x, y=y))
                ax.scatter(
                    cell_lon,
                    cell_lat,
                    c="xkcd:red",
                    alpha=0.5,
                    s=30,
                    marker="x",
                    zorder=3,
                )

    # set the scale for the quivers
    if not (u_transports.isnull().all() and v_transports.isnull().all()):
        u_max = abs(select_data(u_transports)).max().values
        v_max = abs(select_data(v_transports)).max().values
        max_transport = max(u_max, v_max)  # Get the maximum value for scaling
        scale = max_transport / 3 if max_transport > 0 else None
    else:
        scale = None

    for i, section in indices.iterrows():
        lon = ds_sub.lon.sel(x=section.Tx, y=section.Ty)
        lat = ds_sub.lat.sel(x=section.Tx, y=section.Ty)
        ax.scatter(lon, lat, c="xkcd:strawberry", s=5, zorder=6)

        if section.u_v:
            if "u" in section.u_v:
                u_lon = file_u.lon.sel(x=section.ux, y=section.uy)
                u_lat = file_u.lat.sel(x=section.ux, y=section.uy)
                # The plotting doesnt depend on Arakawa grid type
                ax.scatter(u_lon, u_lat, c="xkcd:dark teal", s=30, marker="_", zorder=6)
                transport_cell = select_data(u_transports).sel(cell_selection=i)

                ax.quiver(
                    u_lon,
                    u_lat,
                    transport_cell * section.dir_u,
                    0,
                    scale_units="xy",
                    scale=scale,
                    color="xkcd:blue green",
                    zorder=5,
                )

            if "v" in section.u_v:
                v_lon = file_v.lon.sel(x=section.vx, y=section.vy)
                v_lat = file_v.lat.sel(x=section.vx, y=section.vy)
                ax.scatter(v_lon, v_lat, c="xkcd:dark teal", s=30, marker="_", zorder=6)
                transport_cell = select_data(v_transports).sel(cell_selection=i)
                color = "xkcd:blue green"

                ax.quiver(
                    v_lon,
                    v_lat,
                    0,
                    transport_cell * section.dir_v,
                    scale_units="xy",
                    scale=scale,
                    color=color,
                    zorder=5,
                )

    start_lon = ds_sub.lon.sel(x=indices.loc[0].Tx, y=indices.loc[0].Ty)
    start_lat = ds_sub.lat.sel(x=indices.loc[0].Tx, y=indices.loc[0].Ty)
    ax.scatter(start_lon, start_lat, c="xkcd:dodger blue", s=5, zorder=6)
    mid_lat = (ds_sub.lat.min().item() + ds_sub.lat.max().item()) / 2
    ax.set_aspect(1 / np.cos(np.radians(mid_lat)))
    ax.set_xlabel("longitude (x / u)")
    ax.set_ylabel("latitude (y / v)")
    ax.set_title(f"gridcells selected {model} {strait}")

    plt.colorbar(im, ax=ax).ax.set_ylabel(
        f"{plotting_ds[plotting_var].long_name} [{plotting_ds[plotting_var].units}]"
    )

    plt.show()


# %%
