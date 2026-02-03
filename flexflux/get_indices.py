#%%

import numpy as np
import pandas as pd
import warnings
from flexflux.coordinates import distance
from flexflux.coordinates import def_latlons
import matplotlib.pyplot as plt

#%%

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
                x_2 = len(ti.x) - 1 - indices[i - 1, 0]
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
    indices = indices.drop(indices.head(1).index).reset_index(drop=True)
    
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

def gridselection_plot(t_sub,
                       t_var,
                       u_sub,
                       u_var,
                       indices,
                       model, 
                       strait,
                       u_transports = '',
                       v_transports = '',
                       arrows = False,
                       lev = False,
                       time = False):
    
    fig, ax = plt.subplots(dpi=300)
    
    x_range = (min(indices.Tx - 4), max(indices.Tx + 4))
    y_range = (min(indices.Ty - 4), max(indices.Ty + 4))
    
    if lev:
        if time:
            def select_data (ds):
                return ds.isel(lev = lev).isel(time = time)
        else:
            def select_data (ds):
                return ds.isel(lev = lev).mean(dim = 'time')
    else:
        if time:
            def select_data (ds):
                return ds.sum('lev').isel(time = time)
        else:
            def select_data (ds):
                return ds.sum('lev').mean('time')
    
    im = select_data(u_sub)[u_var].plot(add_colorbar = False)
    plt.colorbar(im).ax.set_ylabel(f'{u_sub.umo.long_name} [{u_sub.umo.units}]')
    
    for y in range(*y_range):
        ax.axhline(y + 0.5, c="xkcd:dark", alpha=0.2)
    for x in range(*x_range):
        ax.axvline(x + 0.5, c="xkcd:dark", alpha=0.2)
    
    for y in t_sub.y:
        for x in t_sub.x:
            if ~(t_sub.thetao.isel(time=0, lev=0).sel(y=y, x=x).notnull().data):
                ax.scatter(x, y, c="xkcd:red", alpha=0.5, s=30, marker = 'x')
    
    if arrows:
        if not (u_transports.isnull().all() and v_transports.isnull().all()):
            u_max = abs(select_data(u_transports)).max().values
            v_max = abs(select_data(v_transports)).max().values
            max_transport = max(u_max, v_max)  # Get the maximum value for scaling
            scale = max_transport / 3 if max_transport > 0 else None 
        else:
            scale = None
    
    if arrows == 'centered':
        add_x = 0
        add_y = 0
    else: 
        add_x = 0.5
        add_y = 0.5
        
    for i, section in indices.iterrows():
        ax.scatter(section.Tx, section.Ty, c="xkcd:strawberry", s=5)
        if "u" in section.u_v:
            # The plotting doesnt depend on Arakawa grid type
            
            ax.plot(
                [section.Tx + 0.5 * section.dir_u, section.Tx + 0.5 * section.dir_u],
                [section.Ty - 0.5, section.Ty + 0.5],
                c="black",
                )
            if arrows:
                transport_cell = select_data(u_transports).sel(cell_selection = i)                
                color = 'xkcd:blue green'
                    
                ax.quiver(section.Tx + add_x, section.Ty,
                    transport_cell * section.dir_u,
                    0,
                    scale_units = "xy",
                    scale=scale,
                    color=color,
                    )
            else:
                ax.plot(
                    [section.Tx, section.Tx + 0.5 * section.dir_u],
                    [section.Ty, section.Ty],
                    c="xkcd:strawberry",
                    )
    
        if "v" in section.u_v:
            ax.plot(
                [section.Tx - 0.5, section.Tx + 0.5],
                [section.Ty + 0.5 * section.dir_v, section.Ty + 0.5 * section.dir_v],
                c="black",
                )
            if arrows:
                transport_cell = select_data(v_transports).sel(cell_selection = i)
                color = 'xkcd:blue green'
                
                ax.quiver(section.Tx, section.Ty - add_y,
                    0,
                    transport_cell * section.dir_v,
                    scale_units="xy",
                    scale=scale,
                    color=color,
                    )
                
            else:
                ax.plot(
                    [section.Tx, section.Tx],
                    [section.Ty, section.Ty + 0.5 * section.dir_v],
                    c="xkcd:strawberry",
                    )
    ax.scatter(indices.loc[0].Tx, indices.loc[0].Ty, c="xkcd:dodger blue", s=5, zorder=10)
    ax.set_aspect(1)
    ax.set_xlabel("x (u)")
    ax.set_ylabel("y (v)")
    ax.set_title(f"gridcells selected {model} {strait}")
    
    plt.show()