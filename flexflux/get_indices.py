# %%
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# %% # dicts with settings
# The corners are only 'active' in half of the stagger orientations
# cell selection for u and v is dependent on arakawa stagger
# dir_u and dir_v are the signs of the u and v transport
# dux and dvy are the shifts from Tx, so ux = Tx + dux, vy = Tx + dvy
# ux is always Tx, vy is always Ty
active_corners = {
    # up_then_right is active in North-East and North-West stagger
    "up_then_right": {
        "dir_u": +1,
        "dir_v": -1,
        "North-East": {"dux": -1, "dvy": 0},
        "North-West": {"dux": 0, "dvy": 0},
    },
    # up_then_left is active in South-West and South-East stagger
    "up_then_left": {
        "dir_u": +1,
        "dir_v": +1,
        "South-West": {"dux": +1, "dvy": +1},
        "South-East": {"dux": 0, "dvy": +1},
    },
    # down_then_right is active in South-West and South-East stagger
    "down_then_right": {
        "dir_u": -1,
        "dir_v": -1,
        "South-West": {"dux": 0, "dvy": 0},
        "South-East": {"dux": -1, "dvy": 0},
    },
    # down_then_left is active in North-East and North-West stagger
    "down_then_left": {
        "dir_u": -1,
        "dir_v": +1,
        "North-East": {"dux": 0, "dvy": -1},
        "North-West": {"dux": -1, "dvy": -1},
    },
    # right_then_up is active in South-West and South-East stagger
    "right_then_up": {
        "dir_u": +1,
        "dir_v": -1,
        "South-West": {"dux": +1, "dvy": 0},
        "South-East": {"dux": 0, "dvy": 0},
    },
    # left_then_up is active in North-East and North-West stagger
    "left_then_up": {
        "dir_u": +1,
        "dir_v": +1,
        "North-East": {"dux": -1, "dvy": -1},
        "North-West": {"dux": 0, "dvy": -1},
    },
    # rigth_then_down is active in North-East and North-West stagger
    "right_then_down": {
        "dir_u": -1,
        "dir_v": -1,
        "North-East": {"dux": 0, "dvy": 0},
        "North-West": {"dux": +1, "dvy": 0},
    },
    # left_then_down is active in South-West and South-East stagger
    "left_then_down": {
        "dir_u": -1,
        "dir_v": +1,
        "South-West": {"dux": 0, "dvy": +1},
        "South-East": {"dux": -1, "dvy": +1},
    },
}


def find_x_direction(Tx_from, Tx_to):
    if Tx_to > Tx_from:
        # increase in x:
        direction = "right"
        direction_info = {
            "u_v": "v",
            "dir_v": -1,
            "dir_u": 0,
            "North-East": {"dux": 0, "dvy": 0},
            "South-East": {"dux": 0, "dvy": 0},
            "South-West": {"dux": 0, "dvy": 0},
        }
    elif Tx_to < Tx_from:
        # decrease in x:
        direction = "left"
        direction_info = {
            "u_v": "v",
            "dir_v": +1,
            "dir_u": 0,
            "North-East": {"dux": 0, "dvy": -1},
            "South-East": {"dux": 0, "dvy": +1},
            "South-West": {"dux": 0, "dvy": +1},
        }
    return direction, direction_info


def find_y_direction(Ty_from, Ty_to):
    if Ty_to > Ty_from:
        # increase in y:
        direction = "up"
        direction_info = {
            "u_v": "u",
            "dir_v": 0,
            "dir_u": +1,
            "South-East": {"dux": 0, "dvy": 0},
            "North-East": {"dux": -1, "dvy": 0},
            "South-West": {"dux": +1, "dvy": 0},
        }
    elif Ty_to < Ty_from:
        # decrease in y:
        direction = "down"
        direction_info = {
            "u_v": "u",
            "dir_u": -1,
            "dir_v": 0,
            "South-East": {"dux": -1, "dvy": 0},
            "North-East": {"dux": 0, "dvy": 0},
            "South-West": {"dux": 0, "dvy": 0},
        }
    return direction, direction_info


inactive_corners = {
    # up_then_right is inactive in South-West and South-East stagger
    "up_then_right": {
        "South-West": {"dux": +1, "dvy": 0},
        "South-East": {"dux": 0, "dvy": 0},
    },
    # up_then_left is inactive in North-East and North-West stagger
    "up_then_left": {
        "North-East": {"dux": -1, "dvy": -1},
        "North-West": {"dux": 0, "dvy": -1},
    },
    # down_then_right is inactive in North-East and North-West stagger
    "down_then_right": {
        "North-East": {"dux": 0, "dvy": 0},
        "North-West": {"dux": +1, "dvy": 0},
    },
    # down_then_left is inactive in South-West and South-East stagger
    "down_then_left": {
        "South-West": {"dux": 0, "dvy": 0},
        "South-East": {"dux": -1, "dvy": +1},
    },
    # right_then_up is inactive in North-East and North-West stagger
    "right_then_up": {
        "North-East": {"dux": -1, "dvy": 0},
        "North-West": {"dux": 0, "dvy": 0},
    },
    # left_then_up is inactive in South-West and South-East stagger
    "left_then_up": {
        "South-West": {"dux": +1, "dvy": +1},
        "South-East": {"dux": 0, "dvy": +1},
    },
    # right_then_down is inactive in South-West and South-East stagger
    "right_then_down": {
        "South-West": {"dux": 0, "dvy": 0},
        "South-East": {"dux": -1, "dvy": 0},
    },
    # left_then_down is inactive in North-East and North-West stagger
    "left_then_down": {
        "North-East": {"dux": 0, "dvy": -1},
        "North-West": {"dux": +1, "dvy": -1},
    },
}

# %% functions


def get_uv_indices(ti, strait, coords, Arakawa_grid, stagger):
    """
    Main function to return the u and v indices
    Helper functions:
    - get_tx_ty_indices                 # from given coordinates, obtain the tracer indices
    - distance                          # get the distance between two lat/lon pairs
    - get_uv_indices_Arakawa_A_B_or_C   # the actual function that obtains the u/v indices

    For now only works on Arakawa-C grids
    """

    # TODO the function still needs an Arakawa-A and Arakawa-B branch
    if Arakawa_grid != "Arakawa-C":
        raise ValueError(
            f"Only Arakawa-C grids are supported for now, got {Arakawa_grid}"
        )

    # from given coordinates, obtain the tracer indices
    indices = get_tx_ty_indices(ti, strait, coords)

    # add columns for all the new variables to add to tx and ty
    new_columns = [
        "ux",
        "uy",
        "vx",
        "vy",
        "lat",
        "lon",
        "dir_u",
        "dir_v",
        "dist_x",
        "dist_y",
    ]
    indices = indices.reindex(columns=indices.columns.tolist() + new_columns)
    indices.insert(8, "u_v", "")

    indices = indices.reset_index(drop=True)

    # loop trough the indices list and obtain ux, uy, vx and vy from tx and ty
    for i in range(len(indices)):
        # print(i)
        Tx1 = indices.Tx.loc[i]
        Ty1 = indices.Ty.loc[i]
        lat1 = ti.sel(x=Tx1, y=Ty1).lat.item()
        lon1 = ti.sel(x=Tx1, y=Ty1).lon.item()

        # For the first and last point in the transect only
        # (never a corner, because only two cells)
        if i == 0 or i == len(indices) - 1:
            # first point
            if i == 0:
                Tx_from = Tx1
                Ty_from = Ty1
                Tx_to = indices.Tx.loc[i + 1]
                Ty_to = indices.Ty.loc[i + 1]

                lat_from = lat1
                lon_from = lon1
                lat_to = ti.sel(x=Tx_to, y=Ty_to).lat.item()
                lon_to = ti.sel(x=Tx_to, y=Ty_to).lon.item()

            # final point
            elif i == len(indices) - 1:
                Tx_from = indices.Tx.loc[i - 1]
                Ty_from = indices.Ty.loc[i - 1]
                Tx_to = Tx1
                Ty_to = Ty1

                lat_from = ti.sel(x=Tx_from, y=Ty_from).lat.item()
                lon_from = ti.sel(x=Tx_from, y=Ty_from).lon.item()
                lat_to = lat1
                lon_to = lon1

            # Because we don't have a previous/ next cell, we assume the distance
            # from the cell center to the beginning of the transect is half the
            # distance from the cell to the next/previous cell
            dist_x = distance(lat_from, lon_from, lat_to, lon_to) / 2
            dist_y = distance(lat_from, lon_from, lat_to, lon_to) / 2

            # find the x or y direction from the indices pairs
            direction, direction_info = find_direction(
                Tx_from, Ty_from, Tx_to, Ty_to
            )

            # dux and dvy are the shifts from Tx, so ux = Tx + dux, vy = Tx + dvy
            if direction in ["up", "down"]:
                dist_x = 0
                vy1 = Ty1
                ux1 = Tx1 + direction_info[stagger]["dux"]

            elif direction in ["left", "right"]:
                dist_y = 0
                vy1 = Ty1 + direction_info[stagger]["dvy"]
                ux1 = Tx1

            # dir_u and dir_v are the signs of the u and v transport
            u_v = direction_info["u_v"]
            dir_v = direction_info["dir_v"]
            dir_u = direction_info["dir_u"]

            # ux is always Tx, vy is always Ty
            uy1 = Ty1
            vx1 = Tx1

        # For all other points that are not the first or the last one
        else:
            (ux1, uy1, vx1, vy1, u_v, dir_u, dir_v, dist_x, dist_y) = (
                get_uv_indices_Arakawa_A_B_or_C(
                    Arakawa_grid, stagger, indices, i, Tx1, Ty1, lat1, lon1, ti
                )
            )

        # Add the information to the row of indices matching Tx1, Ty1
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

    # make sure the dataset contains ints
    indices[["ux", "uy", "vx", "vy", "dir_u", "dir_v"]] = indices[
        ["ux", "uy", "vx", "vy", "dir_u", "dir_v"]
    ].astype(int)

    # if first and last point of indices are the same:
    if (indices.iloc[0] == indices.iloc[-1]).all():
        indices = indices.drop(indices.tail(1).index).copy()

    return indices


def get_tx_ty_indices(ti, strait, coords, res=0.1):
    """
    Obtain the T indices of the cells located on any lat-lon stransect
    Helper functions:
        def_latlons             # create a list of latitudes and longitudes of the indices
        distance                # calculate the distance between two points
        select_first_last_point # select x and y index of the first point and the last point
        select_next_points      # select the indices of all the points in between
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

            # check if the last point connects to the previous point
            x_0, y_0 = indices.loc[i - 1]

            # if the point doesn't connect, add either the horizontal or the
            # vertical neighbouring cell, dependent on which is closest to the transect
            if abs(x_1 - x_0) == 1 and abs(y_1 - y_0) == 1:
                hor_neighbor = ti.sel(x=x_1 - (x_1 - x_0), y=y_1)
                vert_neighbor = ti.sel(x=x_1, y=y_1 - (y_1 - y_0))

                d_hor = distance(
                    lat[i], lon[i], hor_neighbor.lat, hor_neighbor.lon
                )
                d_vert = distance(
                    lat[i], lon[i], vert_neighbor.lat, vert_neighbor.lon
                )

                if d_hor < d_vert:
                    x_add = int(hor_neighbor.x.item())
                    y_add = int(hor_neighbor.y.item())
                else:
                    x_add = int(vert_neighbor.x.item())
                    y_add = int(vert_neighbor.y.item())
                indices.loc[i] = [x_add, y_add]
                indices.loc[i + 1] = [x_1, y_1]
            else:
                indices.loc[i] = [x_1, y_1]

        # for any other cell that is not the first or the last cell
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
        .loc[
            (indices[["Tx", "Ty"]].shift() != indices[["Tx", "Ty"]]).any(
                axis=1
            )
        ]
        .reset_index(drop=True)
    )

    # deal with a closed loop in the transect
    # find non-consecutive duplicates
    duplicates = indices[["Tx", "Ty"]][
        indices[["Tx", "Ty"]].duplicated(keep=False)
    ]
    if len(duplicates) > 0:
        for txty, group in duplicates.groupby(["Tx", "Ty"]):
            indices_to_drop = []
            original_index = group.index[0]
            duplicate_index = group.index[1]

            # loop is shorter than half the transect
            if duplicate_index - original_index <= len(indices) / 2:
                indices_to_drop = list(
                    range(original_index + 1, duplicate_index)
                )

            elif duplicate_index - original_index > len(indices) / 2:
                if (original_index == 0) & (duplicate_index == len(indices)):
                    print("keep first and last index")
                else:
                    indices_to_drop = list(
                        range(duplicate_index + 1, len(indices))
                    )
                    indices_to_drop.extend(list(range(original_index)))

            indices = indices.drop(indices_to_drop)

    # check for consecutive duplicates again to make sure the middle cell isn't
    # included twice
    indices = (
        indices[["Tx", "Ty"]]
        .loc[
            (indices[["Tx", "Ty"]].shift() != indices[["Tx", "Ty"]]).any(
                axis=1
            )
        ]
        .reset_index(drop=True)
    )

    # make sure the transect is actually a transect, not a single cell
    if indices.shape[0] <= 1:
        raise ValueError(
            "Transect contains only a single grid cell, so flow direction is undefined"
            + " - try making it longer."
        )

    return indices


def def_latlons(strait, coords, res=0.1):
    """Run generate_indices() on latlon coordinates, either from a predefined strait
    or from coordinates provided by the user.
    """
    # use a resolution of 0.1 always to not miss any cells
    lat_list = []
    lon_list = []
    for coords_section in coords:
        lon_diff = np.abs(coords_section[1] - coords_section[3])
        lat_diff = np.abs(coords_section[0] - coords_section[2])
        if lon_diff >= lat_diff:
            # transect primarily along the longitude axis
            # generate a range of longitudes with a step size of the resolution, match the
            # latitudes
            lons_temp = np.linspace(
                coords_section[1], coords_section[3], int(lon_diff / res) + 1
            )
            lats_temp = np.linspace(
                coords_section[0], coords_section[2], len(lons_temp)
            )
        else:
            # transect primarily along the latitude axis
            # generate a range of latitudes with a step size of the resolution, match the
            # longitudes
            lats_temp = np.linspace(
                coords_section[0], coords_section[2], int(lat_diff / res) + 1
            )
            lons_temp = np.linspace(
                coords_section[1], coords_section[3], len(lats_temp)
            )

        lat_list.append(lats_temp)
        lon_list.append(lons_temp)
    lat = np.concatenate(lat_list)
    lon = np.concatenate(lon_list)
    return lat, lon


def distance(lat1, lon1, lat2, lon2):
    """
    Distance calculation as used in
    great_circle_calculator.great_circle_calculator.distance_between_points
    lat1, lon1 : reference lat and lon (float)
    lat2. lon2 : lat(s) and lon(s) to which the distance should be calculated (float / array)

    Returns distance in kilometers (float / array)
    """

    R = 6371
    lat1r = np.radians(lat1)
    lon1r = np.radians(lon1)
    lat2r = np.radians(lat2)
    lon2r = np.radians(lon2)
    d_lat, d_lon = lat2r - lat1r, lon2r - lon1r
    a = (
        np.sin(d_lat / 2) ** 2
        + np.cos(lat1r) * np.cos(lat2r) * np.sin(d_lon / 2) ** 2
    )
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    dist = R * c
    return dist


def get_corner(Tx0, Ty0, Tx1, Ty1, Tx2, Ty2):
    # up/down then left/right
    if Tx0 == Tx1 and Ty1 == Ty2:
        vertical, direction_info = find_y_direction(Ty0, Ty1)
        horizontal, direction_info = find_x_direction(Tx1, Tx2)
        return f"{vertical}_then_{horizontal}"
    # left/right then up/down (corner)
    elif Ty0 == Ty1 and Tx1 == Tx2:
        horizontal, direction_info = find_x_direction(Tx0, Tx1)
        vertical, direction_info = find_y_direction(Ty1, Ty2)
        return f"{horizontal}_then_{vertical}"

    return None


def find_direction(Tx_from, Ty_from, Tx_to, Ty_to):
    # up/down (x doesn't change)
    if Tx_from == Tx_to:
        direction, direction_info = find_y_direction(Ty_from, Ty_to)
    # right/left (y doesn't change)
    elif Ty_from == Ty_to:  # pure v segment
        direction, direction_info = find_x_direction(Tx_from, Tx_to)

    return direction, direction_info


def select_first_last_point(lat_start, lon_start, dataset):
    """
    Selection of the nearest gridpoint within a selection window of 1 degree
    around a point on a line.

    """

    # selection window
    delta = 1

    # filter the dataset based on the selection window
    selection = dataset.where(
        (dataset.lat > (lat_start - delta))
        & (dataset.lat < (lat_start + delta))
        & (dataset.lon > (lon_start - delta))
        & (dataset.lon < (lon_start + delta)),
        drop=True,
    )

    # use the distance function to calculate distances
    dist = distance(lat_start, lon_start, selection.lat, selection.lon)

    if np.all(np.isnan(dist)):
        print("selection window doesn’t contain any valid points")
        return None, None

    # array of the positions of the smallest distances
    min_positions = np.argwhere((dist == np.nanmin(dist)).values)

    # array of the x and y of the smalles distances
    min_xy = []
    for y_pos, x_pos in min_positions:
        x = selection.x.values[x_pos]
        y = selection.y.values[y_pos]
        min_xy.append((x, y))

    # if multiple cells have the minimum distance, select smallest (x,y)
    return min(min_xy)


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


def get_uv_indices_Arakawa_A_B_or_C(
    Arakawa_grid, stagger, indices, i, Tx1, Ty1, lat1, lon1, ti
):
    """
    Helper functions:
    - get_corner        # finds which corner based on Tcell 0, Tcell 1 and Tcell 2
    - distance          #
    - find_direction    #
    """

    # u_transport, v_transport,
    Tx0 = indices.Tx.loc[i - 1]
    Ty0 = indices.Ty.loc[i - 1]
    Tx2 = indices.Tx.loc[i + 1]
    Ty2 = indices.Ty.loc[i + 1]
    lat0 = ti.sel(x=Tx0, y=Ty0).lat.item()
    lon0 = ti.sel(x=Tx0, y=Ty0).lon.item()
    lat2 = ti.sel(x=Tx2, y=Ty2).lat.item()
    lon2 = ti.sel(x=Tx2, y=Ty2).lon.item()

    # defaults
    ux1 = Tx1
    uy1 = Ty1
    vx1 = Tx1
    vy1 = Ty1
    u_v = ""
    dir_u = 0
    dir_v = 0
    dist_x = 0
    dist_y = 0

    if Arakawa_grid == "Arakawa-A":
        return (ux1, uy1, vx1, vy1, u_v, dir_u, dir_v, dist_x, dist_y)

    elif Arakawa_grid in ["Arakawa-B", "Arakawa-C"]:
        # TODO the function still needs an Arakawa-B branch, and the A branch needs to be checked
        if Arakawa_grid != "Arakawa-C":
            raise ValueError(
                f"Only Arakawa-C grids are supported for now, got {Arakawa_grid}"
            )

        corner = get_corner(Tx0, Ty0, Tx1, Ty1, Tx2, Ty2)

        if corner is not None:
            if (Tx0 == Tx1) & (Ty1 == Ty2):  # up/down then left/right
                dist_x = distance(lat1, lon1, lat2, lon2)
                dist_y = distance(lat0, lon0, lat1, lon1)
            elif (Ty0 == Ty1) & (
                Tx1 == Tx2
            ):  # left/right then up/down (corner)
                dist_x = distance(lat0, lon0, lat1, lon1)
                dist_y = distance(lat1, lon1, lat2, lon2)

            if stagger in active_corners[corner]:
                u_v = "uv"
                dir_u = active_corners[corner]["dir_u"]
                dir_v = active_corners[corner]["dir_v"]
                ux1 = Tx1 + active_corners[corner][stagger]["dux"]
                uy1 = Ty1
                vx1 = Tx1
                vy1 = Ty1 + active_corners[corner][stagger]["dvy"]

            elif stagger in inactive_corners[corner]:
                u_v = ""
                dir_u = 0
                dir_v = 0
                ux1 = Tx1 + inactive_corners[corner][stagger]["dux"]
                uy1 = Ty1
                vx1 = Tx1
                vy1 = Ty1 + inactive_corners[corner][stagger]["dvy"]
            else:
                print("something goes wrong in the corner selection")

        # if corner is None, the section is straight
        else:
            Tx_from = Tx0
            Ty_from = Ty0
            Tx_to = Tx2
            Ty_to = Ty2

            lat_from = lat0
            lon_from = lon0
            lat_to = lat2
            lon_to = lon2

            # TODO something with these distances
            dist_x = distance(lat_from, lon_from, lat_to, lon_to) / 2
            dist_y = distance(lat_from, lon_from, lat_to, lon_to) / 2

            direction, direction_info = find_direction(
                Tx_from, Ty_from, Tx_to, Ty_to
            )

            if direction in ["up", "down"]:
                dist_x = 0
                vy1 = Ty1
                ux1 = Tx1 + direction_info[stagger]["dux"]

            elif direction in ["left", "right"]:
                dist_y = 0
                vy1 = Ty1 + direction_info[stagger]["dvy"]
                ux1 = Tx1

            u_v = direction_info["u_v"]
            dir_v = direction_info["dir_v"]
            dir_u = direction_info["dir_u"]

            uy1 = Ty1
            vx1 = Tx1

        return (ux1, uy1, vx1, vy1, u_v, dir_u, dir_v, dist_x, dist_y)

    else:
        raise ValueError(f"{Arakawa_grid} unknown")


def split_indices(indices, split_coords, names=None):
    """
    Cut the indices of one long transects into separate sections
    that do not overlap
    """
    split_rows = []
    for lat, lon in split_coords:
        dist = distance(lat, lon, indices["lat"].values, indices["lon"].values)
        split_rows.append(int(np.argmin(dist)))

        # TODO deal with this, so that the order doesnt matter
        if sorted(split_rows) != split_rows:
            raise ValueError(
                "Split_coords are not in the same order as the transect"
            )

    if names is None:
        names = []
        for i in range(len(split_rows) + 1):
            names.append(f"section_{i}")
    if len(names) != len(split_rows) + 1:
        raise ValueError("incorrect amount of names provided")

    sections = {}
    start = 0

    for i, row_nr in enumerate(split_rows + [len(indices) - 1]):
        name = names[i]
        section = indices.iloc[start : row_nr + 1].copy()
        start = row_nr + 1

        last_cell = section.iloc[-1]
        if last_cell["u_v"] == "uv" and row_nr < len(indices) - 1:
            previous = section.iloc[-2]

            first_row = last_cell.copy()
            second_row = last_cell.copy()

            keep_u_first = (
                previous["Ty"] != last_cell["Ty"]
            )  # arrived vertically
            if keep_u_first:
                first_row["u_v"] = "u"
                second_row["u_v"] = "v"
            else:
                first_row["u_v"] = "v"
                second_row["u_v"] = "u"

            for side, keeps_u in [
                (first_row, keep_u_first),
                (second_row, not keep_u_first),
            ]:
                if keeps_u:
                    side["dir_v"] = 0
                    side["dist_x"] = 0
                else:
                    side["dir_u"] = 0
                    side["dist_y"] = 0

            section.iloc[-1] = first_row
            indices = indices.copy()
            indices.iloc[row_nr] = second_row
            start = row_nr  # next section starts in the same cell

        sections[name] = section.reset_index(drop=True)

    return sections


def gridselection_plot(
    plotting_ds,
    plotting_var,
    indices,
    model,
    strait,
    u_sub,
    v_sub,
    u_transports,
    v_transports,
    x_padding,
    y_padding,
    lev=False,
    select_time=False,
    box_bounds=None,
):

    fig, ax = plt.subplots(dpi=300)
    x_pad = (min(indices.Tx - x_padding), max(indices.Tx + x_padding))
    y_pad = (min(indices.Ty - y_padding), max(indices.Ty + y_padding))

    def select_data(ds):
        if lev:
            ds = ds.isel(lev=lev)
        else:
            if "lev" in ds.coords:
                ds = ds.sum("lev")

        if select_time:
            ds = ds.isel(time=select_time)
        else:
            if "time" in ds.coords:
                ds = ds.mean(dim="time")

        return ds

    ds_sub = select_data(plotting_ds).sel(x=slice(*x_pad), y=slice(*y_pad))

    cmap = mpl.colors.ListedColormap(
        mpl.colormaps["Greys"](np.linspace(0, 0.8, 256))
    )
    cmap.set_bad("black")

    # including gridcell boundaries
    im = ax.pcolormesh(
        ds_sub.lon,
        ds_sub.lat,
        ds_sub[plotting_var],
        shading="nearest",
        edgecolors="xkcd:dark grey",
        linewidth=0.3,
        zorder=2,
        cmap=cmap,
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
        t_point = ds_sub.sel(x=section.Tx, y=section.Ty)
        ax.scatter(
            t_point.lon, t_point.lat, c="xkcd:fire engine red", s=5, zorder=8
        )

        if section.u_v:
            if "u" in section.u_v:
                # for plotting the u-adge of the cell, which runs vertically trough the u-point
                # start and endpoint are at the same y-level as v_points below and above
                u_point = u_sub.sel(x=section.ux, y=section.uy)
                u_lon = u_point.lon
                u_lat = u_point.lat
                v_upper = v_sub.sel(x=section.Tx, y=section.Ty)
                v_lower = v_sub.sel(x=section.Tx, y=section.Ty - 1)

                # half the cell height in lon and lat (for curved grids)
                dlat = (v_upper.lat - v_lower.lat) / 2
                dlon = (v_upper.lon - v_lower.lon) / 2

                # line runs on the u face, half a cell below and half a cell above the u point
                ax.plot(
                    [u_lon - dlon, u_lon + dlon],
                    [u_lat - dlat, u_lat + dlat],
                    color="xkcd:orange",
                    linewidth=2,
                    zorder=6,
                )

                transport_cell = select_data(u_transports).sel(
                    transect_segment=i
                )

                ax.quiver(
                    u_lon,
                    u_lat,
                    transport_cell * section.dir_u,
                    0,
                    units="xy",
                    scale=scale,
                    color="xkcd:bright blue",
                    zorder=7,
                )

            if "v" in section.u_v:
                v_lon = v_sub.lon.sel(x=section.vx, y=section.vy)
                v_lat = v_sub.lat.sel(x=section.vx, y=section.vy)
                u_east = u_sub.sel(x=section.Tx, y=section.Ty)
                u_west = u_sub.lon.sel(x=section.Tx - 1, y=section.Ty)

                dlon = (u_east.lon - u_west.lon) / 2
                dlat = (u_east.lat - u_west.lat) / 2
                ax.plot(
                    [v_lon - dlon, v_lon + dlon],
                    [v_lat - dlat, v_lat + dlat],
                    color="xkcd:orange",
                    linewidth=2,
                    zorder=6,
                )
                transport_cell = select_data(v_transports).sel(
                    transect_segment=i
                )

                ax.quiver(
                    v_lon,
                    v_lat,
                    0,
                    transport_cell * section.dir_v,
                    scale_units="xy",
                    scale=scale,
                    color="xkcd:bright blue",
                    zorder=7,
                )

    start_lon = ds_sub.lon.sel(x=indices.loc[0].Tx, y=indices.loc[0].Ty)
    start_lat = ds_sub.lat.sel(x=indices.loc[0].Tx, y=indices.loc[0].Ty)
    ax.scatter(start_lon, start_lat, c="xkcd:irish green", s=5, zorder=9)
    mid_lat = (ds_sub.lat.min().item() + ds_sub.lat.max().item()) / 2
    ax.set_aspect(1 / np.cos(np.radians(mid_lat)))
    ax.set_xlabel("longitude (x / u)")
    ax.set_ylabel("latitude (y / v)")
    ax.set_title(f"gridcells selected {model} {strait}")

    plt.colorbar(im, ax=ax).ax.set_ylabel(
        f"{plotting_ds[plotting_var].long_name} [{plotting_ds[plotting_var].units}]"
    )

    plt.show()
    fig.savefig(
        f"/Users/cuunkoek/Desktop/plots/indices_{model}_{strait}.png",
        bbox_inches="tight",
    )


# %%
