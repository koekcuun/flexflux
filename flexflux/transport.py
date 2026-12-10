# %%
import sys
import time

import xarray as xr
from tqdm import tqdm

sys.path.append("/Users/cuunkoek/Github/flexflux/")

import flexflux
import flexflux.get_indices
import flexflux.preprocess as preprocess

# %% define the function

"""
To the right of the transect is always positive
Atlantic: defined from left to right: positive is into the North Sea
EC: defined from south to north: positive is into the North Sea
SK: defined from north to south: positive is into the North Sea
"""


def calc_transport(
    model,
    strait,
    coords,
    file_v,
    file_u,
    years,
    file_tracer,
    tracer_var,
    transport="water",
    show_plot=False,
    file_depth=None,  # if show plot, provide depth file
    save_dir=None,
    rho=1026,
    indices=None,
    x_padding=4,
    y_padding=4,
):

    start1 = time.perf_counter()

    # standardize dimension names
    file_v_light = preprocess.preprocess_light(file_v)
    file_u_light = preprocess.preprocess_light(file_u)
    file_t_light = preprocess.preprocess_light(file_tracer)

    # check Arakawa grid and grid orientation
    Arakawa_grid, side_u, side_v, stagger = preprocess.check_uv_convention(
        file_u_light, file_v_light, file_t_light, model
    )

    if Arakawa_grid != "Arakawa-C":
        print(
            f"Only Arakawa-C grids are supported for now, got {Arakawa_grid}"
        )
        return

    # full preprocessing, including coordinate changes
    v = preprocess.preprocess_full(file_v_light)
    u = preprocess.preprocess_full(file_u_light)
    t = preprocess.preprocess_full(file_t_light)

    ti = t.isel(lev=0, time=0)

    # obtain native grid indices from lat lon coordinates
    if indices is None:
        if coords is None:
            raise ValueError("Provide either coords or indices")
        indices = flexflux.get_indices.get_uv_indices(
            ti,
            strait,
            coords,
            Arakawa_grid,
            stagger,
        )
    else:
        indices = indices.reset_index(drop=True)
        missing = []
        for column in ["Tx", "Ty", "ux", "vx", "vy", "u_v", "dir_u", "dir_v"]:
            if column not in indices.columns:
                missing.append(column)
        if missing:
            raise ValueError(f"indices is missing columns {missing}")

    # Create subsets of the datasets with x and y padding
    x_range = (
        indices["Tx"].min() - x_padding,
        indices["Tx"].max() + x_padding,
    )
    y_range = (
        indices["Ty"].min() - y_padding,
        indices["Ty"].max() + y_padding,
    )
    time_range = flexflux.preprocess.reformat_years(years)

    v_sub = v.sel(
        x=slice(*x_range), y=slice(*y_range), time=slice(*time_range)
    )
    u_sub = u.sel(
        x=slice(*x_range), y=slice(*y_range), time=slice(*time_range)
    )

    # Check if transport units are as expected
    allowed_uv_units = {
        "kg s-1": 1,
        "kg/s": 1,
    }

    if u_sub.umo.units not in allowed_uv_units:
        raise ValueError(f"Unexpected u transport units: {u_sub.umo.units}")
    if v_sub.vmo.units not in allowed_uv_units:
        raise ValueError(f"Unexpected u transport units: {v_sub.vmo.units}")

    # transform mass transport to volume transport
    u_sub = u_sub / rho
    v_sub = v_sub / rho
    u_sub.umo.attrs["units"] = u_sub.umo.attrs["units"].replace("kg", "m3")
    v_sub.vmo.attrs["units"] = v_sub.vmo.attrs["units"].replace("kg", "m3")

    # For arakawa A, the selection of ux, uy, vx, vy is the same as for Arakawa B,
    # But the gridpoints are already in the correct locations, so no rolling of the
    # datasets is involved
    if Arakawa_grid == "Arakawa-B":
        # subset with xrange +-2 and yrange +-2, because rolling is quite slow
        u_sub = u_sub.rolling(y=2, min_periods=1).mean()
        v_sub = v_sub.rolling(x=2, min_periods=1).mean()

    print(
        f"\nTime taken for the first part of the function: {(time.perf_counter() - start1):.6f} seconds"
    )

    # create empty list and dict (for plotting only) for transports
    water_transports = []
    transports = {"u_water_transport": {}, "v_water_transport": {}}

    # calculating tracer transport
    if transport == "tracer":
        start2 = time.perf_counter()

        # create empty lists for transports and concentrations
        tracer_concentrations = []
        tracer_transports = []

        # create subset of the tracer dataset
        t_sub = t.sel(
            x=slice(*x_range), y=slice(*y_range), time=slice(*time_range)
        )

        # check if tracer units are as expected
        allowed_tracer_units = {
            "mol m-3": 1,
            "mol/m^3": 1,
            "mmol m-3": 1e-3,
            "mmol/m^3": 1e-3,
        }

        if t_sub[tracer_var].units not in allowed_tracer_units:
            raise ValueError(
                f"Unexpected tracer units: {t_sub[tracer_var].units}"
            )

        # convert tracer if needed
        t_sub[tracer_var] = (
            t_sub[tracer_var] * allowed_tracer_units[t_sub[tracer_var].units]
        )

        # Multiply volume transport by tracer concentration on the u/v faces
        # to obtain tracer transport on the correct faces
        if side_u == "East":
            u_sub_tracer = u_sub.umo * t_sub[tracer_var].rolling(
                x=2, min_periods=1
            ).mean().shift(x=-1)
        elif side_u == "West":
            u_sub_tracer = (
                u_sub.umo
                * t_sub[tracer_var].rolling(x=2, min_periods=1).mean()
            )
        if side_v == "North":
            v_sub_tracer = v_sub.vmo * t_sub[tracer_var].rolling(
                y=2, min_periods=1
            ).mean().shift(y=-1)
        elif side_v == "South":
            v_sub_tracer = (
                v_sub.vmo
                * t_sub[tracer_var].rolling(y=2, min_periods=1).mean()
            )

        u_sub_tracer = u_sub_tracer.assign_coords(lon=u_sub.lon, lat=u_sub.lat)
        v_sub_tracer = v_sub_tracer.assign_coords(lon=u_sub.lon, lat=u_sub.lat)

        units_tracer_transport = "mol s-1"

        print(
            f"Time taken to calculate tracer transport: {(time.perf_counter() - start2):.6f} seconds"
        )

    # loop trough the indices and select the u_velocity and v_velocity
    start3 = time.perf_counter()
    for i, row in tqdm(indices.iterrows(), total=len(indices)):
        # select u_water_transport from ux and uy and v_water_transport from vx and vy
        if row.dir_u == 1:
            u_water_trans = u_sub.umo.sel(x=row.ux, y=row.uy)
            water_transports.append(u_water_trans)
        elif row.dir_u == -1:
            u_water_trans = -u_sub.umo.sel(x=row.ux, y=row.uy)
            water_transports.append(u_water_trans)
        elif row.dir_u == 0:
            u_water_trans = u_sub.umo.sel(x=row.ux, y=row.uy) * 0
            water_transports.append(u_water_trans)

        if row.dir_v == 1:
            v_water_trans = v_sub.vmo.sel(x=row.vx, y=row.vy)
            water_transports.append(v_water_trans)
        elif row.dir_v == -1:
            v_water_trans = -v_sub.vmo.sel(x=row.vx, y=row.vy)
            water_transports.append(v_water_trans)
        elif row.dir_v == 0:
            v_water_trans = v_sub.vmo.sel(x=row.vx, y=row.vy) * 0
            water_transports.append(v_water_trans)

        # save separately for the gridplot
        transports["u_water_transport"][i] = u_water_trans
        transports["v_water_transport"][i] = v_water_trans
        transports["u_water_transport"][i]["x"] = row.Tx
        transports["u_water_transport"][i]["y"] = row.Ty
        transports["v_water_transport"][i]["x"] = row.Tx
        transports["v_water_transport"][i]["y"] = row.Ty

        # select u_tracer_transport from ux and uy and v_tracer_transport from vx and vy
        if transport == "tracer":
            if row.dir_u == 1:
                tracer_transports.append(u_sub_tracer.sel(x=row.ux, y=row.uy))
            elif row.dir_u == -1:
                tracer_transports.append(-u_sub_tracer.sel(x=row.ux, y=row.uy))
            elif row.dir_u == 0:
                tracer_transports.append(
                    u_sub_tracer.sel(x=row.ux, y=row.uy) * 0
                )

            if row.dir_v == 1:
                tracer_transports.append(v_sub_tracer.sel(x=row.vx, y=row.vy))
            elif row.dir_v == -1:
                tracer_transports.append(-v_sub_tracer.sel(x=row.vx, y=row.vy))
            elif row.dir_v == 0:
                tracer_transports.append(
                    v_sub_tracer.sel(x=row.vx, y=row.vy) * 0
                )

            # select the tracer concentration from Tx and Ty
            tracer_concentrations.append(
                t_sub[tracer_var].sel(x=row.Tx, y=row.Ty)
            )

    print(
        f"Time taken for selecting u and v: {(time.perf_counter() - start3):.6f} seconds"
    )

    # make the datasets for u transport and v transport along the transect
    start4 = time.perf_counter()
    water_transport = (
        xr.concat(water_transports, dim="transect_segment")
        .assign_coords({"transect_segment": range(len(water_transports))})
        .rename("horizontal_transport")
    )

    # rename the water_transport dataset attributes from x/y into x_and_y
    for attr in water_transport.attrs:
        water_transport.attrs[attr] = (
            (water_transport.attrs[attr])
            .replace("x_", "temp")
            .replace("y_", "x_and_y_")
            .replace("temp", "x_and_y_")
            .replace("X ", "temp")
            .replace("Y ", "X and Y ")
            .replace("temp", "X and Y ")
            .replace("X-", "temp")
            .replace("Y-", "X- and Y-")
            .replace("temp", "X- and Y-")
        )

    # make the datasets for tracer concentrations and transport along the transect
    if transport == "tracer":
        concentrations = xr.concat(
            tracer_concentrations, dim="transect_segment"
        ).assign_coords(
            {"transect_segment": range(len(tracer_concentrations))}
        )
        tracer_transport = (
            xr.concat(tracer_transports, dim="transect_segment")
            .assign_coords({"transect_segment": range(len(tracer_transports))})
            .rename("horizontal_transport")
        )

        # rename the tracer_transport dataset attributes
        tracer_transport = tracer_transport.assign_attrs(
            standard_name=f"horizontal_{tracer_var}_flux",
            long_name=f"Horizontal {tracer_var} flux",
            units=units_tracer_transport,
        )

    # Plotting the selected gridcells and the matching water transport
    if show_plot:
        # create the dataset for u transport along the transect
        u_water_transports = xr.concat(
            transports["u_water_transport"].values(), dim="transect_segment"
        ).assign_coords({"transect_segment": range(len(indices))})
        # create the dataset for v transport along the transect
        v_water_transports = xr.concat(
            transports["v_water_transport"].values(), dim="transect_segment"
        ).assign_coords({"transect_segment": range(len(indices))})

        # preprocess and subset depth file for plotting
        file_d_light = preprocess.preprocess_light(file_depth)
        d = preprocess.preprocess_full(file_d_light)
        d_sub = d.sel(x=slice(*x_range), y=slice(*y_range))
        if "lev" in d_sub:
            d_sub = d_sub.where(d_sub.notnull()).max("lev")
        if "time" in d_sub:
            d_sub = d_sub.isel(time=0)

        # plot the grid with the depth file in the background
        flexflux.get_indices.gridselection_plot(
            plotting_ds=d_sub,
            plotting_var="deptho",
            indices=indices,
            model=model,
            strait=strait,
            u_sub=u_sub,
            v_sub=v_sub,
            u_transports=u_water_transports,
            v_transports=v_water_transports,
            x_padding=x_padding,
            y_padding=y_padding,
        )

    # separately save water transport and indices in a netcdf and textfile
    if save_dir:
        water_transport.to_netcdf(
            f"{save_dir}water_transport_{strait}_{model}_{years}.nc"
        )
        indices.to_csv(f"{save_dir}{strait}_indices_{model}.csv")

    print(
        f"Time taken for the rest of the function: {(time.perf_counter() - start4):.6f} seconds"
    )

    if transport == "tracer":
        return indices, water_transport, tracer_transport, concentrations
    else:
        return indices, water_transport


# %%
