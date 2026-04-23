# %%
import xarray as xr
import time
import numpy as np

import flexflux.get_indices

# from flexflux import preprocess as prepro
import flexflux
import flexflux.preprocess
import flexflux.determine_arakawa

# %% define the function

"""
To the right of the transect is always positive
Atlantic: defined from left to right: positive is into the North Sea
EC: defined from south to north: positive is into the North Sea
SK: defined from north to south: positive is into the North Sea
"""


# if you dont provide indices, you have to provide file_t
# if you don't provide file_t, you have to provide indices and Arakawa grid
def calc_transport(
    model,
    strait,
    coords,
    file_v,
    file_u,
    years,
    file_tracer,  # TODO: provide Arakawa grids so that file_t is not necessary anymore
    transport="water",  # same for this, transport = water or tracer, should be automatic
    preprocess=flexflux.preprocess.preprocess,
    arakawa_grid="",
    # file_tracer=None,
    indices=None,
    tracer_var="",
    show_plot=False,
    file_depth=None,  # if show plot, provide depth file
    save_dir=None,
    rho=1027,
):

    start1 = time.perf_counter()

    file_v = preprocess(file_v)
    file_u = preprocess(file_u).drop_duplicates("time")

    vi = file_v.isel(lev=0, time=0).load()
    ui = file_u.isel(lev=0, time=0).load()

    if indices is None and file_tracer is None:
        raise TypeError("Please provide either an indices file or a tracer file")

    if file_tracer:
        file_t = preprocess(file_tracer)
        ti = file_t.isel(lev=0, time=0).load()
        # Determine the Arakawa grid type from the datasets - surface and one timestep
        if arakawa_grid in ["Arakawa-A", "Arakawa-B", "Arakawa-C"]:
            Arakawa_grid = arakawa_grid
        else:
            Arakawa_grid = flexflux.determine_arakawa.check_Arakawa(ui, vi, ti, model)

    if indices is None:
        # Calculate the indices from the datasets - surface and one timestep
        indices, indices_dict = flexflux.get_indices.get_uv_indices(
            ti, strait, coords, Arakawa_grid
        )

    print(f"{model} is treated on an {Arakawa_grid} grid")

    # Create subsets of the datasets
    # setting x and y range to be a bit bigger than the actual range to not lose
    # any data when rolling over the subset datasets
    x_range = (indices["Tx"].min() - 4, indices["Tx"].max() + 4)
    y_range = (indices["Ty"].min() - 4, indices["Ty"].max() + 4)
    time_range = flexflux.preprocess.reformat_years(years)

    # subset the dataset for x range, y range and time range
    v_sub = file_v.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))
    u_sub = file_u.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))

    allowed_uv_units = {
        "kg s-1": 1,
        "kg/s": 1,
    }

    if u_sub.umo.units not in allowed_uv_units:
        raise ValueError(f"Unexpected u transport units: {u_sub.umo.units}")
    if v_sub.vmo.units not in allowed_uv_units:
        raise ValueError(f"Unexpected u transport units: {v_sub.vmo.units}")

    # For arakawa A, the selection of ux, uy, vx, vy is the same as for Arakawa B,
    # But the gridpoints are already in the correct locations, so no rolling of the
    # datasets is involved
    if Arakawa_grid == "Arakawa-B":
        # subset with xrange +-2 and yrange +-2, because rolling is quite slow
        u_sub = u_sub.rolling(y=2, min_periods=1).mean()
        v_sub = v_sub.rolling(x=2, min_periods=1).mean()

    end1 = time.perf_counter()
    elapsed1 = end1 - start1
    print(f"\nTime taken for the first part of the function: {elapsed1:.6f} seconds")

    # select the transports trough the indices
    transports = {"u_water_transport": {}, "v_water_transport": {}}

    if transport == "tracer":
        start2 = time.perf_counter()
        # if file_tracer:
        transports.update(
            {
                "tracer_conc": {},
                "u_tracer_transport": {},
                "v_tracer_transport": {},
            }
        )
        file_tracer = preprocess(file_tracer).drop_duplicates("time")
        tracer_sub = file_tracer.sel(
            x=slice(*x_range), y=slice(*y_range), time=slice(*time_range)
        )

        tracer = tracer_sub[tracer_var]

        allowed_tracer_units = {
            "mol m-3": 1,
            "mol/m^3": 1,
            "mmol m-3": 1e-3,
            "mmol/m^3": 1e-3,
        }

        if tracer.units not in allowed_tracer_units:
            raise ValueError(f"Unexpected tracer units: {tracer.units}")

        # Convert tracer if needed
        tracer = tracer * allowed_tracer_units[tracer.units]

        u_sub_tracer = (
            u_sub.umo * tracer / rho
        )  # from mass transport to volume transport
        v_sub_tracer = (
            v_sub.vmo * tracer / rho
        )  # from mass transport to volume transport

        units_tracer_transport = "mol s-1"

        end2 = time.perf_counter()
        elapsed2 = end2 - start2
        print(f"Time taken to calculate tracer transport: {elapsed2:.6f} seconds")

    start3 = time.perf_counter()
    for i, row in indices.iterrows():

        # select u_velocity from ux and uy and v_velocity from vx and vy
        # used subsets because select on the entire dataset is slow

        if row.dir_u == 1:
            u_water_trans = u_sub.umo.sel(x=row.ux, y=row.uy)
        elif row.dir_u == -1:
            u_water_trans = -u_sub.umo.sel(x=row.ux, y=row.uy)
        elif row.dir_u == 0:
            u_water_trans = u_sub.umo.sel(x=row.ux, y=row.uy) * 0
        if row.dir_v == 1:
            v_water_trans = v_sub.vmo.sel(x=row.vx, y=row.vy)
        elif row.dir_v == -1:
            v_water_trans = -v_sub.vmo.sel(x=row.vx, y=row.vy)
        elif row.dir_v == 0:
            v_water_trans = v_sub.vmo.sel(x=row.vx, y=row.vy) * 0

        transports["u_water_transport"][i] = u_water_trans
        transports["v_water_transport"][i] = v_water_trans

        units_water_transport = u_sub.umo.units

        transports["u_water_transport"][i]["x"] = row.Tx
        transports["u_water_transport"][i]["y"] = row.Ty
        transports["v_water_transport"][i]["x"] = row.Tx
        transports["v_water_transport"][i]["y"] = row.Ty

        if transport == "tracer":
            # if file_tracer:

            if row.dir_u > 0:
                u_tracer_trans = u_sub_tracer.sel(x=row.ux, y=row.uy)
            elif row.dir_u < 0:
                u_tracer_trans = -u_sub_tracer.sel(x=row.ux, y=row.uy)
            elif row.dir_u == 0:
                u_tracer_trans = u_sub_tracer.sel(x=row.ux, y=row.uy) * 0
            if row.dir_v > 0:
                v_tracer_trans = v_sub_tracer.sel(x=row.vx, y=row.vy)
            elif row.dir_v < 0:
                v_tracer_trans = -v_sub_tracer.sel(x=row.vx, y=row.vy)
            elif row.dir_v == 0:
                v_tracer_trans = v_sub_tracer.sel(x=row.ux, y=row.uy) * 0

            transports["u_tracer_transport"][i] = u_tracer_trans
            transports["v_tracer_transport"][i] = v_tracer_trans

            transports["tracer_conc"][i] = tracer.sel(x=row.Tx, y=row.Ty)

            # set the tracer x and y coordinates
            transports["u_tracer_transport"][i]["x"] = row.Tx
            transports["u_tracer_transport"][i]["y"] = row.Ty
            transports["v_tracer_transport"][i]["x"] = row.Tx
            transports["v_tracer_transport"][i]["y"] = row.Ty

    end3 = time.perf_counter()
    elapsed3 = end3 - start3
    print(f"Time taken for selecting u and v: {elapsed3:.6f} seconds")

    start4 = time.perf_counter()
    # make the datasets for u transport and v transport along the transect
    u_water_transports = xr.concat(
        transports["u_water_transport"].values(), dim="cell_selection"
    ).assign_coords({"cell_selection": range(len(indices))})
    v_water_transports = xr.concat(
        transports["v_water_transport"].values(), dim="cell_selection"
    ).assign_coords({"cell_selection": range(len(indices))})

    if transport == "tracer":
        # if file_tracer:
        concentrations = xr.concat(
            transports["tracer_conc"].values(), dim="cell_selection"
        ).assign_coords({"cell_selection": range(len(indices))})
        u_tracer_transports = xr.concat(
            transports["u_tracer_transport"].values(), dim="cell_selection"
        ).assign_coords({"cell_selection": range(len(indices))})
        v_tracer_transports = xr.concat(
            transports["v_tracer_transport"].values(), dim="cell_selection"
        ).assign_coords({"cell_selection": range(len(indices))})
        # if save_dir:
        #     concentrations.to_dataset(name=tracer_var).to_netcdf(
        #         f"{save_dir}{tracer_var}_concentrations_{strait}_{model}_{years}.nc"
        #     )

    # Plotting the gridcels selected
    if show_plot:
        file_d = preprocess(file_depth)
        d_sub = file_d.sel(x=slice(*x_range), y=slice(*y_range))
        if "time" in d_sub:
            d_sub = d_sub.sel(time=slice(*time_range))
        flexflux.get_indices.gridselection_plot(
            plotting_ds=d_sub,
            plotting_var="deptho",
            indices=indices,
            model=model,
            strait=strait,
            u_transports=u_water_transports,
            v_transports=v_water_transports,
        )

    # create the total transport dataset
    water_transport = v_water_transports.fillna(0) + u_water_transports.fillna(0)
    water_transport = water_transport.where(water_transport != 0)

    water_transport = (
        water_transport.assign_coords(u_water_transports.coords)
        # .where(water_transport != 0)
        .assign_attrs(
            standard_name="horizontal_flux",
            long_name="Horizontal flux",
            units=units_water_transport,
        )
    )

    if transport == "tracer":
        # if file_tracer:
        tracer_transport = v_tracer_transports.fillna(0) + u_tracer_transports.fillna(0)
        tracer_transport = tracer_transport.where(tracer_transport != 0)

        tracer_transport = (
            tracer_transport.assign_coords(u_tracer_transports.coords)
            # .where(tracer_transport != 0)
            .assign_attrs(
                standard_name="horizontal_flux",
                long_name="Horizontal flux",
                units=units_tracer_transport,
            )
        )

    # if save_dir:
    #     savename = f"{save_dir}{tracer_var}_transport_{strait}_{model}_{years}.nc"
    #     transport.to_dataset(name="transport").to_netcdf(savename)
    #     indices.to_csv(f"{save_dir}{strait}_indices_{model}.csv")

    end4 = time.perf_counter()
    elapsed4 = end4 - start4
    print(f"Time taken for the rest of the function: {elapsed4:.6f} seconds")

    if transport == "tracer":
        # if file_tracer:
        return indices, water_transport, tracer_transport, concentrations
    else:
        return indices, water_transport


# %%
