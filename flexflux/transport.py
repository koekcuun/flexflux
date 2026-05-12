# %%
import xarray as xr
import time
import pandas as pd
import matplotlib.pyplot as plt
from alive_progress import alive_bar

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
    rho=1027,
):

    start1 = time.perf_counter()

    file_v_raw = preprocess.preprocess_light(file_v)
    file_u_raw = preprocess.preprocess_light(file_u).drop_duplicates("time")
    file_t_raw = preprocess.preprocess_light(file_tracer)

    Arakawa_grid = preprocess.check_uv_convention(
        file_u_raw, file_v_raw, file_t_raw, t_var="dissic"
    )

    v = preprocess.preprocess_full(file_v_raw).load()
    u = preprocess.preprocess_full(file_u_raw).load()
    t = preprocess.preprocess_full(file_t_raw).load()

    indices, indices_dict = flexflux.get_indices.get_uv_indices(
        t.isel(lev=0, time=0), strait, coords, Arakawa_grid
    )

    print(f"{model} is treated on an {Arakawa_grid} grid")

    # Create subsets of the datasets
    # setting x and y range to be a bit bigger than the actual range to not lose
    # any data when rolling over the subset datasets
    x_range = (indices["Tx"].min() - 4, indices["Tx"].max() + 4)
    y_range = (indices["Ty"].min() - 4, indices["Ty"].max() + 4)
    time_range = flexflux.preprocess.reformat_years(years)

    # subset the dataset for x range, y range and time range
    v_sub = v.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))
    u_sub = u.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))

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
    water_transports = []
    # still needed for plotting the transect fluxes
    transports = {"u_water_transport": {}, "v_water_transport": {}}

    if transport == "tracer":
        start2 = time.perf_counter()

        tracer_concentrations = []
        tracer_transports = []
        transports.update(
            {
                "tracer_conc": {},
                "u_tracer_transport": {},
                "v_tracer_transport": {},
            }
        )

        t_sub = t.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))

        tracer = t_sub[tracer_var]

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

        # TODO I need to take the mean of the surrounding gridcells/ roll onto the u and v grid / something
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
    with alive_bar(100) as bar:
        for i, row in indices.iterrows():
            time.sleep(0.05)
            bar()

            # select u_velocity from ux and uy and v_velocity from vx and vy
            # used subsets because select on the entire dataset is slow
            if row.dir_u == 1:
                u_water_trans = u_sub.umo.sel(x=row.ux, y=row.uy)
                water_transports.append(u_water_trans)
            elif row.dir_u == -1:
                u_water_trans = -u_sub.umo.sel(x=row.ux, y=row.uy)
                water_transports.append(u_water_trans)
            elif row.dir_u == 0:
                u_water_trans = u_sub.umo.sel(x=row.ux, y=row.uy) * 0

            if row.dir_v == 1:
                v_water_trans = v_sub.vmo.sel(x=row.vx, y=row.vy)
                water_transports.append(v_water_trans)
            elif row.dir_v == -1:
                v_water_trans = -v_sub.vmo.sel(x=row.vx, y=row.vy)
                water_transports.append(v_water_trans)
            elif row.dir_v == 0:
                v_water_trans = v_sub.vmo.sel(x=row.vx, y=row.vy) * 0

            # all for plotting
            transports["u_water_transport"][i] = u_water_trans
            transports["v_water_transport"][i] = v_water_trans
            transports["u_water_transport"][i]["x"] = row.Tx
            transports["u_water_transport"][i]["y"] = row.Ty
            transports["v_water_transport"][i]["x"] = row.Tx
            transports["v_water_transport"][i]["y"] = row.Ty
            # units_water_transport = u_sub.umo.units

            if transport == "tracer":
                if row.dir_u == 1:
                    u_tracer_trans = u_sub_tracer.sel(x=row.ux, y=row.uy)
                    tracer_transports.append(u_tracer_trans)
                elif row.dir_u == -1:
                    u_tracer_trans = -u_sub_tracer.sel(x=row.ux, y=row.uy)
                    tracer_transports.append(u_tracer_trans)
                elif row.dir_u == 0:
                    u_tracer_trans = u_sub_tracer.sel(x=row.ux, y=row.uy) * 0

                if row.dir_v == 1:
                    v_tracer_trans = v_sub_tracer.sel(x=row.vx, y=row.vy)
                    tracer_transports.append(v_tracer_trans)
                elif row.dir_v == -1:
                    v_tracer_trans = -v_sub_tracer.sel(x=row.vx, y=row.vy)
                    tracer_transports.append(v_tracer_trans)
                elif row.dir_v == 0:
                    v_tracer_trans = v_sub_tracer.sel(x=row.ux, y=row.uy) * 0

                concentration_sel = tracer.sel(x=row.Tx, y=row.Ty)
                transports["tracer_conc"][i] = concentration_sel
                tracer_concentrations.append(concentration_sel)

                # for plotting
                # transports["u_tracer_transport"][i] = u_tracer_trans
                # transports["v_tracer_transport"][i] = v_tracer_trans
                # transports["u_tracer_transport"][i]["x"] = row.Tx
                # transports["u_tracer_transport"][i]["y"] = row.Ty
                # transports["v_tracer_transport"][i]["x"] = row.Tx
                # transports["v_tracer_transport"][i]["y"] = row.Ty

    end3 = time.perf_counter()
    elapsed3 = end3 - start3
    print(f"Time taken for selecting u and v: {elapsed3:.6f} seconds")

    start4 = time.perf_counter()
    # make the datasets for u transport and v transport along the transect
    water_transport = (
        xr.concat(water_transports, dim="transect_segment").assign_coords(
            {"transect_segment": range(len(water_transports))}
        )
    ).rename("horizontal_transport")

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

    if transport == "tracer":
        # if file_tracer:
        concentrations = xr.concat(
            tracer_concentrations, dim="transect_segment"
        ).assign_coords({"transect_segment": range(len(tracer_concentrations))})

        tracer_transport = (
            xr.concat(tracer_transports, dim="transect_segment")
            .assign_coords({"transect_segment": range(len(tracer_transports))})
            .rename("horizontal_transport")
        )

        tracer_transport.assign_attrs(
            standard_name=f"horizontal_{tracer_var}_flux",
            long_name=f"Horizontal {tracer_var} flux",
            units=units_tracer_transport,
        )

    # Plotting the gridcels selected
    if show_plot:
        u_water_transports = xr.concat(
            transports["u_water_transport"].values(), dim="cell_selection"
        ).assign_coords({"cell_selection": range(len(indices))})
        v_water_transports = xr.concat(
            transports["v_water_transport"].values(), dim="cell_selection"
        ).assign_coords({"cell_selection": range(len(indices))})

        file_d_raw = preprocess.preprocess_light(file_depth)
        file_d = preprocess.preprocess_full(file_d_raw)
        d_sub = file_d.sel(x=slice(*x_range), y=slice(*y_range))
        if "time" in d_sub:
            d_sub = d_sub.sel(time=slice(*time_range))
        flexflux.get_indices.gridselection_plot(
            plotting_ds=d_sub,
            plotting_var="deptho",
            indices=indices,
            model=model,
            strait=strait,
            file_u=u_sub,
            file_v=v_sub,
            u_transports=u_water_transports,
            v_transports=v_water_transports,
        )

    if save_dir:
        water_transport.to_netcdf(
            f"{save_dir}water_transport_{strait}_{model}_{years}.nc"
        )
        indices.to_csv(f"{save_dir}{strait}_indices_{model}.csv")

    end4 = time.perf_counter()
    elapsed4 = end4 - start4
    print(f"Time taken for the rest of the function: {elapsed4:.6f} seconds")

    if transport == "tracer":
        # if file_tracer:
        return indices, water_transport, tracer_transport, concentrations
    else:
        return indices, water_transport


# %% for checking the water budget

seg_counter = 0
rows = []

for i, row in indices.iterrows():
    if row.u_v == "uv":
        # two entries in water_transport: first the u, then the v
        if row.dir_u != 0:
            rows.append(
                {
                    "side": "east" if row.dir_u == -1 else "west",
                    "segment_pos": seg_counter,
                    **row,
                }
            )
            seg_counter += 1
        if row.dir_v != 0:
            rows.append(
                {
                    "side": "north" if row.dir_v == -1 else "south",
                    "segment_pos": seg_counter,
                    **row,
                }
            )
            seg_counter += 1
    elif row.u_v == "u":
        rows.append(
            {
                "side": "east" if row.dir_u == -1 else "west",
                "segment_pos": seg_counter,
                **row,
            }
        )
        seg_counter += 1
    elif row.u_v == "v":
        rows.append(
            {
                "side": "north" if row.dir_v == -1 else "south",
                "segment_pos": seg_counter,
                **row,
            }
        )
        seg_counter += 1
    else:
        pass  # empty corner, no entry in water_transport

active_indices = pd.DataFrame(rows).reset_index(drop=True)
print(
    f"active_indices rows: {len(active_indices)}, water_transport segments: {len(water_transport.transect_segment)}"
)

fig, ax = plt.subplots(figsize=(10, 5))

for side in ["north", "east", "south", "west"]:
    segs = active_indices[active_indices.side == side].segment_pos.values
    transport_side = water_transport.isel(transect_segment=segs).sum(
        ["lev", "transect_segment"]
    )
    transport_side.plot(label=side, ax=ax)

# Plot the total residual
water_transport.sum(["lev", "transect_segment"]).plot(
    label="residual", ax=ax, color="black", linestyle="--"
)

ax.axhline(0, color="k", linewidth=0.5)
ax.set_title("Transport per side + residual")
ax.legend()
plt.show()

# Also print the time-mean of each side and the residual
print("Time-mean transport per side (m³/s):")
for side in ["north", "east", "south", "west"]:
    segs = active_indices[active_indices.side == side].segment_pos.values
    mean = (
        water_transport.isel(transect_segment=segs)
        .sum(["lev", "transect_segment"])
        .mean("time")
        .item()
    )
    print(f"  {side:6s}: {mean:+.1f}")

total_mean = water_transport.sum(["lev", "transect_segment"]).mean("time").item()

print(f"  {'total':6s}: {total_mean:+.1f}")
