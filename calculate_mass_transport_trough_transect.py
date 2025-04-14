# %%
import xarray as xr
import sys
import numpy as np
import time
from tqdm import tqdm

sys.path.append('/Users/cuunkoek/Github/budget_calculations/')
sys.path.append('/Users/cuunkoek/Github/manual_fluxes/')

import functions_to_calculate_transect_fluxes_witouth_a_package as func
import plotting_functions as plotting

#%% define the function

'''
To the right of the transect is always positive
Atlantic: defined from left to right: positive is into the North Sea
EC: defined from south to north: positive is into the North Sea
SK: defined from north to south: positive is into the North Sea
'''

def calc_transports(
        model,
        strait, 
        coords,
        file_t,
        file_v,
        file_u,
        years, 
        preprocess,
        file_tracer = '',
        tracer_var = '',
        product = 'water',
        plot_grid = False,
        arrows = False,
        save_dir = None,
        rho = 1027):

    start1 = time.perf_counter()
    
    file_v = preprocess(file_v)
    file_u = preprocess(file_u).drop_duplicates('time')
    file_t = preprocess(file_t)
    
    
    # Determine the Arakawa grid type from the datasets - surface and one timestep
    vi = file_v.isel(lev=0, time=0).load()
    ui = file_u.isel(lev=0, time=0).load()
    ti = file_t.isel(lev=0, time=0).load()

    Arakawa_grid = func.check_Arakawa(ui, vi, ti, model)

    # Calculate the indices from the datasets - surface and one timestep
    indices, indices_dict = func.get_uv_indices(ti, strait, coords, Arakawa_grid)

    # Create subsets of the datasets
    # setting x and y range to be a bit bigger than the actual range to not lose
    # any data when rolling over the subset datasets
    x_range = (indices['Tx'].min() - 4, indices['Tx'].max() + 4)
    y_range = (indices['Ty'].min() - 4, indices['Ty'].max() + 4)
    time_range = func.reformat_years(years)

    # subset the dataset for x range, y range and time range
    t_sub = file_t.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))
    v_sub = file_v.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))
    u_sub = file_u.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))

    if plot_grid:
        plotting.gridselection_plot(t_sub, 'thetao', 
                                    u_sub, 'umo',
                                    indices, model, strait)

    # select the transports trough the indices
    transports = {"u_transport": {}, "v_transport": {}}
    if product == 'tracer':
        transports.update({'tracer_conc': {}})
               
    # For arakawa A, the selection of ux, uy, vx, vy is the same as for Arakawa B,
    # But the gridpoints are already in the correct locations, so no rolling of the
    # datasets is involved
    if Arakawa_grid == "Arakawa-B":
        # subset with xrange +-2 and yrange +-2, because rolling is quite slow
        u_sub = u_sub.rolling(y=2, min_periods=1).mean()
        v_sub = v_sub.rolling(x=2, min_periods=1).mean()

    end1 = time.perf_counter()
    elapsed1 = end1 - start1
    print(f'\nTime taken for the first part of the function: {elapsed1:.6f} seconds')
    
    start2 = time.perf_counter()
    
    if product == "tracer":
        file_tracer = preprocess(file_tracer).drop_duplicates('time')
        tracer_sub = file_tracer.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))

        u_sub_tracer = u_sub.umo / rho * tracer_sub[tracer_var] # from mass transport to volume transport
        v_sub_tracer = v_sub.vmo / rho * tracer_sub[tracer_var] # from mass transport to volume transport
        flipped_u_sub_tracer = u_sub_tracer * -1
        flipped_v_sub_tracer = v_sub_tracer * -1
        
        tracer = tracer_sub[tracer_var]
    
    else:
        flipped_u_sub = u_sub * -1
        flipped_v_sub = v_sub * -1
    
    end2 = time.perf_counter()
    elapsed2 = end2 - start2
    print(f'Time taken to flip both datasets: {elapsed2:.6f} seconds')
    
    
    start3 = time.perf_counter()
    #for i in tqdm(range(len(indices))):
    for i, row in indices.iterrows():
        
        # select u_velocity from ux and uy and v_velocity from vx and vy
        # used subsets because select on the entire dataset is slow
        
        if product == 'water':
            
            if row.dir_u > 0:
                u_trans = u_sub.umo.sel(x=row.ux, y=row.uy)
            elif row.dir_u < 0:
                u_trans = flipped_u_sub.umo.sel(x=row.ux, y=row.uy)
            elif row.dir_u == 0:
                u_trans = u_sub.umo.sel(x = row.ux, y = row.uy) * 0
            if row.dir_v > 0:
                v_trans = v_sub.vmo.sel(x=row.vx, y=row.vy)
            elif row.dir_v < 0:
                v_trans = flipped_v_sub.vmo.sel(x=row.vx, y=row.vy)
            elif row.dir_v == 0:
                v_trans = v_sub.vmo.sel(x = row.ux, y = row.uy) * 0
                
            transports["u_transport"][i] = u_trans
            transports["v_transport"][i] = v_trans
            
            units_transport = 'kg s-1'
        
        if product == "tracer":
            
            if row.dir_u > 0:
                u_trans = u_sub_tracer.sel(x=row.ux, y=row.uy)
            elif row.dir_u < 0:
                u_trans = flipped_u_sub_tracer.sel(x=row.ux, y=row.uy)
            elif row.dir_u == 0:
                u_trans = u_sub_tracer.sel(x = row.ux, y = row.uy) * 0
            if row.dir_v > 0:
                v_trans = v_sub_tracer.sel(x=row.vx, y=row.vy)
            elif row.dir_v < 0:
                v_trans = flipped_v_sub_tracer.sel(x=row.vx, y=row.vy)
            elif row.dir_v == 0:
                v_trans = v_sub_tracer.sel(x = row.ux, y = row.uy) * 0
            
            
            transports['u_transport'][i] = u_trans
            transports['v_transport'][i] = v_trans
            
            transports['tracer_conc'][i] = tracer.sel(x = row.Tx, y = row.Ty)
            
            
            units_transport = 'mol s-1'

        # set the tracer x and y coordinates
        transports["u_transport"][i]["x"] = row.Tx
        transports["u_transport"][i]["y"] = row.Ty
        transports["v_transport"][i]["x"] = row.Tx
        transports["v_transport"][i]["y"] = row.Ty

    end3 = time.perf_counter()
    elapsed3 = end3 - start3
    print(f'Time taken for selecting u and v: {elapsed3:.6f} seconds')
    
    start4 = time.perf_counter()
    # make the datasets for u transport and v transport along the transect
    u_transports = xr.concat(
        transports["u_transport"].values(), dim="cell_selection").assign_coords(
            {"cell_selection": range(len(indices))})
    v_transports = xr.concat(
        transports["v_transport"].values(), dim="cell_selection").assign_coords(
            {"cell_selection": range(len(indices))})
    
    if product == "tracer":
        concentrations = xr.concat(
            transports["tracer_conc"].values(), dim="cell_selection").assign_coords(
                {"cell_selection": range(len(indices))})
        if save_dir:
            concentrations.to_dataset(name = tracer_var).to_netcdf(f"{save_dir}{tracer_var}_concentrations_{strait}_{model}_{years}.nc")
    
    # Plotting the gridcels selected
    if arrows:
        plotting.gridselection_plot(t_sub, 'thetao', 
                                    u_sub, 'umo',
                                    indices, model, strait, 
                                    u_transports, v_transports,
                                    arrows = arrows)

    # create the total transport dataset
    transport = v_transports.fillna(0) + u_transports.fillna(0)
    transport = transport.where(transport != 0)

    transport = (
        transport.assign_coords(u_transports.coords)
        .where(transport != 0)
        .assign_attrs(
            standard_name="horizontal_flux", long_name="Horizontal flux", units= units_transport
            )
        )
    if save_dir:
        savename = f"{save_dir}{tracer_var}_transport_{strait}_{model}_{years}.nc"
        transport.to_dataset(name="transport").to_netcdf(savename)
        indices.to_csv(f"{save_dir}{strait}_indices_{model}.csv")
    
    end4 = time.perf_counter()
    elapsed4 = end4 - start4
    print(f'Time taken for the rest of the function: {elapsed4:.6f} seconds')
        
    return indices, transport

