# %%

# new in this script is the use of mass transport (umo and vmo) instead of 
# velocity (uo and vo)

import matplotlib.pyplot as plt
import xarray as xr
import sys
from tqdm import tqdm

sys.path.append('/Users/cuunkoek/Github/budget_calculations/')
sys.path.append('/Users/cuunkoek/Github/manual_fluxes/')

import definitions as defs
import functions_to_calculate_transect_fluxes_witouth_a_package as func
import plotting_functions as plotting

# %%

preprocess = func.preprocess_or_open_data

modellist = defs.modellist
model = modellist[2]


product = "water"
years = "199101-202012"
#years = '207101-210012'
yrs_strip = f"{years[0:4]}-{years[-6:-2]}"

# if you want to loop trough multiple transects
transects_wanted = ['Skagerrak_left', 'English_Channel', 'Atlantic']#, 'oceanbox', 'northsea']
transects = {transect: defs.transects[transect] for transect in transects_wanted}


strait = "Atlantic"
coords = func.reformat_coords(transects[strait])
rho = 1026


# %% Import model datasets (native grid)
basedir = "/Users/cuunkoek/Documents/PhD/02_Data/00_processed_data/"

thkcello_dir = (f"{basedir}00_gn/00_noyear/")
save_dir = f"{basedir}horizontal_fluxes/"

#%% define the function

def calc_transports(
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
        scale = ''):

    file_v = preprocess(file_v)
    file_u = preprocess(file_u).drop_duplicates('time')
    file_t = preprocess(file_t)
    
    
    # Determine the Arakawa grid type from the datasets - surface and one timestep
    vi = file_v.isel(lev=0, time=0).load()
    ui = file_u.isel(lev=0, time=0).load()
    ti = file_t.isel(lev=0, time=0).load()

    Arakawa_grid = func.check_Arakawa(ui, vi, ti, model)

    # Calculate the indices from the datasets - surface and one timestep
    indices = func.get_uv_indices(ti, strait, coords, Arakawa_grid)

    # Create subsets of the datasets
    # setting x and y range to be a bit bigger than the actual range to not lose
    # any data when rolling over the subset datasets
    x_range = (indices.Tx.min() - 4, indices.Tx.max() + 4)
    y_range = (indices.Ty.min() - 4, indices.Ty.max() + 4)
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
       
    u_sub.load()
    v_sub.load()

    if product == 'tracer':
        file_tracer = preprocess(file_tracer).drop_duplicates('time')
        tracer_sub = file_tracer.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))

    # For arakawa A, the selection of ux, uy, vx, vy is the same as for Arakawa B,
    # But the gridpoints are already in the correct locations, so no rolling of the
    # datasets is involved
    if Arakawa_grid == "Arakawa-B":
        # subset with xrange +-2 and yrange +-2, because rolling is quite slow
        u_sub = u_sub.rolling(y=2, min_periods=1).mean()
        v_sub = v_sub.rolling(x=2, min_periods=1).mean()
    
    for i, row in indices.iterrows():
        # select u_velocity from ux and uy and v_velocity from vx and vy
        # used subsets because select on the entire dataset is slow
        if product == 'water':
            transports["u_transport"][i] = u_sub.umo.sel(x=row.ux, y=row.uy) * row.dir_u
            transports["v_transport"][i] = v_sub.vmo.sel(x=row.vx, y=row.vy) * row.dir_v
            units_transport = 'kg s-1'
        
        if product == "tracer":
            tracer_select = tracer_sub[tracer_var].sel(x=row.Tx, y=row.Ty)
            transports['u_transport'][i] = (u_sub.umo.sel(x=row.ux, y=row.uy) / rho) * tracer_select * row.dir_u
            transports['v_transport'][i] = (v_sub.vmo.sel(x=row.vx, y=row.vy) / rho) * tracer_select * row.dir_v
            units_transport = 'mol s-1'

        # set the tracer x and y coordinates
        transports["u_transport"][i]["x"] = row.Tx
        transports["u_transport"][i]["y"] = row.Ty
        transports["v_transport"][i]["x"] = row.Tx
        transports["v_transport"][i]["y"] = row.Ty

    # make the datasets for u transport and v transport along the transect
    u_transports = xr.concat(
        transports["u_transport"].values(), dim="cell_selection").assign_coords(
            {"cell_selection": range(len(indices))})
    v_transports = xr.concat(
        transports["v_transport"].values(), dim="cell_selection").assign_coords(
            {"cell_selection": range(len(indices))})
    
    # Plotting the gridcels selected
    if arrows:
        plotting.gridselection_plot(t_sub, 'thetao', 
                                    u_sub, 'umo',
                                    indices, model, strait, 
                                    u_transports, v_transports,
                                    arrows = arrows,
                                    scale = scale)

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
        
    return indices, transport

# %% running the function

product = 'tracer'
tracer_var = 'dissic'
years = '199101-202012'
#years = '207101-210012'
#years = '185001-210012'
yrs_strip = f"{years[0:4]}-{years[-6:-2]}"
strait = 'Atlantic'

model = modellist[4]

basedir = "/Users/cuunkoek/Documents/PhD/02_Data/00_processed_data/"
data_dir = (f"{basedir}/00_gn/{years}/")
save_dir = f"{basedir}horizontal_fluxes/"

settings = defs.settings_per_model[model]
    
filenames = f"variable_Omon_{model}_{settings['member']}_{settings['Ogrid']}_{years}.nc"
file_t = xr.open_dataset(data_dir + filenames.replace("variable", "thetao"))
file_v = xr.open_dataset(data_dir + filenames.replace("variable", "vmo"))
file_u = xr.open_dataset(data_dir + filenames.replace("variable", "umo"))

if product == 'water':
    tracer_var = 'water'
    file_tracer = ''
else:
    tracer_var = tracer_var
    file_tracer = xr.open_dataset(data_dir + filenames.replace("variable", tracer_var))

coords = func.reformat_coords(transects[strait])
        
indices, transport = calc_transports(
    strait, 
    coords,
    file_t,
    file_v,
    file_u,
    years,
    preprocess,
    file_tracer = file_tracer,
    tracer_var = tracer_var,
    product = product,
    plot_grid = False,
    arrows = True,
    save_dir = save_dir,
    scale = 1e6)

#%% in a loop

straitscale = {
    'water': {'Atlantic': 1e8,
              'Skagerrak_left': 1e7,
              'English_Channel': 1e8, # completely invisibla for ACCESS
              'oceanbox': 1e8,
              'northsea': 1e8,
              },
    'tracer': {'Atlantic': 3e5,
               'Skagerrak_left': 2e4,
               'English_Channel': 5e5,
               'oceanbox': 1e5,
               'northsea':3e5
               }
    }

product = 'tracer'
tracer_var = 'dissic'
#years = '185001-210012'
#years = '199101-202012'
years = '207101-210012'

yrs_strip = f"{years[0:4]}-{years[-6:-2]}"
transects_wanted = ['Atlantic', 'Skagerrak_left', 'English_Channel']#, 'oceanbox', 'northsea']

basedir = "/Users/cuunkoek/Documents/PhD/02_Data/00_processed_data/"
data_dir = (f"{basedir}/00_gn/{years}/")
save_dir = f"{basedir}horizontal_fluxes/"

for i, model in enumerate(tqdm(modellist[2:3])):
    print(model)
    settings = defs.settings_per_model[model]
    
    filenames = f"variable_Omon_{model}_{settings['member']}_{settings['Ogrid']}_{years}.nc"

    file_t = xr.open_dataset(data_dir + filenames.replace("variable", "thetao"))
    file_v = xr.open_dataset(data_dir + filenames.replace("variable", "vmo"))
    file_u = xr.open_dataset(data_dir + filenames.replace("variable", "umo"))
    
    if product == 'water':
        tracer_var = 'water'
        file_tracer = ''
    else:
        tracer_var = tracer_var
        file_tracer = xr.open_dataset(data_dir + filenames.replace("variable", tracer_var))

    for strait in tqdm(transects_wanted):
        print(strait)
        transects = {transect: defs.transects[transect] for transect in transects_wanted}
        coords = func.reformat_coords(transects[strait])
    
        indices, transport = calc_transports(
            strait, 
            coords,
            file_t,
            file_v,
            file_u,
            years,
            preprocess,
            file_tracer = file_tracer,
            tracer_var = tracer_var,
            product = product,
            plot_grid = False,
            arrows = True,
            save_dir = save_dir,
            scale = straitscale[product][strait])

#%%        
        fig, ax = plt.subplots(dpi=300)
        
        # plot over depth
        fig = transport.mean(dim="time").plot(
            ax=ax,add_colorbar=False, zorder=2, x="cell_selection", 
        )

        plt.gca().set_facecolor("dimgray")
        max_lev = transport.where(transport.notnull(), drop = True).lev.max()
        max_lev -= max_lev % -100
        #max_lev = 400
        ax.set_ylim(max_lev, 0)

        cbar = plt.colorbar(fig)
        cbar.set_label("transport [kg s-1]")
        plt.suptitle(f"Horizontal fluxes over the {strait} - {model}")
        ax.grid(zorder=-1)
        
        # plot timeseries
        fig, ax = plt.subplots()

        if product == "water":
            (transport.sum(dim=["cell_selection", "lev"]) / 1e9).plot(label=strait)
            plt.ylabel("transport [Sv]")

        elif product == "carbon":
            transport.sum(dim=["cell_selection", "lev"]).plot(label=strait)
            plt.ylabel("transport mol s-1")


        plt.title(f"Horizontal fluxes over the {strait} - {model}")

        plt.legend()

#%% plitting the cells over depth

fig, ax = plt.subplots(dpi=300)

fig = transport.mean(dim="time").plot(
    ax=ax,add_colorbar=False, zorder=2, x="cell_selection", 
)

plt.gca().set_facecolor("dimgray")
max_lev = transport.where(transport.notnull(), drop = True).lev.max()
max_lev -= max_lev % -100
#max_lev = 400
ax.set_ylim(max_lev, 0)

cbar = plt.colorbar(fig)
cbar.set_label("transport [kg s-1]")
plt.suptitle(f"Horizontal fluxes over the {strait} - {model}")
ax.grid(zorder=-1)

# %% plotting timeseries

fig, ax = plt.subplots()

if product == "water":
    (transport.sum(dim=["cell_selection", "lev"]) / 1e9).plot(label=strait)
    plt.ylabel("transport [Sv]")

elif product == "carbon":
    transport.sum(dim=["cell_selection", "lev"]).plot(label=strait)
    plt.ylabel("transport mol s-1")


plt.title(f"Horizontal fluxes over the {strait} - {model}")

plt.legend()


#%% plot bathymetry

deptho = xr.open_dataset(thkcello_dir + filenames.replace("variable_Omon", "deptho_Ofx"))
deptho = func.preprocess_or_open_data(deptho)

fig, ax = plt.subplots(dpi = 300)

deptho.sel(x = slice(275, 295), y = 238).deptho.plot()

ax.set_ylim(1600, 0)