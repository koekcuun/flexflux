
import matplotlib.pyplot as plt
import xarray as xr
import sys
from tqdm import tqdm
import time

sys.path.append('/Users/cuunkoek/Github/budget_calculations/')
sys.path.append('/Users/cuunkoek/Github/manual_fluxes/')

import definitions as defs
import functions_to_calculate_transect_fluxes_witouth_a_package as func
from calculate_mass_transport_trough_transect import calc_transports


# %%

preprocess = func.preprocess_or_open_data


#%%
# if you want to loop trough multiple transects
transects_wanted = ['Skagerrak', 'English_Channel', 'Atlantic', 'oceanbox', 'northsea']
transects = {transect: defs.transects[transect] for transect in transects_wanted}

# %% running the function

product = 'tracer'
tracer_var = 'dissic'
years = '199101-202012'
#years = '207101-210012'
#years = '185001-210012'
yrs_strip = f"{years[0:4]}-{years[-6:-2]}"
strait = 'Skagerrak'

#model = "ACCESS-ESM1-5"  # Arakawa B
model = "CanESM5" # Arakawa C
    # "CanESM5-CANOE",
    # "CMCC-ESM2",  # Arakawa C
    # "CNRM-ESM2-1",
    # "IPSL-CM6A-LR",  # Arakawa C
    # # "MPI-ESM2-HR",
#model = "MPI-ESM1-2-LR"
    # "NorESM2-LM",  # Arakawa C
    # # "NorESM2-MM",  # Arakawa C
    # # "UKESM1-0-LL",
    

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
   
#%%

start = time.perf_counter()
indices, transport = calc_transports(
    model,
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
    save_dir = save_dir)

end = time.perf_counter()

elapsed = end - start
print(f'Time taken for the full function: {elapsed:.6f} seconds')


#%% in a loop

modellist = [
    #"ACCESS-ESM1-5",  # Arakawa B
    #"CanESM5",  # Arakawa C
    #"CanESM5-CANOE",# ERROR HERE
    #"CMCC-ESM2",  # Arakawa C
    #"CNRM-ESM2-1",
    #"IPSL-CM6A-LR",  # Arakawa C
    #"MPI-ESM1-2-HR",
    #"MPI-ESM1-2-LR",
    "NorESM2-LM",  # Arakawa C
    # "NorESM2-MM",  # Arakawa C
    # "UKESM1-0-LL",   
]

product = 'tracer'
#product = 'water'
tracer_var = 'dissic'

years_real = '189001-203012'

for years in [
        '185001-210012', 
        #'199101-202012', 
        #'207101-210012'
        
        ]:
#years = '185001-210012'
##years = '199101-202012'
##years = '207101-210012'

    yrs_strip = f"{years[0:4]}-{years[-6:-2]}"
    transects_wanted = [
        'Atlantic', 
        'Skagerrak', 
        'English_Channel', 
        #'oceanbox', 
        #'northsea'
        ]

    basedir = "/Users/cuunkoek/Documents/PhD/02_Data/00_processed_data/"
    data_dir = (f"{basedir}/00_gn/{years}/")
    save_dir = f"{basedir}horizontal_fluxes/"


    for model in modellist:
        print('\n' + model)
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
                model,
                strait, 
                coords,
                file_t,
                file_v,
                file_u,
                years = years_real,
                preprocess = preprocess,
                file_tracer = file_tracer,
                tracer_var = tracer_var,
                product = product,
                plot_grid = False,
                arrows = True,
                save_dir = save_dir)

#%%        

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


# #%% plot bathymetry

# deptho = xr.open_dataset(thkcello_dir + filenames.replace("variable_Omon", "deptho_Ofx"))
# deptho = func.preprocess_or_open_data(deptho)

# fig, ax = plt.subplots(dpi = 300)

# deptho.sel(x = slice(275, 295), y = 238).deptho.plot()

# ax.set_ylim(1600, 0)