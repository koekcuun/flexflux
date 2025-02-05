# %% test one cell water balances

import matplotlib.pyplot as plt
import xarray as xr
import numpy as np
import sys
import pandas as pd

sys.path.append('/Users/cuunkoek/Github/budget_calculations/')
sys.path.append('/Users/cuunkoek/Github/manual_fluxes/')

import functions_to_calculate_transect_fluxes_witouth_a_package as func
import definitions as defs

# %%

years = "199101-202012"
#years = "207101-210012"

# TODO add CESM > use uo and vo, then use defs.modellist
modellist = [
    'ACCESS-ESM1-5', 
    'CanESM5', 
    'CMCC-ESM2', 
    'IPSL-CM6A-LR',
    'NorESM2-LM']
model = modellist[0]

# TODO assess preprocessing
preprocess = func.preprocess_or_open_data
settings_per_model = defs.settings_per_model
settings = settings_per_model[model]

def kg_m2_s_to_kg_s(ds, var, cell_area, x, y):
    ds_1 = ds[var] * cell_area
    ds_1 = (ds_1.sel(x = x, y = y)
            .assign_attrs({**ds[var].attrs,
                           'units': 'kg s-1'})
            )
    return ds_1

to_Sv = 1e-9

sec_per_month = 60 * 60 * 24 * 30
yrs_strip = f"{years[0:4]}-{years[-6:-2]}"

# %% Import model datasets (native grid)
basedir = "/Users/cuunkoek/Documents/PhD/02_Data/00_processed_data/"

data_dir = (f"{basedir}02_mod_{yrs_strip}/00_gn_{years}/")
noyear_data_dir = (f"{basedir}01_mod_noyear_vars/00_gn/")

#%%

def produce_one_cell_in_outflow(modellist, settings_per_model, time = False, lev = False):
    plotting_data = {}
    xlabels = []

    for model in modellist:
        print(model)
        settings = settings_per_model[model]
        xlabels.append(settings['xlabel'])
        
        # tested preprocess, doesnt change anything in the data
        file_v = xr.open_dataset(f"{data_dir}vmo_Omon_{model}_{settings['member']}_{settings['Ogrid']}_{years}.nc").pipe(preprocess)
        file_u = xr.open_dataset(f"{data_dir}umo_Omon_{model}_{settings['member']}_{settings['Ogrid']}_{years}.nc").pipe(preprocess)
    
        friver = xr.open_dataset(f"{data_dir}friver_Omon_{model}_{settings['member']}_gn_{years}.nc")
        friver = preprocess(friver).drop_duplicates('time')
        evs = xr.open_dataset(f"{data_dir}evs_Omon_{model}_{settings['member']}_gn_{years}.nc")
        evs = preprocess(evs).drop_duplicates('time')
        areacello = xr.open_dataset(f"{noyear_data_dir}areacello_Ofx_{model}_{settings['member']}_gn.nc").pipe(preprocess)

        zos = xr.open_dataset(f"{data_dir}zos_Omon_{model}_{settings['member']}_gn_{years}.nc")
        zos = preprocess(zos).drop_duplicates('time')

        pr = xr.open_dataset(f"{data_dir}pr_Amon_{model}_{settings['member']}_{settings['Agrid']}_{years}.nc")
        
        areacella = xr.open_dataset(f"{noyear_data_dir}areacella_fx_{model}_{settings['member']}_{settings['Agrid']}.nc")

        #file_v.load()
        #file_u.load()
        #friver.load()
        pr.load()
        #evs.load()
        #areacello.load()
        areacella.load()
    
        x = settings['x']
        y = settings['y']
        lat = file_u.sel(x = x, y = y).mean(dim = 'time').lat.item()
        lon = file_u.sel(x = x, y = y).mean(dim = 'time').lon.item()

        u_1 = file_u.sel(x = x, y = y)
        u_L = file_u.sel(x = x -1, y = y)
        v_1 = file_v.sel(x = x, y = y)
        v_B = file_v.sel(x = x, y = y-1)

        # TODO somehow precipitation stopped working
        if model != 'NorESM2-LM':
            pr = preprocess(pr).drop_duplicates('time')
            areacella = preprocess(areacella)
            #pr_1 = (pr.pr * areacella.areacella).to_dataset(name = 'pr')
            x_pr, y_pr = func.select_first_last_point(lat, lon, pr)
            pr_1 = kg_m2_s_to_kg_s(pr, 'pr', areacella.areacella, x_pr, y_pr)
            
        else:
            pr_1 = (pr.pr * areacella.areacella).to_dataset(name = 'pr')
            pr_1 = (pr_1.sel(lat = lat, lon = lon, method = 'nearest', drop = True)
                     .assign_attrs({**pr.pr.attrs,
                                    'units': 'kg s-1'})
                     ).pr
        
        
        friver_1 = kg_m2_s_to_kg_s(friver, 'friver', areacello.areacello, x, y)
        evs_1 = kg_m2_s_to_kg_s(evs, 'evs', areacello.areacello, x, y)

        zos_m3 = zos.zos * areacello.areacello
        
        if lev:
            if time:
                def select_data(ds):
                    ds = ds.isel(time = time)
                    if 'lev' in ds.dims:
                        ds = ds.isel(lev = lev)
                    return ds
                title = ("Water budget imbalance for one grid cell " + 
                         f"at lev index {lev} and time step {t}\n{yrs_strip}")
            else:
                def select_data(ds):
                    ds = ds.mean(dim = 'time')
                    if 'lev' in ds.dims:
                        ds = ds.isel(lev = lev)
                    return ds
                title = ("Water budget imbalance for one grid cell " +
                         f"at lev index {lev}, averaged over time\n{yrs_strip}")
        else:
            if time:
                def select_data(ds):
                    ds = ds.isel(time = time)
                    if 'lev' in ds.dims:
                        ds = ds.sum('lev')
                    return ds
                title = ("Water budget imbalance for one grid cell " +
                         f"integrated over depth at time step {t}\n{yrs_strip}")
            else:
                def select_data(ds):
                    ds = ds.mean('time')
                    if 'lev' in ds.dims:
                        ds = ds.sum('lev')
                    return ds
                title = ("Water budget imbalance for one grid cell " +
                         f"integrated over depth averaged over time\n{yrs_strip}")

        u_out = select_data(u_1.umo)
        u_in = select_data(u_L.umo)
        v_out = select_data(v_1.vmo)
        v_in = select_data(v_B.vmo)
            
        pr_cell = select_data(pr_1)
        friver_cell = select_data(friver_1)
        evs_cell = select_data(abs(evs_1))
            
        if time:
            std_plot = 0
            zos_t1 = zos_m3.isel(time=time+1, x=x, y=y)
            zos_t0 = zos_m3.isel(time=time, x=x, y=y)
            dV_dt = (zos_t1 - zos_t0) / sec_per_month  # Convert to m³/s over 1 month
        else:
            dV_dt = np.array(0)
            if lev:
                std_plot = (
                    #pr_1
                            + friver_1
                            - abs(evs_1)
                            - u_1.umo.isel(lev = lev) 
                            + u_L.umo.isel(lev = lev)
                            - v_1.vmo.isel(lev = lev)
                            + v_B.vmo.isel(lev = lev)
                            ).groupby('time.year').mean('time').std('year').item()
            else:
                std_plot = (
                    #pr_1
                            + friver_1
                            - abs(evs_1)
                            - u_1.umo.sum('lev') 
                            + u_L.umo.sum('lev')
                            - v_1.vmo.sum('lev')
                            + v_B.vmo.sum('lev')
                            ).groupby('time.year').mean('time').std('year').item()

        # Compute total balance
        flux_balance = (
            #pr_cell + 
            friver_cell - evs_cell +
                        u_in - u_out + v_in - v_out)
    
        plotting_data.update({model:
                              {'pr': pr_cell * to_Sv,
                               #'pr': 0,
                               'evs': evs_cell.item() * to_Sv,
                               'friver': friver_cell.item() * to_Sv,
                               'u_in':u_in.item() * to_Sv,
                               'u_out': - u_out.item() * to_Sv,
                               'v_in':v_in.item() * to_Sv,
                               'v_out': - v_out.item() * to_Sv,
                               'dVdt':dV_dt.item() * to_Sv,
                               'flux_balance': flux_balance.item() * to_Sv,
                               'std_plot': std_plot * to_Sv
                               }
                              }
                             )
            
    return plotting_data, title, xlabels

#%%
plotting_data, title, xlabels = produce_one_cell_in_outflow(modellist, 
                                                            settings_per_model, 
                                                            time = False, 
                                                            lev = False)
#%% make plot

def make_plot(plotting_data, title, xlabels):

    imbalance = []
    std_plot = []
    flux_names = {'u_in':"x transport to cell", 
                  'u_out':"x transport from cell", 
                  'v_in':"y transport to cell", 
                  'v_out':"y transport from cell",
                  'pr':"Precipitation", 
                  'evs':"Evaporation", 
                  'friver':"River Inflow",
                  'dVdt':"ΔV (height)"}

    for model in modellist:
        imbalance.append(plotting_data[model]['flux_balance'])
        std_plot.append(plotting_data[model]['std_plot'])

    flux_values = {}
    for flux in flux_names.keys():
        fluxes = []
        for model in modellist:
            fluxes.append(plotting_data[model][flux])
        
        flux_values.update({flux: fluxes})

    flux_colors = ['#AFDC8F', '#3D7317', '#92C5F9', '#004D99', 
                   '#876FD4', '#3D2785', '#CA6C0F', 'black']

    fig, axes = plt.subplots(2, 1, figsize=(8, 8), gridspec_kw={'height_ratios': [1, 3]})
    boxprops = dict(boxstyle='round', facecolor='white', alpha=0.8)
    # Top plot: Total imbalance
    f0 = axes[0].bar(modellist, imbalance, color='gray', alpha=0.7, 
                     yerr=std_plot, capsize=5)
    axes[0].bar_label(f0, labels = [f"{val:.2e}" if val != 0 else "" for val in imbalance], 
                      label_type='edge', padding = 2)
    axes[0].set_ylabel("Imbalance [Sv (mass)]")  
    axes[0].axhline(0, color='black', linewidth=0.8)    
    axes[0].set_ylim(-0.21, 0.21)
    # if '2100' in years:
    #     axes[0].set_ylim(-0.21, 0.21)
    # else:
    #     axes[0].set_ylim(-0.15, 0.12)
    axes[0].text(-0.5, 0.08, "Errorbar: std ∑fluxes", ha = 'left', bbox = boxprops)
  
    # Bottom plot: Stacked flux components
    positive_bottoms = np.zeros(len(modellist))
    negative_bottoms = np.zeros(len(modellist))
    
    hidden_values_per_model = {model: [] for model in modellist}

    for i, flux in enumerate(flux_values.keys()):
        values = np.array(flux_values[flux])
        positive_values = np.where(values >= 0, values, 0)
        negative_values = np.where(values < 0, values, 0)
        
        for model, val in zip(modellist, values):
            if abs(val) < 0.02 and val != 0:
                short_name = ("river" if "friver" in flux
                              else flux.replace('_', ' '))
                hidden_values_per_model[model].append(f"{short_name}: {val:.1e}")
    
        f2 = axes[1].bar(modellist, positive_values, bottom=positive_bottoms, label=flux_names[flux], color=flux_colors[i], alpha=0.8)
        axes[1].bar_label(f2, labels=[f"{val:.3f}" if abs(val) > 0.02 else "" for val in positive_values], label_type='center', fmt='%.2e')
        f3 = axes[1].bar(modellist, negative_values, bottom=negative_bottoms, color=flux_colors[i], alpha=0.8)
        axes[1].bar_label(f3, labels=[f"{val:.3f}" if abs(val) > 0.02 else "" for val in negative_values], label_type='center',fmt='%.2e')


        positive_bottoms += positive_values
        negative_bottoms += negative_values
        
    for i, model in enumerate(modellist):
        if hidden_values_per_model[model]:  # Only add a box if there's hidden data
             textstr = "\n".join(hidden_values_per_model[model])
             axes[1].text(i, -0.51, textstr, ha='center', fontsize=9, bbox=boxprops)
             # if '2100' in years:
             #     axes[1].text(i, -0.51, textstr, ha='center', fontsize=9, bbox=boxprops)
             # else:
             #     axes[1].text(i, -0.37, textstr, ha='center', fontsize=9, bbox=boxprops)

    axes[1].set_ylabel("Flux Contributions [Sv (mass)]")
    
    axes[1].set_title("Contributions of the different fluxes to the imbalance")
    axes[1].axhline(0, color='black', linewidth=0.8)
    axes[1].set_ylim(-0.54, 0.45)
    # if '2100' in years:
    #     axes[1].set_ylim(-0.54, 0.45)
    #     #axes[1].set_yticks([-0.5, -0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4])
    # else:
    #     axes[1].set_ylim(-0.39, 0.25)
    axes[1].set_xticklabels(xlabels)
    
    fig.suptitle(title)
    plt.legend(bbox_to_anchor = (1.03, -0.15), ncol = 4)
    plt.tight_layout()
    plt.show()

#%%

make_plot(plotting_data, title, xlabels)

#%% alternative plot with different y axes

def make_plot(plotting_data, title, xlabels):

    imbalance = []
    std_plot = []
    flux_names = {'u_in':"x transport to cell", 
                  'u_out':"x transport from cell", 
                  'v_in':"y transport to cell", 
                  'v_out':"y transport from cell",
                  'pr':"Precipitation", 
                  'evs':"Evaporation", 
                  'friver':"River Inflow",
                  'dVdt':"ΔV (height)"}

    for model in modellist:
        imbalance.append(plotting_data[model]['flux_balance'])
        std_plot.append(plotting_data[model]['std_plot'])

    flux_values = {}
    for flux in flux_names.keys():
        fluxes = []
        for model in modellist:
            fluxes.append(plotting_data[model][flux])
        
        flux_values.update({flux: fluxes})

    flux_colors = ['#AFDC8F', '#3D7317', '#92C5F9', '#004D99', 
                   '#876FD4', '#3D2785', '#CA6C0F', 'black']

    fig, axes = plt.subplot_mosaic([['upper left', 'upper right'],
                                     ['lower', 'lower']
                                     ],
                                   gridspec_kw = {'width_ratios': [4, 1],
                                                  'height_ratios': [1, 2]},
                                   figsize = (8.5,9))
    
    boxprops = dict(boxstyle='round', facecolor='white', alpha=0.8)
    # Top plot: Total imbalance
    f0 = axes['upper left'].bar(modellist[:-1], imbalance[:-1], color='gray', alpha=0.7, 
                     yerr=std_plot[:-1], capsize=5)
    axes['upper left'].bar_label(f0, labels = [f"{val:.2e}" if val != 0 else "" for val in imbalance[:-1]], 
                      label_type='center')
    axes['upper left'].set_ylabel("Imbalance [Sv (mass)]")  
    axes['upper left'].axhline(0, color='black', linewidth=0.8)    
    axes['upper left'].text(3.5, 0.0018, "Errorbar: std ∑fluxes", ha = 'right', bbox = boxprops)
    
    f1 = axes['upper right'].bar(modellist[-1], imbalance[-1], width=0.7, color='gray', alpha=0.7, 
                     yerr=std_plot[-1], capsize=5)
    axes['upper right'].set_xlim (-0.5, 0.5)
    axes['upper right'].bar_label(f1, labels = [f"{imbalance[-1]:.3f}" if imbalance[-1] != 0 else ""], 
                      label_type='center')
    axes['upper right'].set_ylabel("Imbalance [Sv (mass)]")
    axes['upper right'].axhline(0, color='black', linewidth=0.8)
    axes['upper right'].yaxis.tick_right()
    axes['upper right'].yaxis.set_label_position("right")
  
    # Bottom plot: Stacked flux components
    positive_bottoms = np.zeros(len(modellist))
    negative_bottoms = np.zeros(len(modellist))
    
    hidden_values_per_model = {model: [] for model in modellist}

    for i, flux in enumerate(flux_values.keys()):
        values = np.array(flux_values[flux])
        positive_values = np.where(values >= 0, values, 0)
        negative_values = np.where(values < 0, values, 0)
        
        for model, val in zip(modellist, values):
            if abs(val) < 0.033 and val != 0:
                short_name = ("river" if "friver" in flux
                              else flux.replace('_', ' '))
                hidden_values_per_model[model].append(f"{short_name}: {val:.1e}")
    
        f2 = axes['lower'].bar(modellist, positive_values, bottom=positive_bottoms, label=flux_names[flux], color=flux_colors[i], alpha=0.8)
        axes['lower'].bar_label(f2, labels=[f"{val:.3f}" if abs(val) > 0.033 else "" for val in positive_values], label_type='center', fmt='%.2e')
        f3 = axes['lower'].bar(modellist, negative_values, bottom=negative_bottoms, color=flux_colors[i], alpha=0.8)
        axes['lower'].bar_label(f3, labels=[f"{val:.3f}" if abs(val) > 0.033 else "" for val in negative_values], label_type='center',fmt='%.2e')


        positive_bottoms += positive_values
        negative_bottoms += negative_values
        
    for i, model in enumerate(modellist):
        if hidden_values_per_model[model]:  # Only add a box if there's hidden data
             textstr = "\n".join(hidden_values_per_model[model])
             
             axes['lower'].text(i, -0.37, textstr, ha='center', fontsize=9, bbox=boxprops)

    axes['lower'].set_ylabel("Flux Contributions [Sv (mass)]")
    
    axes['lower'].set_title("Contributions of the different fluxes to the imbalance")
    axes['lower'].axhline(0, color='black', linewidth=0.8)
    axes['lower'].set_ylim(-0.39, 0.25)
    axes['lower'].set_xticklabels(xlabels)
    
    fig.suptitle(title)
    plt.legend(bbox_to_anchor = (1.03, -0.15), ncol = 4)
    plt.tight_layout()
    plt.show()

#%%

make_plot(plotting_data, title, xlabels)


#%%
model = modellist[2]

settings = settings_per_model[model]

# tested preprocess, doesnt change anything in the data
file_v = xr.open_dataset(f"{data_dir}vmo_Omon_{model}_{settings['member']}_{settings['Ogrid']}_{years}.nc").pipe(preprocess)
file_u = xr.open_dataset(f"{data_dir}umo_Omon_{model}_{settings['member']}_{settings['Ogrid']}_{years}.nc").pipe(preprocess)

friver = xr.open_dataset(f"{data_dir}friver_Omon_{model}_{settings['member']}_gn_{years}.nc").pipe(preprocess)
evs = xr.open_dataset(f"{data_dir}evs_Omon_{model}_{settings['member']}_gn_{years}.nc").pipe(preprocess)
areacello = xr.open_dataset(f"{noyear_data_dir}areacello_Ofx_{model}_{settings['member']}_gn.nc").pipe(preprocess)
#masscello = xr.open_dataset(f"{data_dir}masscello_Omon_{model}_{settings['member']}_gn_{years}.nc").pipe(preprocess)
zos = xr.open_dataset(f"{data_dir}zos_Omon_{model}_{settings['member']}_gn_{years}.nc").pipe(preprocess)


pr = xr.open_dataset(f"{data_dir}pr_Amon_{model}_{settings['member']}_{settings['Agrid']}_{years}.nc")
areacella = xr.open_dataset(f"{noyear_data_dir}areacella_fx_{model}_{settings['member']}_{settings['Agrid']}.nc")

if model != 'NorESM2-LM':
    pr = preprocess(pr)
    areacella = preprocess(areacella)

x = settings['x']
y = settings['y']
lat = file_u.sel(x = x, y = y).mean(dim = 'time').lat.item()
lon = file_u.sel(x = x, y = y).mean(dim = 'time').lon.item()

u_1 = file_u.sel(x = x, y = y)
u_L = file_u.sel(x = x -1, y = y)
v_1 = file_v.sel(x = x, y = y)
v_B = file_v.sel(x = x, y = y-1)

if model == 'NorESM2-LM':
    pr_1 = pr.pr * areacella.areacella
    pr_1 = (pr_1.sel(lat = lat, lon = lon, method = 'nearest', drop = True)
            .assign_attrs({**pr.pr.attrs,
                           'units': 'kg s-1'})
            )
else:
    x_pr, y_pr = func.select_first_last_point(lat, lon, pr)
    pr_1 = kg_m2_s_to_kg_s(pr, 'pr', areacella.areacella, x_pr, y_pr)

friver_1 = kg_m2_s_to_kg_s(friver, 'friver', areacello.areacello, x, y)
evs_1 = kg_m2_s_to_kg_s(evs, 'evs', areacello.areacello, x, y)


imbalance_series = []
seasons = []

# Define seasons based on month indices
season_labels = ["DJF", "MAM", "JJA", "SON"]
season_months = {12: "DJF", 1: "DJF", 2: "DJF",
                 3: "MAM", 4: "MAM", 5: "MAM",
                 6: "JJA", 7: "JJA", 8: "JJA",
                 9: "SON", 10: "SON", 11: "SON"}

# zos_m3 = zos.zos * areacello.areacello
# dV_dt = (zos_m3.diff(dim="time") / sec_per_month).isel(x=x, y=y)

for t in range(len(u_1.time) - 1): 
    
    pr_cell = pr_1.isel(time = t)
    friver_cell = friver_1.isel(time = t)
    evs_cell = abs(evs_1).isel(time = t)
    
    u_out = u_1.isel(time = t).umo.isel(lev = 2) #sum('lev').umo
    u_in = u_L.isel(time = t).umo.isel(lev = 2) #.sum('lev').umo
    v_out = v_1.isel(time = t).vmo.isel(lev = 2) #.sum('lev').vmo
    v_in = v_B.isel(time = t).vmo.isel(lev = 2) #.sum('lev').vmo
    
    flux_balance = (pr_cell + friver_cell - evs_cell + 
                    u_in - u_out
                    + v_in - v_out)
    
    imbalance_series.append(flux_balance.item())
    month = u_1.time.dt.month.isel(time=t).item()
    seasons.append(season_months[month])
    
imbalance_ds = (u_L.umo.isel(lev = 2) - u_1.umo.isel(lev = 2) #.sum('lev').umo
                +  v_B.vmo.isel(lev = 2) - v_1.vmo.isel(lev = 2) #.sum('lev').vmo 
                )

#%%


fig, ax1 = plt.subplots(dpi = 300)
plt.gca().set_facecolor("dimgray")

#file_u.umo.(where(transport != 0).sel(x = slice(270, 295), y = slice (226, 245)).mean('time').sum('lev').umo.plot()

#%%
fig, ax1 = plt.subplots(dpi = 300)

ax2 = ax1.twinx()

u = (u_L.umo - u_1.umo).isel(lev = 2).sel(time = slice('2000-01', '2005-12'))
u.plot(label = 'u (x-1, y) - u (x, y)', ax = ax1)
#u_L.umo.isel(lev = 2).sel(time = slice('2000-01', '2005-12')).plot(
#    label = 'u (x-1, y)', ax = ax1) #.sum('lev').umo 
v = (v_B.vmo - v_1.vmo).isel(lev = 2).sel(time = slice('2000-01', '2005-12'))
v.plot(label = 'v (x, y-1) - v (x, y)', ax = ax1) #.sum('lev').vmo 
#v_B.vmo.isel(lev = 2).sel(time = slice('2000-01', '2005-12')).plot(
#    label = 'v (x, y-1)', ax = ax1) # .sum('lev').vmo
#(masscello.masscello * areacello.areacello).sel(
#    time = slice('2000-01', '2005-12')).isel(x = x, y = y, lev = 2).plot(
#        label = 'massa', ax = ax2, color = 'black')        
ax1.legend(ncol = 4)
#ax2.legend(loc = 'lower left')
#ax2.set_xlabel('cean Grid-Cell Mass [kg]')
plt.title(model)

#%%
fig, ax1 = plt.subplots(dpi = 300)

ax2 = ax1.twinx()

u = (u_L.umo - u_1.umo).isel(lev = 2).sel(time = slice('2000-01', '2005-12'))
v = (v_B.vmo - v_1.vmo).isel(lev = 2).sel(time = slice('2000-01', '2005-12'))
(u + v).plot(label = 'u totaal + v totaal', ax = ax1) 
#(masscello.masscello * areacello.areacello).sel(
#    time = slice('2000-01', '2005-12')).isel(x = x, y = y, lev = 2).plot(
#        label = 'massa', ax = ax2, color = 'black')        
ax1.legend(loc = 'lower left')
ax2.legend(loc = 'upper right')
ax1.set_xlabel('cean Grid-Cell Mass [kg]')
ax2.set_xlabel('cean Grid-Cell Mass [kg]')
plt.title(model)

#%%
fig, ax = plt.subplots(dpi = 300)
imbalance_ds.plot()
plt.title(model)
plt.show()

#%%
fig, ax = plt.subplots(dpi = 300)
#(masscello.masscello * areacello.areacello).isel(x = x, y = y).isel(lev = 2).plot()
plt.title(model)
plt.show()


#%%
# # Convert to numpy array for stats
imbalance_series = np.array(imbalance_series)
df = pd.DataFrame({"Imbalance": imbalance_series, "Season": seasons})

#Compute statistical properties
mean_imbalance = np.mean(imbalance_series)
std_imbalance = np.std(imbalance_series)
max_imbalance = np.max(np.abs(imbalance_series))

# tolerance = mean_imbalance + 2 * std_imbalance 
fig, ax = plt.subplots(dpi = 300)
plt.figure(figsize=(7,5))
plt.hist(imbalance_series, bins=20, color='royalblue', alpha=0.7, edgecolor='black')
plt.axvline(0, color='black', linestyle='dashed', linewidth=1)
plt.axvline(mean_imbalance, color='red', linestyle='dashed', linewidth=1, label=f"Mean: {mean_imbalance:.2e}")
#plt.axvline(tolerance, color='green', linestyle='dashed', linewidth=1, label=f"2σ Threshold: {tolerance:.2e}")
#plt.axvline(-tolerance, color='green', linestyle='dashed', linewidth=1)
plt.xlabel("Imbalance (kg/s)")
plt.ylabel("Frequency")
plt.title(f"Distribution of Water Budget Imbalances for one cell over time\n{model}")
plt.legend()
plt.show()

# # Plot histograms per season
# plt.figure(figsize=(10, 6))
# g = sns.FacetGrid(df, col="Season", col_order=season_labels, col_wrap=2, sharex=True, sharey=True)
# g.map(sns.histplot, "Imbalance", bins=20, kde=True, color="royalblue")

# # Set titles and layout
# g.set_titles("{col_name} Season")
# g.fig.suptitle("Seasonal Distribution of Water Budget Imbalances", fontsize=14)
# plt.tight_layout()
# plt.show()
