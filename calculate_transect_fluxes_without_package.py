#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec  2 13:38:06 2024

@author: cuunkoek
"""

import xarray as xr
import sys
import matplotlib.pyplot as plt

sys.path.append('/Users/cuunkoek/Documents/PhD/02_Data/')


import functions_to_calculate_transect_fluxes_witouth_a_package as func
import preprocessing as sf_prepro


#%%
straitlist = [#['Shetland_Channel', (58, -4, 60.5, -1)],
              #['Norwegian_Trench', (60.5, -1, 62, 7)],
              ['SF_Skagerrak', (56, 10, 61.5, 10)],
              ['SF_English_Channel', (49, 0, 53, -1)],
              ['Atlantic', [(58, -4, 60.5, -1), (60.5, -1, 62, 7)]],
              ['SF_Atlantic_test_straight', ((59, -4, 59, 9))]
              ]

modellist = ['ACCESS-ESM1-5', 
             'CanESM5',
             'CMCC-ESM2',
             'CESM2-WACCM',         # made thkcello
             'IPSL-CM6A-LR',        # timavg thkcello 1991-2020
             'NorESM2-LM',          # timavg thkcello 1991-2020
             ]

#%%


def preprocess_or_open_data(file):
    """
    Check if the input data is a string or a file, and handle accordingly.
    Preprocess the file using preprocessing.py

    """

    if isinstance(file, str):
        ds = xr.open_mfdataset(file, preprocess=sf_prepro._preprocess)
    elif isinstance(file, xr.Dataset):
        ds = sf_prepro._preprocess(file)
    else:
        raise TypeError(
            "Please provide either a string (file path) or an xarray Dataset."
        )

    return ds

#%%

data_dir = "/Users/cuunkoek/Documents/PhD/02_Data/00_processed_data/02_mod_1991-2020/00_gn_199101-202012/"
thkcello_dir = "/Users/cuunkoek/Documents/PhD/02_Data/00_processed_data/01_mod_noyear_vars/00_gn/"

model = modellist[0]

years = '199101-202012'

if model == 'CanESM5':
    member = 'r1i1p2f1'
else:
    member = 'r1i1p1f1'
if model == 'NorESM2-LM':
    grid = 'gr'
else:
    grid = 'gn'
     
filenames = f'variable_Omon_{model}_{member}_{grid}_{years}.nc'

if model == 'CESM2-WACCM':
    file_z = xr.open_dataset(f'{thkcello_dir}deptho_Ofx_{model}_{member}_{grid}.nc')
else:
    file_z = xr.open_dataset(f'{thkcello_dir}thkcello_Ofx_{model}_{member}_{grid}.nc')
    
file_t = xr.open_dataset(data_dir + filenames.replace("variable", "thetao"))
file_v = xr.open_dataset(data_dir + filenames.replace("variable", 'vo'))
file_u = xr.open_dataset(data_dir + filenames.replace("variable", 'uo'))



transect = straitlist[2]
strait = transect[0]
coords = transect[1]


#%%
v = preprocess_or_open_data(file_v)
u = preprocess_or_open_data(file_u)
t = preprocess_or_open_data(file_t)
z = preprocess_or_open_data(file_z)

if "thkcello" in z.variables:
    z = z
elif "deptho" in z.variables:
    z = func.calc_dz(z, t)

vi = v.isel(lev=0, time=0).load()
ui = u.isel(lev=0, time=0).load()
ti = t.isel(lev=0, time=0).load()

# calculate the indices, and the grid from the full dataset
indices = func.get_uv_indices(ti, strait, coords)

x_range = (min(indices.x) -1, max(indices.x) + 1)
y_range = (min(indices.y) -1, max(indices.y) + 1)
time_range = ('1991-01', '2020-12')

    
#%% create a plot with the indices, showing and saving is optional
func.indices_plot(indices, ti, "thetao", model, strait, x_range, y_range)

# subset the dataset for x range, y range and time range
t_sub = t.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))
v_sub = v.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))
u_sub = u.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))
    
# make sure that time is never in deltaz dims
if "time" in z.dims:
    deltaz_sub = z.mean(dim="time").sel(x=slice(*x_range), y=slice(*y_range)).thkcello

elif "time" not in z.dims:
    deltaz_sub = z.sel(x=slice(*x_range), y=slice(*y_range)).thkcello

x_width, y_width = func.calc_dxdy(ui, vi)

# mesh u and mesh v for the selected transect
x_width_sub = x_width.sel(x=slice(*x_range), y=slice(*y_range)).load()
y_width_sub = y_width.sel(x=slice(*x_range), y=slice(*y_range)).load()

# %% transform the product
#u_transformed, v_transformed = func.transform_Arakawa(grid, u_sub, v_sub)
#x_width_transf, y_width_transf = func.transform_Arakawa(grid, x_width_sub, y_width_sub)
    
deltazu, deltazv = func.calc_dz_faces(deltaz_sub)
    
x_vertical_plane_area = x_width.dxv * deltazv
y_vertical_plane_area = y_width.dyu * deltazu
    
u_transport = (u_sub.uo)# .uo * y_vertical_plane_area)
v_transport = (v_sub.vo)# .vo * x_vertical_plane_area)

# %%

x_array = xr.DataArray(indices.x, dims = ['location'])
y_array = xr.DataArray(indices.y, dims = ['location'])
lon_array = xr.DataArray(indices.lon, dims = ['location'])
lat_array = xr.DataArray(indices.lat, dims = ['location'])
u_v_array = xr.DataArray(indices.u_v, dims = ['location'])
u_dir_array = xr.DataArray(indices.dir_u, dims = ['location'])
v_dir_array = xr.DataArray(indices.dir_v, dims = ['location'])

with xr.set_options(keep_attrs=True):  
    u_selection = (u_transport.sel(x = x_array, y = y_array)).where(u_v_array == 'u')
    v_selection = (v_transport.sel(x = x_array, y = y_array) * v_dir_array).where(u_v_array == 'v')
    uv_u_selection = (u_transport.sel(x = x_array, y = y_array) * u_dir_array).where(u_v_array == 'u, v')

    uv_v_selection = (v_transport.sel(x = x_array, y = y_array) * v_dir_array).where(u_v_array == 'u, v')
    uv_u_selection['location'] = uv_u_selection.location +1
    
combined_array = (u_selection.fillna(0) + v_selection.fillna(0) + uv_u_selection.fillna(0) + uv_v_selection.fillna(0))

combined_array['lon'] = lon_array
combined_array['lat'] = lat_array
 
combined_array = combined_array.where(combined_array != 0).rename('transport')
#%%
combined_array = combined_array.assign_attrs(standard_name = 'sea_water_velocity',
                                             long_name = 'Sea Water Velocity',
                                             units = 'm s-1',
                                             )

total_transport_over_depth = combined_array.sum(dim = 'lev')
   
total_transport = total_transport_over_depth.sum(dim = 'location').rename('transport')

#%%

fig, ax = plt.subplots(dpi = 300)

fig = combined_array.mean(dim = 'time').plot(ax = ax, add_colorbar = False) # .contourf
plt.gca().set_facecolor('dimgray')
ax.set_ylim(400, 0)
ax.set_ylabel('Levels [m]')
cbar = plt.colorbar(fig)
cbar.set_label('transport [m s-1]')

plt.suptitle('Horizontal fluxes into the Atlantic ' + model)




