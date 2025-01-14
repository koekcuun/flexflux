# %%
import matplotlib.pyplot as plt
import xarray as xr
from tqdm import tqdm

import functions_to_calculate_transect_fluxes_witouth_a_package as func

# %%
straitlist = {
    "Shetland_Channel": [[58, -4], [60.5, -1]],
    "Norwegian_Trench": [[60.5, -1], [62, 7]],
    "SF_Skagerrak": [[56, 10], [61.5, 10]],
    "SF_English_Channel": [[49, 0], [53, -1]],
    "Atlantic": [[58, -4], [60.5, -1], [62, 7]],
    "Atlantic_r": [[62, 7], [60.5, -1], [58, -4]],
    "SF_Atlantic_test_straight": [[59, -4], [59, 9]],
    "north_fail": [[63, 2], [63, 3]],
    "north": [[63, -2], [63, 3]],
    "south": [[61, 0], [61, 3]],
    "east": [[61, 3], [63, 3]],
    "west": [[61, 0], [63, -2]],
    "oceanbox": [[64, -2], [64, 3], [60, 3], [60, -2], [64, -2]],
}
modellist = [
    "ACCESS-ESM1-5",
    "CanESM5",
    "CMCC-ESM2",
    "CESM2-WACCM", 
    "IPSL-CM6A-LR",
    "NorESM2-LM",  
]
model = modellist[0]
strait = "Atlantic"
product = 'water'

# %% Import model datasets
data_dir = (
      "/Users/cuunkoek/Documents/PhD/02_Data/00_processed_data/02_mod_1991-2020/00_gn_199101-202012/"
    # "/Users/matthew/Library/CloudStorage/OneDrive-SharedLibraries-NIOZ/"
    # + "NoSE rogue modelling - Documents/General/"
    # + "Modeldata for testing StraitFlux/"
)
thkcello_dir = "/Users/cuunkoek/Documents/PhD/02_Data/00_processed_data/01_mod_noyear_vars/00_gn/"
save_dir = (
    "/Users/cuunkoek/Documents/PhD/02_Data/00_processed_data/horizontal_fluxes/"
)

years = "199101-202012"
if model == "CanESM5":
    member = "r1i1p2f1"
else:
    member = "r1i1p1f1"
if model == "NorESM2-LM":
    grid = "gr"
else:
    grid = "gn"
filenames = f"variable_Omon_{model}_{member}_{grid}_{years}.nc"

if model == "CESM2-WACCM":
    file_z = xr.open_dataset(f"{thkcello_dir}deptho_Ofx_{model}_{member}_{grid}.nc")
else:
    file_z = xr.open_dataset(f"{thkcello_dir}thkcello_Ofx_{model}_{member}_{grid}.nc")

file_t = xr.open_dataset(data_dir + filenames.replace("variable", "thetao"))
file_v = xr.open_dataset(data_dir + filenames.replace("variable", "vo"))
file_u = xr.open_dataset(data_dir + filenames.replace("variable", "uo"))
file_c = xr.open_dataset(data_dir + filenames.replace("variable", "dissic"))
coords = func.reformat_coords(straitlist[strait])

# TODO change preprocessing to xmip preprocessing

v = func.preprocess_or_open_data(file_v)
u = func.preprocess_or_open_data(file_u)
t = func.preprocess_or_open_data(file_t)
z = func.preprocess_or_open_data(file_z)
c = func.preprocess_or_open_data(file_c)

if "thkcello" in z.variables:
    z = z
elif "deptho" in z.variables:
    z = func.calc_dz(z, t)

# %% Calculate the indices from the full dataset
vi = v.isel(lev=0, time=0).load()
ui = u.isel(lev=0, time=0).load()
ti = t.isel(lev=0, time=0).load()

grid = func.check_Arakawa(ui, vi, ti, model)

indices = func.get_uv_indices(ti, strait, coords, grid)

x_range = (indices.Tx.min() - 1, indices.Tx.max() + 1)
y_range = (indices.Ty.min() - 1, indices.Ty.max() + 1)
time_range = func.reformat_years(years)

# subset the dataset for x range, y range and time range
t_sub = t.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))
v_sub = v.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))
u_sub = u.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))

# make sure that time is never in deltaz dims
if "time" in z.dims:
    z = z.mean(dim="time").sel(x=slice(*x_range), y=slice(*y_range))

z_sub = z.sel(x=slice(*x_range), y=slice(*y_range))

# %% PLOTTING
fig, ax = plt.subplots(dpi=300)
for y in t_sub.y:
    ax.axhline(y + 0.5, c="xkcd:dark", alpha=0.2)
    for x in t_sub.x:
        if t_sub.thetao.isel(time=0, lev=0).sel(y=y, x=x).notnull().data:
            ax.scatter(x, y, c="xkcd:dark", alpha=0.5, s=5)
for x in t_sub.x:
    ax.axvline(x + 0.5, c="xkcd:dark", alpha=0.2)
for i, section in indices.iterrows():
    ax.scatter(section.Tx, section.Ty, c="xkcd:strawberry", s=5)
    if "u" in section.u_v:
        # TODO fix this plot so that it works with the ux and uy coordinates and 
        # not only the Tx and Ty indices
        ax.plot(
            [section.Tx, section.Tx + 0.5 * section.dir_u],
            [section.Ty, section.Ty],
            c="xkcd:strawberry",
        )
        ax.plot(
            [section.Tx + 0.5 * section.dir_u, section.Tx + 0.5 * section.dir_u],
            [section.Ty - 0.5, section.Ty + 0.5],
            c="xkcd:dodger blue",
        )
    if "v" in section.u_v:
        ax.plot(
            [section.Tx, section.Tx],
            [section.Ty, section.Ty + 0.5 * section.dir_v],
            c="xkcd:strawberry",
        )
        ax.plot(
            [section.Tx - 0.5, section.Tx + 0.5],
            [section.Ty + 0.5 * section.dir_v, section.Ty + 0.5 * section.dir_v],
            c="xkcd:dodger blue",
        )
ax.scatter(indices.loc[0].Tx, indices.loc[0].Ty, c="xkcd:dodger blue", s=5, zorder=10)
ax.set_aspect(1)
ax.set_xlabel("x (u)")
ax.set_ylabel("y (v)")
ax.set_title(f'gridcells selected {model} {strait}')

# %%
transports = {"u_velocity": {}, "v_velocity": {}, "u_flux": {}, "v_flux": {}}

# TODO if arakawa a use uo and vo, if arakawa_b use:
    # u_rolled_y
    # v_rolled_x

for i, row in tqdm(indices.iterrows(), total = indices.shape[0]):
    
    # TODO this is an important change!!!
    transports["u_velocity"][i] = u.uo.sel(x=row.ux, y=row.uy) * row.dir_u
    transports["v_velocity"][i] = v.vo.sel(x=row.vx, y=row.vy) * row.dir_v

for i, row in tqdm(indices.iterrows(), total = indices.shape[0]):
    transports["u_flux"][i] = (
        transports["u_velocity"][i]
        * row.dist_y
        * z.thkcello.sel(x=row.Tx, y=row.Ty)
        * 1000
    )
   
    transports["v_flux"][i] = (
        transports["v_velocity"][i]
        * row.dist_x
        * z.thkcello.sel(x=row.Tx, y=row.Ty)
        * 1000
    )
    if product == 'carbon':
        transports["u_flux"][i] = (
            transports["u_flux"][i]
            * c.dissic.sel(x=row.Tx, y=row.Ty)
        )
        transports["v_flux"][i] = (
            transports["u_flux"][i]
            * c.dissic.sel(x=row.Tx, y=row.Ty)
        )
        
# TODO this step is slow, why?
# TODO deal with non-Arakawa A grids

#%%
u_velocities = xr.concat(transports['u_velocity'].values(), dim = 'cell_selection').assign_coords(
    {'cell_selection': range(len(indices))})
v_velocities = xr.concat(transports['v_velocity'].values(), dim = 'cell_selection').assign_coords(
    {'cell_selection': range(len(indices))})
# TODO now this doesnt work anymore because the indices are different. 
v_fluxes = xr.concat(transports['v_flux'].values(), 
                     dim = 'cell_selection',
                     # this seems to work but I dont exactly know how
                     coords = 'minimal', 
                     compat = 'override'
                     ).assign_coords(u_velocities.coords)
u_fluxes = xr.concat(transports['u_flux'].values(), 
                     dim = 'cell_selection',
                     coords = 'minimal',
                     compat = 'override'
                     ).assign_coords(v_velocities.coords)

#%%

transport = v_fluxes.fillna(0) + u_fluxes.fillna(0)
transport = transport.where(transport != 0)

transport = transport.assign_coords(u_velocities.coords).where(transport != 0).assign_attrs(
    standard_name = "horizontal_flux",
    long_name = 'Horizontal flux',
    units = 'm3 s-1')

# %%

fig, ax = plt.subplots(dpi=300)

fig = transport.mean(dim="time").plot(ax=ax, x = 'cell_selection', add_colorbar=False, zorder = 2)
plt.gca().set_facecolor("dimgray")
max_lev = transport.where(transport.notnull(), drop = True).lev.max()
max_lev -= max_lev % -100
ax.set_ylim(max_lev, 0)

cbar = plt.colorbar(fig)
cbar.set_label("transport [m3 s-1]")
plt.suptitle(f"Horizontal fluxes over the {strait} - {model}")
ax.grid(zorder = -1)

# %%

fig, ax = plt.subplots()

if product == 'water':
    (transport.sum(dim = ['cell_selection', 'lev']) / 1e6).plot(label=strait)
    plt.ylabel('transport [Sv]')
    
elif product == 'carbon':
    transport.sum(dim = ['cell_selection', 'lev']).plot(label=strait)
    plt.ylabel('transport mol s-1')


plt.title(f"Horizontal fluxes over the {strait} - {model}")

plt.legend()

#%%

savename = f'{save_dir}{strait}_{product}_fluxes_{model}_{years}.nc'
transport.to_dataset(name = 'transport').to_netcdf(savename)

