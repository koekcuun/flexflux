# %%
import matplotlib.pyplot as plt
import xarray as xr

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
    "CESM2-WACCM",  # made thkcello
    "IPSL-CM6A-LR",  # timavg thkcello 1991-2020
    "NorESM2-LM",  # timavg thkcello 1991-2020
]
model = modellist[1]
strait = "Atlantic"

# %% Import model datasets
data_dir = (
    #  "//Users/cuunkoek/Documents/PhD/02_Data/00_processed_data/testdata_straitflux/"
    "/Users/matthew/Library/CloudStorage/OneDrive-SharedLibraries-NIOZ/"
    + "NoSE rogue modelling - Documents/General/"
    + "Modeldata for testing StraitFlux/"
)
thkcello_dir = data_dir

years = "201001-201012"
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
coords = func.reformat_coords(straitlist[strait])

v = func.preprocess_or_open_data(file_v)
u = func.preprocess_or_open_data(file_u)
t = func.preprocess_or_open_data(file_t)
z = func.preprocess_or_open_data(file_z)

if "thkcello" in z.variables:
    z = z
elif "deptho" in z.variables:
    z = func.calc_dz(z, t)

# %% Calculate the indices from the full dataset
vi = v.isel(lev=0, time=0).load()
ui = u.isel(lev=0, time=0).load()
ti = t.isel(lev=0, time=0).load()

indices = func.get_uv_indices(ti, strait, coords)
x_range = (indices.x.min() - 1, indices.x.max() + 1)
y_range = (indices.y.min() - 1, indices.y.max() + 1)
time_range = ("1991-01", "2020-12")

# subset the dataset for x range, y range and time range
t_sub = t.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))
v_sub = v.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))
u_sub = u.sel(x=slice(*x_range), y=slice(*y_range), time=slice(*time_range))

# make sure that time is never in deltaz dims
if "time" in z.dims:
    z_sub = z.mean(dim="time").sel(x=slice(*x_range), y=slice(*y_range))
else:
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
    ax.scatter(section.x, section.y, c="xkcd:strawberry", s=5)
    if "u" in section.u_v:
        ax.plot(
            [section.x, section.x + 0.5 * section.dir_u],
            [section.y, section.y],
            c="xkcd:strawberry",
        )
        ax.plot(
            [section.x + 0.5 * section.dir_u, section.x + 0.5 * section.dir_u],
            [section.y - 0.5, section.y + 0.5],
            c="xkcd:dodger blue",
        )
    if "v" in section.u_v:
        ax.plot(
            [section.x, section.x],
            [section.y, section.y + 0.5 * section.dir_v],
            c="xkcd:strawberry",
        )
        ax.plot(
            [section.x - 0.5, section.x + 0.5],
            [section.y + 0.5 * section.dir_v, section.y + 0.5 * section.dir_v],
            c="xkcd:dodger blue",
        )
ax.scatter(indices.loc[0].x, indices.loc[0].y, c="xkcd:dodger blue", s=5, zorder=10)
ax.set_aspect(1)
ax.set_xlabel("x (u)")
ax.set_ylabel("y (v)")

# %%
transports = {"u_velocity": {}, "v_velocity": {}, "u_flux": {}, "v_flux": {}}
for i, row in indices.iterrows():
    transports["u_velocity"][i] = u.uo.sel(x=row.x, y=row.y) * row.dir_u
    transports["v_velocity"][i] = v.vo.sel(x=row.x, y=row.y) * row.dir_v
for i, row in indices.iterrows():
    transports["u_flux"][i] = (
        transports["u_velocity"][i]
        * row.dist_y
        * z.thkcello.sel(x=row.x, y=row.y)
        * 1000
    )
    transports["v_flux"][i] = (
        transports["v_velocity"][i]
        * row.dist_x
        * z.thkcello.sel(x=row.x, y=row.y)
        * 1000
    )
# TODO concatenate elements of transports with dims (indices, lev, time)
# TODO deal with non-Arakawa A grids

# %% transform the product
# u_transformed, v_transformed = func.transform_Arakawa(grid, u_sub, v_sub)
# x_width_transf, y_width_transf = func.transform_Arakawa(grid, x_width_sub, y_width_sub)

# deltazu, deltazv = func.calc_dz_faces(deltaz_sub)

# x_vertical_plane_area = x_width.dxv * deltazv
# y_vertical_plane_area = y_width.dyu * deltazu

# u_transport = u_sub.uo  # .uo * y_vertical_plane_area)
# v_transport = v_sub.vo  # .vo * x_vertical_plane_area)

# %%
# x_array = xr.DataArray(indices.x, dims="location")
# y_array = xr.DataArray(indices.y, dims="location")
# lon_array = xr.DataArray(indices.lon, dims="location")
# lat_array = xr.DataArray(indices.lat, dims="location")
# u_v_array = xr.DataArray(indices.u_v, dims="location")
# u_dir_array = xr.DataArray(indices.dir_u, dims="location")
# v_dir_array = xr.DataArray(indices.dir_v, dims="location")

# with xr.set_options(keep_attrs=True):
#     u_selection = (u_transport.sel(x=x_array, y=y_array) * u_dir_array).where(
#         u_v_array == "u"
#     )
#     v_selection = (v_transport.sel(x=x_array, y=y_array) * v_dir_array).where(
#         u_v_array == "v"
#     )
#     uv_u_selection = (u_transport.sel(x=x_array, y=y_array) * u_dir_array).where(
#         u_v_array == "uv"
#     )

#     uv_v_selection = (v_transport.sel(x=x_array, y=y_array) * v_dir_array).where(
#         u_v_array == "uv"
#     )

#     uv_selection = uv_u_selection.fillna(0) + uv_v_selection.fillna(0)

# combined_array = (
#     u_selection.fillna(0) + v_selection.fillna(0) + uv_selection.fillna(0)
#     # + uv_u_selection.fillna(0)
#     # + uv_v_selection.fillna(0)
# )

# combined_array["lon"] = lon_array
# combined_array["lat"] = lat_array
# combined_array = combined_array.where(combined_array != 0, drop=True).rename(
#     "transport"
# )

# # %%
# combined_array = combined_array.assign_attrs(
#     standard_name="sea_water_velocity",
#     long_name="Sea Water Velocity",
#     units="m s-1",
# )

# total_transport_over_depth = combined_array.sum(dim="lev")

# total_transport = total_transport_over_depth.sum(dim="location").rename("transport")

# %%

# fig, ax = plt.subplots(dpi=300)

# fig = combined_array.mean(dim="time").plot(ax=ax, add_colorbar=False)  # .contourf
# plt.gca().set_facecolor("dimgray")
# max_lev = combined_array.lev.max()
# max_lev -= max_lev % -100
# ax.set_ylim(max_lev, 0)
# ax.set_ylabel("depth [m]")
# cbar = plt.colorbar(fig)
# cbar.set_label("transport [m s-1]")
# plt.suptitle(f"Horizontal fluxes over the {strait} - {model}")
# ax.grid()

# # %%

# fig, ax = plt.subplots()

# total_transport_EC.plot(label="EC")
# total_transport_atl.plot(label="Atl")
# transport_sk.plot(label="SK")

# total = total_transport_EC + total_transport_atl + transport_sk
# total.plot(label="total")

# plt.title(total.mean(dim="time"))

# plt.legend()
