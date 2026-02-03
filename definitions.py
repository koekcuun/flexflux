
import numpy as np
from xmip.preprocessing import correct_units, rename_cmip6
import xarray as xr
import regionmask
from matplotlib.path import Path

#%%

basedir = (
    "/Users/cuunkoek/Documents/PhD/02_Data/00_processed_data/"
)


transects = {
    # Skagerrak for visualization [[53, 9], [60, 7.5]] 
    # Skagerrak for calculations: [[53, 9], [61.5, 7]]
    "Shetland_Channel": [[58, -4], [60.5, -1]],
    "Norwegian_Trench": [[60.5, -1], [62, 7]],
    "Skagerrak": [[61.5, 7], [53, 9]], # from upper to lower, so to the right of the transect flux is positive!
    "English_Channel": [[49, 0], [53, -1]],
    "Atlantic": [[58, -4], [60.5, -1], [62, 7]],
    "Atlantic_r": [[62, 7], [60.5, -1], [58, -4]],
    "SF_Atlantic_test_straight": [[59, -4], [59, 9]],
    "north_fail": [[63, 2], [63, 3]],
    "north": [[63, -2], [63, 3]],
    "south": [[61, 0], [61, 3]],
    "east": [[61, 3], [63, 3]],
    "west": [[61, 0], [63, -2]],
    "oceanbox": [[64, -2], [64, 3], [60, 3], [60, -2], [64, -2]], 
    'northsea': [[58, -5], [60.5, -1], [62, 7], # atlantic LET OP! changed -4 to -5
                 [61.5, 7], [53, 9],  #Skagerrak (but turned around!)
                 [52, 9],   # extra point
                 [49, 0], [51, -1], # English Channel LET OP!! changed 53 to 51
                 [58, -4] # last point = first point
                 ]
}

modellist = [
    "ACCESS-ESM1-5",  # Arakawa B
    "CanESM5",  # Arakawa C
    "CanESM5-CANOE",
    "CMCC-ESM2",  # Arakawa C
    "CNRM-ESM2-1",
    "IPSL-CM6A-LR",  # Arakawa C
    # "MPI-ESM2-HR",
    "MPI-ESM1-2-LR",
    "NorESM2-LM",  # Arakawa C
    # "NorESM2-MM",  # Arakawa C
    # "UKESM1-0-LL",
    
    
]

settings_per_model = {'ACCESS-ESM1-5': {'member': 'r1i1p1f1',
                                        'Ogrid': 'gn',
                                        'Agrid': 'gn',
                                        'col': '#0072BD',
                                        'marker': '.'
                                    },
                         'CanESM5': {'member': 'r1i1p2f1',
                                     'Ogrid': 'gn',
                                     'Agrid': 'gn',
                                     'col':'#D95319',
                                     'marker':"d"
                                     },
                         'CanESM5-CANOE': {'member':'r1i1p2f1',
                                   'Ogrid':'gn',
                                   'Agrid': 'gn',
                                   'col':'#D95319',
                                   'marker': 'x'
                                   },
                         'CMCC-ESM2': {'member': 'r1i1p1f1',
                                       'Ogrid': 'gn',
                                       'Agrid': 'gn',
                                       'col':'#EDB120',
                                       'marker': '.',
                                       },
                         'CNRM-ESM2-1': {'member':'r1i1p1f2',
                                         'Ogrid':'gn',
                                         'Agrid': 'gr',
                                         'col':'#7E2F8E',
                                         'marker': '.',
                                         },
                         'IPSL-CM6A-LR': {'member': 'r1i1p1f1',
                                       'Ogrid': 'gn',
                                       'Agrid': 'gr',
                                       'col':'#77AC30',
                                       'marker': '.'
                                       },
                         'MPI-ESM1-2-HR': {'member':'r1i1p1f1',
                                         'Ogrid':'gn',
                                         'Agrid': 'gn',
                                         'col':'#4DBEEE',
                                         'marker': "d"
                                         },
                         'MPI-ESM1-2-LR': {'member':'r1i1p1f1',
                                         'Ogrid':'gn',
                                         'Agrid': 'gn',
                                         'col':'#4DBEEE',
                                         'marker': 'x'
                                         },
                         'NorESM2-LM': {'member': 'r1i1p1f1',
                                        'Ogrid': 'gr',
                                        'Agrid': 'gn',
                                        'col':'#A2142F',
                                        'marker': '.',
                                        },
                         # 'NorESM2-MM': {'member': 'r1i1p1f1',
                         #                'Ogrid': 'gr',
                         #                'Agrid': 'gn',
                         #                'col':'#A2142F',
                         #                },
                         # 'UKESM1-0-LL': {'member': 'r1i1p1f2',
                         #                'Ogrid': 'gn',
                         #                'Agrid': 'gn',
                         #                'col':'x',
                         #                },
                         
                         
                         
                         }

settings_per_model_for_plotting_fluxes_maps = {'ACCESS-ESM1-5': {'x': 281,
                                                                 'y': 235,
                                                                 'xlabel': 'ACCESS-ESM1-5\nx: 281, y: 235',
                                                                 },
                                               'CanESM5': {'x': 284,
                                                           'y': 237,
                                                           'xlabel': 'CanESM5\nx: 284, y: 237',
                                                           },
                                               'CMCC-ESM2': {'x': 285,
                                                             'y': 237,
                                                             'xlabel': 'CMCC-ESM2\nx: 285, y: 237',
                                                             },
                                               'IPSL-CM6A-LR': {'x': 285,
                                                                'y': 277,
                                                                'xlabel': 'IPSL-CM6A-LR\nx: 285, y: 277',
                                                                },
                                               'NorESM2-LM': {'x': 110,
                                                              'y': 311,
                                                              'xlabel': 'NorESM2-LM\nx: 110, y: 311',
                                                              }
                                               }

NorthSea_array = np.array(
    [
        [-1, 53],  # start EC transect
        [0, 49],  # end EC transect, = bottom left
        [9.5, 49],  # extra point = bottom right
        [9, 53],  # start SK transect
        [7, 61.5],  # end SK transect = top right
        [7, 62],  # start Norwegian trench transect
        [-1, 60.5],  # end Norwegian trench transect and start Shetland Channel transect
        [-4, 58],  # end Shetland channel transect transect = top left
    ]
)

OceanBox_array = np.array(
    [
     [-2, 64], 
     [3, 64], 
     [3, 60], 
     [-2, 60], 
     [-2, 64]
     ]
    )



def preprocess(ds, show_time_idx=False, change_latlon = False, change_time = False):
    
    #ds = rename_cmip6(ds)

    # correct longitude to -90 90
    if change_latlon:
        attrs_lon = ds.lon.attrs
        ds.coords["lon"] = (ds.coords["lon"] + 180) % 360 - 180
        ds = ds.sortby(ds.lon)
        ds.lon.attrs = attrs_lon

    # correct time index
    if change_time and ("time" in ds.indexes):
        if show_time_idx:
            print("time index =", ds.time.dtype)

        if ds.time.dtype != "<M8[ns]":
            if show_time_idx:
                print("changing", ds.time.dtype, "to datetime64[ns]")
            datetimeindex = (
                ds.indexes["time"]
                .to_datetimeindex(unsafe=True, time_unit = 'ns')
                .to_period("M")
                .to_timestamp()
            )
        else:
            datetimeindex = ds.indexes["time"].to_period("M").to_timestamp()
        ds["time"] = datetimeindex
        
        ds = ds.drop_duplicates(dim = 'time')

    # correct lev name
    if "olevel" in ds.indexes:
        ds = ds.rename({"olevel": "lev"})

    # # correct lev units
    # if "lev" in ds.indexes:
    #     if ds.lev.units in ["centimeters", "cm"]:
    #         with xr.set_options(keep_attrs=True):
    #             ds["lev"] = ds.lev / 100
    #             ds["lev"].attrs["units"] = "m"
    
    if not 'sos' in ds.variables:
        ds = correct_units(ds)

    return ds


area_360x180 = xr.open_dataset(basedir + "00_gn/00_noyear/gridarea_360x180.nc").pipe(
    preprocess
)

def calc_all_transport_units(ds, rho = 1026):
    
    sec_per_year = 60 * 60 * 24 * 365
    
    if "transport_m3_sec" in ds:
        ds['transport_Sv_vol'] = ds.transport_m3_sec / 1e6
        ds['transport_kg_sec'] = ds.transport_m3_sec * rho
        ds['transport_Sv_mass'] = ds.transport_kg_sec / 1e9
        ds['transport_kg_yr'] = ds.transport_kg_sec * sec_per_year
        ds['transport_m3_yr'] = ds.transport_m3_sec * sec_per_year
    elif "transport_Sv_vol" in ds:
        ds['transport_m3_sec'] = ds.transport_Sv_vol * 1e6
        ds['transport_kg_sec'] = ds.transport_m3_sec * rho
        ds['transport_kg_yr'] = ds.transport_kg_sec * sec_per_year
        ds['transport_Sv_mass'] = ds.transport_kg_sec / 1e9
        ds['transport_m3_yr'] = ds.transport_m3_sec * sec_per_year
    elif "transport_kg_sec" in ds:
        ds['transport_Sv_mass'] = ds.transport_kg_sec / 1e9
        ds['transport_kg_yr'] = ds.transport_kg_sec * sec_per_year
        ds['transport_m3_sec'] = ds.transport_kg_sec / rho
        ds['transport_Sv_vol'] = ds.transport_m3_sec / 1e6
        ds['transport_m3_yr'] = ds.transport_m3_sec * sec_per_year
    elif "transport_kg_yr" in ds:
        ds['transport_m3_sec'] = ds.transport_m3_yr / sec_per_year
        ds['transport_Sv_vol'] = ds.transport_m3_sec / 1e6
        ds['transport_kg_sec'] = ds.transport_m3_sec * rho
        ds['transport_kg_yr'] = ds.transport_kg_sec * sec_per_year
        ds['transport_Sv_mass'] = ds.transport_kg_sec / 1e9
    else:
        raise ValueError("Dataset has to contain one of the variables " +
                         "transport_m3_sec, transport_Sv, transport_kg_sec, transport_m3_yr.")
    
    ds.transport_m3_sec.attrs["units"] = "m3 s-1"
    ds.transport_Sv_vol.attrs["units"] = "Sv (1e6 m3 s-1)"
    ds.transport_Sv_mass.attrs["units"] = "Sv (1e9 kg s-1)"
    ds.transport_m3_yr.attrs["units"] = "m3 yr-1"
    ds.transport_kg_sec.attrs["units"] = "kg s-1"
    ds.transport_kg_yr.attrs["units"] = "kg yr-1"
    
    return ds

def calc_all_units_carbon(ds, variable, molmassa):
    
    sec_per_year = 60 * 60 * 24 * 365
    
    if f"{variable}_mol" in ds:
        ds[f'{variable}_g'] = ds[f'{variable}_mol'] * molmassa
        ds[f'{variable}_kg'] = ds[f'{variable}_g'] / 1000
        ds[f'{variable}_petamol'] =ds[f'{variable}_mol'] / 1e15
        ds[f'{variable}_1e12mol'] = ds[f'{variable}_mol'] / 1e12
    elif f"{variable}_kg" in ds:
        ds[f'{variable}_g'] = ds[f'{variable}_kg'] * 1000
        ds[f'{variable}_mol'] = ds[f'{variable}_g'] / molmassa
        ds[f'{variable}_petamol'] = ds[f'{variable}_mol'] / 1e15
        ds[f'{variable}_1e12mol'] = ds[f'{variable}_mol'] / 1e12
    elif f"{variable}_mol_sec" in ds:
        ds[f'{variable}_g_sec'] = ds[f"{variable}_mol_sec"] * molmassa
        ds[f'{variable}_kg_sec'] = ds[f'{variable}_g_sec'] / 1000
        ds[f'{variable}_kg_yr'] = ds[f'{variable}_kg_sec'] * sec_per_year
        ds[f"{variable}_mol_yr"] = ds[f"{variable}_mol_sec"] * sec_per_year
        ds[f"{variable}_petamol_yr"] = ds[f"{variable}_mol_yr"] / 1e15
        ds[f"{variable}_1e12mol_yr"] = ds[f"{variable}_mol_yr"] / 1e12
    elif f'{variable}_kg_sec' in ds:
        ds[f'{variable}_g_sec'] = ds[f'{variable}_kg_sec'] * 1000
        ds[f'{variable}_kg_yr'] = ds[f'{variable}_kg_sec'] * sec_per_year
        ds[f'{variable}_mol_sec'] = ds[f'{variable}_g_sec'] / molmassa
        ds[f'{variable}_mol_yr'] = ds[f'{variable}_mol_sec'] * sec_per_year
        ds[f'{variable}_petamol_yr'] = ds[f'{variable}_mol_yr'] / 1e15
        ds[f'{variable}_1e12mol_yr'] = ds[f'{variable}_mol_yr'] / 1e12
    else:
        raise ValueError("Dataset has to contain one of the variables " +
                         f"{variable}_mol, {variable}_kg.")
    
    # ds.transport_mol_sec.attrs["units"] = "mol s-1"
    # ds.transport_g_sec.attrs["units"] = "g s-1"
    # ds.transport_kg_sec.attrs["units"] = "kg s-1"
    # ds.transport_kg_yr.attrs["units"] = "kg yr-1"
    # ds.transport_mol_yr.attrs["units"] = "mol yr-1"
    # ds.transport_petamol_yr.attrs["units"] = "Pmol yr-1"
    # ds.transport_1e12_yr.attrs["units"] = "1e12 mol yr-1"
    
    return ds


def split_in_outflow(ds, var):    
    with xr.set_options(keep_attrs=True): 
        ds_inflow = ds.where(ds[var] > 0).sum(dim=["lev", "cell_selection"])
        ds_outflow = ds.where(ds[var] < 0).sum(dim=["lev", "cell_selection"])

    return ds_inflow, ds_outflow


def m3stoSV(x):
    return x / 1e6


def SVtom3s(x):
    return x * 1e6

def sum_region_for_2d_tracer_vars(ds, var, landmaskfile, 
                             area_360x180 = area_360x180, region = NorthSea_array):
    
    mask = regionmask.Regions([region], names="NorthSea").mask(ds)
    
    ds_ns = ds.where(mask == 0, drop=True).where(
        landmaskfile.sftlf < 50, drop=True
    )
    
    units = ds_ns[var].units.replace('s', 'sec').split('/')
    ds_ns = ((ds_ns[var] * area_360x180.cell_area)
             .to_dataset(name = f'transport_{units[0]}_{units[-1]}')
             .sum(['lat', 'lon'])
             .assign_attrs({**ds_ns.attrs,
                            'units': f'{units[0]} {units[-1]}-1'})
             )    
    
    return ds_ns

def sum_region_volume(da, landmaskfile, region = NorthSea_array):
    
    mask = regionmask.Regions([region], names="NorthSea").mask(da)
    
    da_ns = da.where(mask == 0, drop=True).where(
        landmaskfile.sftlf < 50, drop=True
    )
    
    da_ns = da_ns.sum(['lat', 'lon', 'lev'])
    
    return da_ns


#indices has to be the indices of a closed circle such as North Sea or Oceabox
def get_inside_from_indices(indices, ti):
    
    polygon_path = Path(indices[['Tx', 'Ty']].to_numpy())
    
    x_vals, y_vals = np.meshgrid(ti.x.values, ti.y.values, indexing="xy")
    points = np.column_stack([x_vals.ravel(), y_vals.ravel()])
    
    inside_mask = polygon_path.contains_points(points)
    inside_mask = inside_mask.reshape(x_vals.shape)
    inside_mask = xr.DataArray(inside_mask,
                               coords={"y": ti.y, "x": ti.x},
                               dims=["y", "x"]
                               )
    
    return ti.where(inside_mask, drop=True)
    
    
    
