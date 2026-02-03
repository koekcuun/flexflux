import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
import xarray as xr
import definitions as defs
import seaborn as sns
import scipy

#%%

def add_arrow(ax, params, color, width):

    head_width_min = 0.5

    ax.arrow(
        x=params["x"],
        y=params["y"],
        dx= params["dx"],
        dy=params["dy"],
        width=width,
        head_width=max((1.6 * width), head_width_min),
        head_length=params["head_length"],
        fc=color,
        ec=color,
        transform=ccrs.PlateCarree(),
        zorder=2,
        alpha=0.9,
    )

    return width


def add_text(ax, mean_flux, std_flux, params, color, scientific, one_row = False,
             pre_text = ""):

    if one_row:
        sep = " ± "
    else:
        sep = "\n± "
    if scientific:
        text = (pre_text +
            np.format_float_scientific(abs(mean_flux), precision=2, exp_digits=1)
            + sep
            + np.format_float_scientific(std_flux, precision=1, exp_digits=1)
        )
    else:
        text = pre_text + f"{abs(mean_flux):.2f}" + sep + f"{std_flux:.2f}"

    t = ax.text(
        x = params['text_x'],
        y = params['text_y'],
        s = text,
        fontsize=12,
        ha=params['text_ha'],
        va=params['text_va'],
        color=color,
        transform=ccrs.PlateCarree(),
    )
    t.set_bbox({"facecolor": "white", "alpha": 1, "edgecolor": "black"})



def plot_fluxes_fig(transects, unit, width_factor, scientific, ds_2d, var_2d,
                    fluxes, plotting_params, model, volume, annual_sum_fluxes_mean,
                    annual_sum_fluxes_std, percentage, vmin = 0, vmax = 3):

    fig, ax = plt.subplots(
        subplot_kw={"projection": ccrs.PlateCarree()}, figsize=(9, 8)
    )

    ax.add_feature(cfeature.LAND, color="lightgrey")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)

    ax.set_extent([-15, 15, 43, 69], crs=ccrs.PlateCarree())   
    
    im = ds_2d[var_2d].mean(dim = 'time').plot(
        ax = ax,
        transform = ccrs.PlateCarree(),
        cmap = "Blues",
        vmin = vmin, 
        vmax = vmax,
        alpha = 1,
        add_colorbar = False)
    
    plt.colorbar(im, 
                 ax=ax, 
                 shrink=0.7, 
                 extend = 'both',
                 label=f'{ds_2d[var_2d].long_name}  [{ds_2d[var_2d].units}]')
    

    for name, coords in transects.items():

        for i in range(len(coords) - 1):
            startlon, endlon, startlat, endlat = (
                coords[i][1],
                coords[i + 1][1],
                coords[i][0],
                coords[i + 1][0],
            )
            ax.plot(
                [startlon, endlon],
                [startlat, endlat],
                label=name,
                color="black",
                linewidth=4,
            )

        mean_in = fluxes[f'{name}_in'][f'mean_{unit}']
        mean_out = fluxes[f'{name}_out'][f'mean_{unit}']
        
        std_in = fluxes[f'{name}_in'][f'std_{unit}']
        std_out = fluxes[f'{name}_out'][f'std_{unit}']
        
        params_in = plotting_params[f'{name}_in']
        params_out = plotting_params[f'{name}_out']

        width_in = mean_in / width_factor
        width_out = abs(mean_out) / width_factor

        add_arrow(ax, params_in, "blue", width_in)
        add_arrow(ax, params_out, "red", width_out)

        add_text(ax, mean_in, std_in, params_in, "blue", scientific = scientific)
        add_text(ax, mean_out, std_out, params_out, "red", scientific = scientific)


    tot_pr_mean = fluxes['net_pr'][f'mean_{unit}']
    tot_pr_std = fluxes['net_pr'][f'std_{unit}']
    
    add_text(ax, tot_pr_mean, tot_pr_std, 
             params = plotting_params['net_pr'], 
             color = "black", scientific = scientific,
             one_row = True,
             pre_text = 'total net precipitation:\n')

    width_pr = tot_pr_mean / width_factor
    add_arrow(ax, plotting_params['net_pr'], "black", width_pr)

    if model in ["ACCESS-ESM1-5", "CanESM5", "CMCC-ESM2", "IPSL-CM6A", "NorESM2-LM"]:
        
        tot_friver_mean = fluxes['friver'][f'mean_{unit}']
        tot_friver_std = fluxes['friver'][f'std_{unit}']
        
        add_text(ax, tot_friver_mean, tot_friver_std,
                 params = plotting_params['friver'], 
                 color = "black", 
                 scientific = scientific, one_row = True,
                 pre_text = 'total river inflow:\n')

        width_friver = tot_friver_mean / width_factor
        add_arrow(ax, plotting_params['friver'], "black", width_friver)
    
    volume_str = np.format_float_scientific(volume, precision=2, exp_digits=1)
    total_mean = annual_sum_fluxes_mean[f'transport_{unit}'].item()
    total_std = annual_sum_fluxes_std[f'transport_{unit}'].item()
    total_mean_m3 = annual_sum_fluxes_mean['transport_m3_yr'].item()
    total_std_m3 = annual_sum_fluxes_std['transport_m3_yr'].item()
    unit_str = annual_sum_fluxes_mean[f'transport_{unit}'].units
    total_mean_m3_str = np.format_float_scientific(total_mean_m3, precision=2, exp_digits=1)
    total_std_m3_str = np.format_float_scientific(total_std_m3, precision=2, exp_digits=1)
    
    if scientific:
        total_mean_str = np.format_float_scientific(total_mean, precision=2, exp_digits=1)
        total_std_str = np.format_float_scientific(total_std, precision=2, exp_digits=1)
    else:
        total_mean_str = f"{total_mean:.2f}"
        total_std_str = f"{total_std:.2f}"
    
    text_outside = (
        "\nTotal yearly difference: "
        + total_mean_str + " ± " + total_std_str + unit_str
        + '\nTotal volume: ' + volume_str 
        + " $m^3$\nTotal yearly difference: "
        + total_mean_m3_str + " ± " + total_std_m3_str
        + f" $m^3$ ({percentage}% of total volume)"
        )

    ax.text(
        -14.5,
        42,
        text_outside,
        fontsize=12,
        ha="left",
        va="top",
        color="black",
        transform=ccrs.PlateCarree(),
    )
    
    t_top = ax.text(
        -14.5,
        68.4,
        f"All units in {unit_str}\n± interannual variability",
        fontsize=12,
        ha="left",
        va="top",
        color="black",
        transform=ccrs.PlateCarree(),
    )
    t_top.set_bbox(dict(facecolor="white", alpha=1, edgecolor="black"))

    plt.title(f"Water fluxes in the North Sea as represented by {model}")
    plt.show()

#%%

def plot_modeled_and_observed_per_season(seasonal_data, obs_var, color, modelname, vmin, vmax):
    # make a plot of 8 subplots, with the toprow the modeled data, and the 
    # bottom row the observed data. With some adjustments, this code can also be used
    # to plot present-day and future data. 
    
    fig,axs = plt.subplots(nrows = 2, ncols = 4,
                           subplot_kw = {'projection': ccrs.Orthographic(0,55)},
                           figsize = (8, 4),
                           layout = 'constrained')
    
    for i in range(len(seasonal_data)):
        season = ['DJF', 'MAM', 'JJA', 'SON'][i]
        ds = seasonal_data[season]['modeldata']
        name_top = seasonal_data[season]['name_top']
        name_bottom = seasonal_data[season]['name_bottom']
               
        ax_top = axs[0, i]
        
        ax_top.set_extent([-15, 12, 45, 66])
        ax_top.coastlines(resolution = '50m')
        gl = ax_top.gridlines(draw_labels = True, color = 'black', alpha = 0.3)
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {'size': 8}
        gl.ylabel_style = {'size': 8}
        
        im = ds.plot(ax = ax_top, 
                     vmin = vmin,
                     vmax = vmax,
                     cmap = color,
                     transform = ccrs.PlateCarree(),
                     add_colorbar = False
                     )
        
        ax_top.set_title(season, style = 'italic', size = 10)
        ax_top.annotate(name_top, size = 9, rotation = 0, style = 'italic',
                      textcoords = 'offset points',
                      xy = (0, 0.5),
                      xytext = (-ax_top.yaxis.labelpad - 80, 0),
                      ha = 'right',
                      va = 'center')


        ax_bottom = axs[1, i]
    
        ax_bottom.set_extent([-15, 12, 45, 66])
        ax_bottom.coastlines(resolution = '50m')
        gl = ax_bottom.gridlines(draw_labels = True, color = 'black', alpha = 0.3)
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {'size': 8}
        gl.ylabel_style = {'size': 8}
        
        ax_bottom.scatter(
            x = seasonal_data[season]['observations'].longitude,
            y = seasonal_data[season]['observations'].latitude,
            vmin = vmin,
            vmax = vmax,
            s=20,
            c=seasonal_data[season]['observations'][obs_var],
            cmap=color,
            transform = ccrs.PlateCarree(),
        )
        
        ax_bottom.set_title('')
        ax_bottom.annotate(name_bottom, size = 9, rotation = 0, style = 'italic',
                      textcoords = 'offset points',
                      xy = (0, 0.5),
                      xytext = (-ax_top.yaxis.labelpad - 80, 0),
                      ha = 'right',
                      va = 'center')
        
    cax = fig.add_axes([1.01, 0.1, 0.025, 0.70]) #Left, bottom, right and top boundaries
        
    cb = fig.colorbar(im, 
                          cax = cax,
                          label = f"{seasonal_data['DJF']['modeldata'].long_name} [{seasonal_data['DJF']['modeldata'].units}]",
                          extend = 'both'
                          )
    cb.ax.tick_params(labelsize = 8)
    offset = cb.ax.get_yaxis().get_offset_text()
    offset.set_size(8)
        
        
    plt.suptitle('')
    plt.suptitle(f"Modeled vs observed seasonal mean {seasonal_data['DJF']['modeldata'].long_name} {modelname}",
                 fontsize = 12)
    
    plt.show()     
    
#%%
def plot_correlation_model_observation_all_models(modellist,
                                                  climate_data_dir,
                                                  var, 
                                                  longitude_array,
                                                  latitude_array, 
                                                  time_array,
                                                  x,
                                                  min_ax, max_ax):

    numplots = len(modellist)
    ncols = 3
    nrows = round(numplots / 3)
    
    fig, axs = plt.subplots(ncols = ncols, 
                            nrows = nrows, 
                            dpi = 300, 
                            figsize = (ncols * 3, nrows * 3 + 1))
    axs = axs.flatten()

    for i in range(numplots):
        name = modellist[i]
    
        if name == 'CanESM5':
            member = 'r1i1p2f1'
        else:
            member = 'r1i1p1f1'
        
        ds = xr.open_dataset(climate_data_dir + f'{var}_Omon_{name}_{member}_dis360x180_185001-210012_NoSE.nc')
        ds = defs.preprocess(ds, change_time = True)
        ds_selection = (ds.sel(lon = longitude_array, lat = latitude_array, time = time_array, method = 'nearest'))[var].to_dataframe()

        y = ds_selection[var]
        
        sns.regplot(x = x, 
                    y = y, 
                    ax = axs[i], 
                    line_kws=dict(color="r"), 
                    #scatter_kws={'s':10}
                    )
    
        #ax.set_aspect('equal')
        axs[i].set_xlim(min_ax, max_ax)
        axs[i].set_ylim(min_ax, max_ax)
    
        lims = [
            np.min([axs[i].get_xlim(), axs[i].get_ylim()]),  # min of both axes
            np.max([axs[i].get_xlim(), axs[i].get_ylim()]),  # max of both axes
            ]

        # now plot both limits against eachother
        axs[i].plot(lims, lims, 'k-', alpha=0.75, zorder=2, label = 'perfect model')

    
        axs[i].set_title(name)
        axs[i].set_ylabel(f'modeled {ds[var].units}]')
        axs[i].set_xlabel(f'observed [{ds[var].units}]')
    
        mask = ~np.isnan(x) & ~np.isnan(y)
        slope, intercept, r_value, p_value, std_err = scipy.stats.linregress(x[mask], y[mask])
        axs[i].text(min_ax + 1, max_ax - 2, 'R2 = ' + str(round(r_value **2,3)))

    plt.suptitle(f'{ds[var].long_name} modeled vs observed') 
    plt.tight_layout()      
    plt.show()
    
#%%


