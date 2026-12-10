import numpy as np
import xarray as xr


# %%
def calc_dz(z, t):

    deptho = z["deptho"]
    lev_bnds = t["lev_bounds"]
    lev = t["lev"]

    thkcello = lev_bnds.isel(bnds=1) - lev_bnds.isel(bnds=0)
    thkcello.rename("thkcello")

    thkcello = thkcello.where(lev_bnds.isel(bnds=1) <= deptho)

    output_ds = xr.Dataset(
        {
            "thkcello": thkcello,
            "lev": lev,
            "x": t["x"],
            "y": t["y"],
            "deptho": deptho,
        }
    )

    return output_ds
