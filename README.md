# flexflux

The flexflux package was written to calculate water or tracer fluxes over a flexible transect in CMIP6 models. It could also be used to calculate salinity or heat fluxes, but it has not been designed to specifically do so.  The code was originally inspired by [StraitFlux](https://github.com/susannawinkelbauer/StraitFlux) but has been substantially modified.
The package is flexible in which transects, which tracers and which models it can be used for. 

At the moment of writing, the package can only be used for Arakawa-C oriented grids, but it could be developed further to be able to work with Arakawa-A and B orientations. 

No regridding of the CMIP6 ocean grids is done, keeping the original resolution and boundaries intact. 

The CMIP6 variables vmo and umo (mass transport) are used. Further development will add vo and uo (velocity) variables to be able to also use the package on models that don't have mass transport publicly available. 

## Core concepts to understand

### CMIP6 models

CMIP6 models are the models used in the sixth climate model intercomparison project. 

### Arakawa grids

There are different types of Arakawa grids.

There is an interesting discussion on the grid definitions in CMIP6 models, which states that without the grid information in the metadata it is complicated to do calculations on tracers and u and v fluxes.
https://discourse.pangeo.io/t/interpolate-onto-different-arakawa-grid-positions/4560/9

This pacakge deals with the different Arakawa orientations the models might have by looking at a arbitrary point in the middle of the grid in three datasets (a tracer dataset, a u transport dataset and a v transport dataset), and comparing the latitudes and longitudes of the u and v datasets to the tracer dataset. This will determine the Arakawa-A, Arakawa-B and Arakawa-C datasets, and in which way the datasets are staggered (North-East, South-West, North-West and South-East). This definition is needed to select the correct gridcells for the datasets, to have a closed transect and calculate total fluxes. After the gridcells are selected, the Arakawa-grid and stagger are checked again to make sure that the orientation at the location of the transect is the same as the grid and stagger on the arbitraty middle point.
