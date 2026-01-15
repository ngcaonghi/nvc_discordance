# Neurovascular Discordance: Biophysical Modeling of Negative BOLD
 
**Contact:** Nghi Nguyen, nguyenc[at]cbs[dot]mpg[dot]de

## Project Overview

This project investigates the biophysical mechanisms underlying *neurovascular discordance*, a phenomenon where BOLD fMRI signals oppose the underlying metabolic rate (e.g., negative BOLD during increased neural activity). 


## Repository Structure


```text
.
├── config/                     # Configuration files
├── data/                       # Data directory (not synced to Git)
├── notebooks/                  # Jupyter Notebooks for analysis & visualization
├── results/                    # Outputs 
├── scripts/                    # Execution scripts for batch processing
├── src/                        # Source code package 
│   ├── __init__.py 
│   ├── models/                 # Core biophysical & neural equations
│   │   ├── mcbr.py             # Multicompartment BOLD Response model (Havlicek-Uludag)
│   │   └── mcbr_parameters.py  # Physiological parameter priors & bounds
│   ├── optimize/               # Inversion schemes & Cost functions
│   ├── preprocess/             # Signal processing (Hb correction, filtering)
│   └── utils/                  # Helper functions (e.g., I/O, parallelization)
├── environment.yml             # Conda environment definition
├── setup.py                    # Setup script to install 'src' as a package
└── README.md                   # This file