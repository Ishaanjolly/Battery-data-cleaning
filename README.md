[![Code Grade](https://api.codiga.io/project/32843/status/svg)](https://app.codiga.io/project/32843/dashboard)

##  Data 

In this repository, we largely focus on the data derived from [Battery Archive](https://www.batteryarchive.org). It's curates data from various papers. For our project we largely focus on the data from Sandia National Laboratories (SNL). However, the package now contains the functionality to deal with any data from Battery Archive. 
However, please note that post the data download from Battery Archive, it is important to store the data by respective groups to their specific directories seperately. For intance:
`SNL`, `HNEI`, `CALCE`, `OX` etc. directories 


##  Goal of the project 

When tested for the state of health, each battery is tested with repeated charge and discharge cycles. These cycles are used to determine the number of times a battery could be used until it deteriorates. These cycles differ from the regular cycles in their charge and discharge curve behaviour and are subsequently observable for other features such as current, voltage, capacity, discharge capacity etc. Our project aims to differentiate the regular cycles from the test cycles. We consider the current [or voltage or charge] versus cycle time curves, as the test cycling is directly visible. Thus, we adopt a time series clustering method to differentiate between a test and a regular cycle. 


## Supervision 

The project was kindly supervised by Dr Gonçalo dos Reis [G.dosReis@ed.ac.uk] and Calum Strange [C.Strange-1@sms.ed.ac.uk] at the University of Edinburgh. 

## The repository contains following files: 

  
 `timeseries_extraction.py`: Time series data is cleaned and converted to a pickle file for later usage in our predictions and storage. 


 The `new_utils` module contains following files:  
  
 `new_utils_gen_helper.py`: Contains several functions, mostly responsible for streamlining the data cleaning process and also the time series clustering.
 
 `new_utils_interpolation.py`: Contains the interpolation function, which we use to regularise the time series, and filling in the missing values through interpolation. 

 `new_utls_full_cycles.py`: Contains the code to detect full cycles through various algorithms exploiting the length and charge of cells.

 `new_utlis_report.py` : Contains code for making the report. The functions included within this are exclusive for visualisation purposes only.
 
 `new_utils_tests.py`: Facilitates testing of data to ensure the data is correctly loaded for examination and analysis. 

 An `examples` folder containing various implementation of functions listed in above modules is provided for easing user experience. 

 ## Installation:

Please clone the repository, and run `pip install requirements.txt` to install all dependencies. 


## Full cycles (exclusive to SNL):

A complete cycle is typically defined as when a cell is discharged it from 100% to 0% or charged from 0% to 100%. We can assume that all cells LFC/NMC/NCA_XXc_0-100_Y-YC_M can be claimed to have been cycled 'fully'. 
We imagine the length of these 'full cycles' for such cells to be the same. Therefore, to find the complete cycles of other cells, we use the cycle length from one of the cycles of a cell charged from 0% to 100% and compares its cycle length to that of  LFC/NMC/NCA_XXc_20-80_Y-YC_M 
and LFC/NMC/NCA_XXc_40-60_Y-YC_M cells. A complete cycle would have the value closer to the 'one', the whole ratio. Therefore, we concern ourselves with detecting such whole ratios to find full cycles. 

Representations: *XX: Temperature of the cell, Y-YC_M: Charge and discharge.


## Further questions on the code:

For any further questions on the code, please feel free to contact Ishaan Jolly [ijolly1997@gmail.com]. 





