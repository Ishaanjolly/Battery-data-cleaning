# Battery data cleaning

Update: 09/02/2022 - Clean the code in new_utils and time series data.. remove redundant lines of the code 
Update: 17/02/2022 - Added EFC's. Though code cleaning is required and some debugging. Finish this by 18/02

In this repository, we utilise the data from Sandia National Laboratories (SNL) at https://www.batteryarchive.org/list.html?time=0001. 
 
 ##  Goal of the project 

When tested for the state of health, each battery is tested with repeated charge and discharge cycles. These cycles are used to determine the number of times a battery could be used until it deteriorates. These cycles differ from the regular cycles in their charge and discharge curve behaviour and are subsequently observable for other features such as current, voltage, capacity, discharge capacity etc. Our project aims to differentiate the regular cycles from the test cycles. We consider the current [or voltage or charge] versus cycle time curves, as the test cycling is directly visible. Thus, we adopt a time series clustering method to differentiate between a test and a regular cycle. 


## Supervision 

The project was supervised by Dr Gonçalo Dos Reis [G.dosReis@ed.ac.uk] and Calum Strange [C.Strange-1@sms.ed.ac.uk] at the University of Edinburgh. 

 ## The repository contains following files: 
 
 `cycle_extraction.py`: Cycle data is cleane and converted to a pickle file for later usage in our predictions and storage. 
 
 `generate_plots.py`: This is a [temporary] plotting script made to plot curves of all of the interpolated variables
 
 `timeseries_extraction.py`: Time series data is cleaned and converted to a pickle file for later usage in our predictions and storage. 
 
 `Data cleaning.ipynb`: Python notebook with the implementation of the functions in  `new_utils`
 
 Module:
 
 `new_utils`: A new utility function made for purpose of data cleaning and time series clustering. 

 The module contains following files:  
  
 `new_utils_gen_helper.py`: This file contains several functions relate to data cleaning, the usage is explained within the file itself 
 
 `new_utits_interpolation.py`: This file contains the interpolation function, which we use to regularise the time series, and filling in the missing values through interpolation. 

 ## Method for running the scripts:


**Step 1**: Convert the time series data into pickle file by runing the script `timeseries_extraction.py`. It is important to store the data downloaded from SNL labs in Data folder. 

**Step 2**: Call the interpolation function in `new_utits_interpolation.py` from `Data_cleaning.py` and store the interpolated values in a pickle file 

**Step 3:** Begin the data transformation for time series by running the function `time_series_cluster`. This function is required for easy user interface: it will remove the cycles from cells with no data, as well as do zero padding to have all the series of the same length, and finally it will produce clusters. Due to the large nature of series, it is advised to store these values. 

**Step 4**: Use plot clusters from  `new_utits_interpolation.py` to plot see the differentiated normal cycles and test cycles.  Call `identify_test_cycles` to see the list of test cycles that were identified. 

**Step 5**: Now we move to the capacity values, we select the maximum capacity per cycle. To do this, call `generate_capacity_values` and `test_capacity_no_filter` from the `new_utits_interpolation.py`. 

**Step 6**: Use `plot_test_capacities` to see the test cycles in the capacity curve. 

**Step 7**: Now we interpolate the missing values between the test cycles using `capacity_interpolation`. 

**Step 8**: The end of life of the cells can be evaluated with the function  `EOL_evaluation`. Finally if the plots are required to be generated please use `plot_interpolated_capacity_temp_wise` for temperature wise plots or `plot_eol_batteries` for all batteries. 
