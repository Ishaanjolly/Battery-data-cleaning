# Battery-data-cleaning

In this repository we will be cleaning the Sandia National Laboratories (SNL) battery dataset obtained from https://www.batteryarchive.org/list.html?time=0001. The goal of this project is to ensure the data is cleaned adequately for subsequent machine learning predictions on battery life. 

In order to run the scripts ensure that the following: 

 - Ensure that the scripts are run in order of their definitions 
 - Ensure that path of the scripts are correctly set 
 
 ==================================================================================================================================================================
 
 The repository contains following files: 
 
 `helper.py`: Creates the step_time and in_cycle_time values for each cycle within the time series
 
 `snl_extraction_copy.py`: The cleaned data is mapped to python dictionary for later usage. It is stored in form of a pickle object `snl_timeseries_cleaned.pkl`
 
 `snl_extraction.py`: Cycle data is mapped to a python dictionary, and stored in form of a pickle object `snl_cycle_data.pkl`
 
 `interpolation.py`: The data obtained in `snl_timeseries_cleaned.pkl` is re-indexed and anamolous cycles values which are have a step_time over a threshold are removed. The resulting file is stored in `snl_interpld.pkl` 
 
 `extend.py`: To ensure that every cycle within the time series has the same length the data is extended to maximum length of each series. The resulting file is stored in `snl_extend_interpld.pkl`
 
 `Data cleaning.copy.ipynb`: Our final goal to filter the test cycles from the normal cycles done via time series clustering are done in this python notebook. 
 
 
