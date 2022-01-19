# Battery-data-cleaning

In this repository we will be cleaning the Sandia National Laboratories (SNL) battery dataset obtained from https://www.batteryarchive.org/list.html?time=0001. The goal of this project is to ensure the data is cleaned adequately for subsequent machine learning predictions on battery life. 

In order to run the scripts ensure that the following: 

 - Ensure that the scripts are run in order of their definitions 
 - Ensure that path of the scripts are correctly set 
 
 
 'helper.py': Creates the step_time and in_cycle_time values for each cycle within the time series
 
 'snl_extraction_copy.py': The cleaned data is mapped to python dictionary for later usage. It is stored in form of a pickle object 'snl_timeseries_cleaned.pkl'
