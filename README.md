# Battery-data-cleaning

In this repository utilising the data from Sandia National Laboratories (SNL) at https://www.batteryarchive.org/list.html?time=0001. 
 
 ##  Goal of the project 

When tested for state of health each batteries, batteries are tested with repeated cycles of charge and discharge. These cycles are used to determine number of times a battery could be used until it deteriorates. These cycles differ from the normal cycles in the their charge and discharge curve behaviour, and subsequently obseravable for other features such as: current, voltage, capacity, discharge capacity etc. Our goal in this project is to differentiate the normal cycles from the test cycles. To do, we consider the current versus in cycle time curves [any variable could be used], as the test cycling is directly visible. Thus, we adopt a time series clustering method to differentiate between a test cycle and a normal cycle. 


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
  `
 `new_utils_gen_helper.py`: This file contains several functions relate to data cleaning, , the usage is explained within the file itself 
 
 `new_utits_interpolation.py`: This file contains the interpolation function, which we use to regularise the time series, and filling in the missing values through interpolation. 
 
