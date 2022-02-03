# -*- coding: utf-8 -*-
"""
Created on Tue Sep 21 14:24:59 2021

##  Here we will extend our data to max length of the series present in each cycle
##  Our goal is also to ensure that the cycles are indeed present in our interpolated data so it does not raise an error later. 


@author: Ishaan
"""
import pickle 
file1 = open('snl_timeseries_intrpld_212.pkl','rb')
interpld_data1 = pickle.load(file1)

print(interpld_data1.keys())

import matplotlib.pyplot as plt 
import numpy as np 

for cell, cell_value in interpld_data1.items(): 
    for cycle, cycle_value in cell_value.items(): 
        if np.array(interpld_data1[cell][cycle]['Voltage (V) ']).size > 0: 
            plt.plot(interpld_data1[cell][cycle]['Voltage (V) '])
    plt.title(cell)
    plt.show()























        
        






        
        
        
        
