# -*- coding: utf-8 -*-
"""
This file is an extension of the previous work by Calum for which I am very grateful! :)
Goal of this file is to clean the time series csv's and convert to pickle for usage in our machine learning models
Penulimate version created on 21 Jan 2022

@author: Ishaan
"""
print("Program starts executing")

import os

from pytools import F
os.environ['JOBLIB_TEMP_FOLDER'] = '/tmp' # This was only done due to experience of high memory leaks in my machine, comment out

import pandas as pd
import glob
import numpy as np
import pickle 
from datetime import datetime
from itertools import chain, repeat
from new_utils import new_utils_tests as tests 
from new_utils import new_utils_gen_helper as helper

#path = ./OX/*timeseries.csv

def clean_data(path:str, group_name:str): 
    ## Data cleaning files:
    files = glob.glob(path)  # Change this to .\Data\*timeseries.csv for Windows 


    temp_1 = {}
    temp_2 = {}
    temp_3 = {}
    temp_4 = {}
    temp_5 = {}
    vals = {}
    cell_data = {}
    new_files = []

    # Remove the case when there is an empty file
    for f in files: 
        temp_1[f] = pd.read_csv(f) 
        if temp_1[f].empty:
            del temp_1[f]
        else: 
            new_files.append(f)


    for f in new_files: 
        temp_1[f] = pd.read_csv(f) 
    
        # In cycle time starts from the start of the cycle to the end of the cycle 
        temp_1[f]['In_Cycle_Time (s)'] = (temp_1[f]['Test_Time (s)'].sub(temp_1[f].groupby('Cycle_Index')['Test_Time (s)'].transform('first'))) 
        
        # Step Time is the gap between each in cycle time 
        temp_1[f]['Step_Time (s)'] = temp_1[f]['In_Cycle_Time (s)'].diff(1) ## This is the interval between each In_Cycle_Time (s)    
        temp_1[f]['Step_Time (s)'] = temp_1[f]['Step_Time (s)'].fillna(0)
        
        # Convert the negative values to zero 
        temp_1[f].loc[temp_1[f]['Step_Time (s)']<0, 'Step_Time (s)'] = 0 

        # Drop redundant cycles if values in all columns is null 
        temp_1[f] = temp_1[f].dropna(how='all')
        
        # Eliminate the cases where each there are two zeros in in cycle times per cycle, there should be only one 

        #temp_2[f]= temp_1[f].loc[temp_1[f]['In_Cycle_Time (s)'] == 0].drop_duplicates('Cycle_Index', keep = 'first')
        #temp_1[f] = temp_1[f][temp_1[f]['In_Cycle_Time (s)'] !=0]
        #cell_data[f] = pd.concat([temp_1[f],temp_2[f]])

        ## Drop any further redundant values to be sure 
        cell_data[f] = temp_1[f]
        #cell_data[f] = cell_data[f].dropna(how='all')

        # Drop redundant columns and convert the values to float 
    # try: 
        #    cell_data[f] = cell_data[f].drop(columns = {'Unnamed: 0','Discharge_Capacity (Ah)'})
        #except KeyError: 
        #    continue
        cell_data[f][['Test_Time (s)', 'Cycle_Index','Current (A)', 'Voltage (V)', 'Charge_Capacity (Ah)','Charge_Energy (Wh)','Environment_Temperature (C)','Cell_Temperature (C)', 'In_Cycle_Time (s)', 'Step_Time (s)']].astype(float)
        cell_data[f]['Categorical_Index'] = cell_data[f]['Cycle_Index'].astype('category').astype(int)
        
        #cell_data[f] = cell_data[f][['Test_Time (s)', 'Cycle_Index','Current (A)', 'Voltage (V)', 'Charge_Capacity (Ah)','Charge_Energy (Wh)','In_Cycle_Time (s)', 'Step_Time (s)','Categorical_Index']]
        # We remove cycles where the sum of current and charge capacity is zero
        temp_4 [f] = cell_data[f].groupby('Cycle_Index')['Current (A)'].transform(sum) != 0 # this is not required, however was responsible for a weird error
        cell_data[f] = cell_data[f].loc[temp_4[f]]
        temp_5[f] = cell_data[f].groupby('Cycle_Index')['Charge_Capacity (Ah)'].transform(sum)!=0  # this is not required, however was responsible for a weird error
        cell_data[f] = cell_data[f].loc[temp_5[f]]

        # Re sequencing the cycles for them to be in the right order // Missing cycles were causing a problem for me
        temp_3[f] = cell_data[f].groupby('Cycle_Index').count().reset_index()
        temp_3[f]['shape'] = np.arange(1,temp_3[f].shape[0]+1)
        vals[f] =  temp_3[f][['shape','Categorical_Index']].values
        cell_data[f]['New_Cycle_Index'] = list(chain.from_iterable(repeat(*row) for row in vals[f]))
        

        # Remove redundant columns again 
        cell_data[f] = cell_data[f].drop(columns = {'Categorical_Index', 'Cycle_Index', 'Step_Time (s)'}) # Step_Time was calculated for verfication. 
        
    df = {}
            
    for f in new_files:
        try:
            last_cycle_number =  int(cell_data[f]['New_Cycle_Index'].values[-1])
        except IndexError: 
            print(f)
        df[f] = {}
        df[f]['Cycles'] = {} 
        
        for i in range(1,last_cycle_number+1):
            df[f]['Cycles'][str(i)] = {}
            
            cycle_data = cell_data[f].iloc[cell_data[f]['New_Cycle_Index'].values == i]
            #print(cycle_data)

            for col in cycle_data.columns:
                # drop some columns
                if col == 'New_Cycle_Index':
                    continue
                df[f]['Cycles'][str(i)][col] = cycle_data[col].values

    # Run tests to ensure that each key exists and is populated
    tests.var_population(df) # Test to ensure that the keys 
    # replace keys with new keys, which are more readable
    df = helper.subsitute_keys(df)

    print("Pickling of the file starts")

    date_id = (datetime.today()).strftime('%Y%m%d')
    file_name = f'{group_name}_timeseries_{date_id}.pkl'

    with open(file_name, 'wb') as file:      
        pickle.dump(df, file)         

    print('Pickling  of the file ends')

    #df = helper.replace_keys(df)


    #print("Pickling of the file starts")

    #date_id = (datetime.today()).strftime('%Y%m%d')
    
    #file_name = f'{group_name}_timeseries_{date_id}.pkl'

    #with open(file_name, 'wb') as file:      
     #   pickle.dump(df, file)         

    #print('Pickling  of the file ends')

clean_data('./CALCE/*timeseries.csv', 'CALCE')
            
"""
## Initial code that was used.. but now seems redundant! 

for f in files: 
    temp_1[f] = pd.read_csv(f) 
    
    # In cycle time starts from the start of the cycle to the end of the cycle 
    temp_1[f]['In_Cycle_Time (s)'] = (temp_1[f]['Test_Time (s)'].sub(temp_1[f].groupby('Cycle_Index')['Test_Time (s)'].transform('first'))) 
    
    # Step Time is the gap between each in cycle time 
    temp_1[f]['Step_Time (s)'] = temp_1[f]['In_Cycle_Time (s)'].diff(1) ## This is the interval between each In_Cycle_Time (s)    
    temp_1[f]['Step_Time (s)'] = temp_1[f]['Step_Time (s)'].fillna(0)
    
    # Convert the negative values to zero 
    temp_1[f].loc[temp_1[f]['Step_Time (s)']<0, 'Step_Time (s)'] = 0 

    # Drop redundant cycles if values in all columns is null 
    temp_1[f] = temp_1[f].dropna(how='all')
    # Eliminate the cases where each there are two zeros in in cycle times per cycle, there should be only one 

    #temp_2[f]= temp_1[f].loc[temp_1[f]['In_Cycle_Time (s)'] == 0].drop_duplicates('Cycle_Index', keep = 'first')
    #temp_1[f] = temp_1[f][temp_1[f]['In_Cycle_Time (s)'] !=0]
    #cell_data[f] = pd.concat([temp_1[f],temp_2[f]])

    ## Drop any further redundant values to be sure 
    cell_data[f] = temp_1[f]
    #cell_data[f] = cell_data[f].dropna(how='all')

    # Drop redundant columns and convert the values to float 
    cell_data[f] = cell_data[f].drop(columns = {'Unnamed: 0','Discharge_Capacity (Ah)'})
    cell_data[f][['Test_Time (s)', 'Cycle_Index','Current (A)', 'Voltage (V)', 'Charge_Capacity (Ah)','Charge_Energy (Wh)','Environment_Temperature (C)','Cell_Temperature (C)', 'In_Cycle_Time (s)', 'Step_Time (s)']].astype(float)
    cell_data[f]['Categorical_Index'] = cell_data[f]['Cycle_Index'].astype('category').astype(int)

    # We remove cycles where the sum of current and charge capacity is zero
    temp_4 [f] = cell_data[f].groupby('Cycle_Index')['Current (A)'].transform(sum) != 0 # this is not required, however was responsible for a weird error
    cell_data[f] = cell_data[f].loc[temp_4[f]]
    temp_5[f] = cell_data[f].groupby('Cycle_Index')['Charge_Capacity (Ah)'].transform(sum)!=0  # this is not required, however was responsible for a weird error
    cell_data[f] = cell_data[f].loc[temp_5[f]]

    # Re sequencing the cycles for them to be in the right order // Missing cycles were causing a problem for me
    temp_3[f] = cell_data[f].groupby('Cycle_Index').count().reset_index()
    temp_3[f]['shape'] = np.arange(1,temp_3[f].shape[0]+1)
    vals[f] =  temp_3[f][['shape','Categorical_Index']].values
    cell_data[f]['New_Cycle_Index'] = list(chain.from_iterable(repeat(*row) for row in vals[f]))

    # Remove redundant columns again 
    cell_data[f] = cell_data[f].drop(columns = {'Categorical_Index', 'Cycle_Index', 'Step_Time (s)'}) # Step_Time was calculated for verfication. 



# For verification only 
for cell, cell_value in df.items():
    for cycle, cycle_value in cell_value['Cycles'].items(): 
        cycle_time = cycle_value['In_Cycle_Time (s)']
        current = cycle_value['Current (A)']
        voltage = cycle_value['Voltage (V)']
        temp = cycle_value['Cell_Temperature (C)']
        capacity = cycle_value['Charge_Capacity (Ah)']
        try: 
            arg_max = np.argmax(temp > 2)
            arg_max_1 = np.argmax(capacity > 2)
            
            #print(arg_max)
            #print(arg_max_1)
            #arg_max = np.argmax(np.diff(cycle_time) > 100)
            #print(arg_max)
        except ValueError:
            print(cell,cycle)
            
print("Program ends")

      
cells  = ['NCA_35C_0-100_0.5-1C_d','NCA_35C_0-100_0.5-2C_a','NMC_25C_20-80_0.5-0.5C_b','NMC_25C_0-100_0.5-1C_c','NCA_35C_0-100_0.5-1C_c','LFP_35C_0-100_0.5-1C_b',
'NMC_15C_0-100_0.5-1C_a','NMC_25C_0-100_0.5-2C_a', 'NMC_25C_0-100_0.5-1C_d', 'NCA_25C_20-80_0.5-0.5C_b','LFP_25C_20-80_0.5-3C_a',
'NMC_25C_20-80_0.5-0.5C_d','NCA_25C_20-80_0.5-0.5C_c','LFP_25C_40-60_0.5-0.5C_a','NCA_35C_0-100_0.5-1C_b','LFP_35C_0-100_0.5-1C_c',
'NMC_25C_20-80_0.5-0.5C_c','NMC_15C_0-100_0.5-2C_b','LFP_25C_0-100_0.5-0.5C_a','NMC_25C_0-100_0.5-1C_b','NCA_25C_20-80_0.5-0.5C_d',
'LFP_35C_0-100_0.5-2C_a','NMC_25C_0-100_0.5-3C_a','LFP_25C_40-60_0.5-3C_a','LFP_35C_0-100_0.5-1C_d','NMC_25C_20-80_0.5-0.5C_a',
'NCA_35C_0-100_0.5-2C_b','NMC_25C_0-100_0.5-3C_c','NCA_25C_20-80_0.5-0.5C_a','NMC_15C_0-100_0.5-1C_b','NMC_25C_0-100_0.5-2C_b','LFP_35C_0-100_0.5-1C_a',
'NMC_25C_0-100_0.5-3C_d','NCA_35C_0-100_0.5-1C_a','LFP_25C_40-60_0.5-0.5C_b','LFP_25C_40-60_0.5-3C_b','LFP_35C_0-100_0.5-2C_b',
'NMC_25C_0-100_0.5-3C_b','NMC_15C_0-100_0.5-2C_a','NMC_25C_0-100_0.5-1C_a','LFP_25C_0-100_0.5-1C_a','LFP_15C_0-100_0.5-2C_a',
'LFP_25C_0-100_0.5-3C_b','NMC_35C_0-100_0.5-2C_b','NMC_25C_40-60_0.5-3C_b','LFP_25C_20-80_0.5-0.5C_a','NCA_25C_0-100_0.5-2C_b',
'NCA_15C_0-100_0.5-1C_b','LFP_25C_0-100_0.5-3C_d','NMC_35C_0-100_0.5-1C_a','LFP_25C_0-100_0.5-2C_b','NMC_25C_0-100_0.5-0.5C_b',
'LFP_15C_0-100_0.5-1C_b','NMC_25C_20-80_0.5-3C_b','NCA_25C_40-60_0.5-0.5C_b','LFP_25C_0-100_0.5-3C_c','NCA_25C_0-100_0.5-1C_a',
'NCA_15C_0-100_0.5-2C_a','NMC_25C_40-60_0.5-0.5C_b','NCA_25C_0-100_0.5-0.5C_b','NMC_35C_0-100_0.5-1C_d','NMC_25C_40-60_0.5-3C_a',
'LFP_25C_0-100_0.5-3C_a','NMC_35C_0-100_0.5-2C_a','LFP_25C_0-100_0.5-1C_b','LFP_15C_0-100_0.5-2C_b','NCA_25C_0-100_0.5-1C_c',
'NMC_35C_0-100_0.5-1C_c','LFP_25C_20-80_0.5-0.5C_b','NCA_25C_0-100_0.5-2C_a','NCA_15C_0-100_0.5-1C_a','NCA_25C_0-100_0.5-1C_d',
'LFP_25C_0-100_0.5-1C_d','NCA_25C_40-60_0.5-0.5C_a','NMC_25C_20-80_0.5-3C_a','LFP_25C_20-80_0.5-0.5C_c','LFP_25C_0-100_0.5-2C_a',
'NMC_25C_0-100_0.5-0.5C_a','LFP_15C_0-100_0.5-1C_a','NMC_35C_0-100_0.5-1C_b','LFP_25C_20-80_0.5-0.5C_d','LFP_25C_0-100_0.5-1C_c',
'NCA_25C_0-100_0.5-0.5C_a','NCA_25C_0-100_0.5-1C_b','NCA_15C_0-100_0.5-2C_b','NMC_25C_40-60_0.5-0.5C_a']
                
"""    


        


    
