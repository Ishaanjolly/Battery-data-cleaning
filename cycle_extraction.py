import os 
import fnmatch 
import pandas as pd

csv_files = [f for f in os.listdir('/Users/ishaanjolly/Desktop/Research assistant/Code/batteryarchive/Data') if fnmatch.fnmatch(f, '*data.csv')]

cells =[]
for i in range(len(csv_files)):

    cells.append(csv_files[i].split('_cycle_data')[0])

cells = list(set(cells))


cell_data = {}

for f in csv_files:
    cell = f.split('_cycle_data')[0]
    
    if cell in cell_data.keys():
        df_old = cell_data[cell]
        df_new = pd.read_csv('/Users/ishaanjolly/Desktop/Research assistant/Code/batteryarchive/Data/{}'.format(f))
        cell_data[cell] = pd.concat([df_old, df_new])
        
    else:
        cell_data[cell] = pd.read_csv('/Users/ishaanjolly/Desktop/Research assistant/Code/batteryarchive/Data/{}'.format(f))

import numpy as np 
for cell in cells:
    cycle_list = cell_data[cell]['Cycle_Index'].values.copy()
    
    new_cycle_list = np.zeros(len(cycle_list))
    
    last_cycle = 0
    max_cycle = 0
    
    for i, elem in enumerate(cycle_list):
        
        if int(elem) == 1 and last_cycle != elem:
            max_cycle = new_cycle_list[i-1]
        
        new_cycle_list[i] = elem + max_cycle
            
        last_cycle = elem 
            
    cell_data[cell]['Cycle_Index'] = new_cycle_list

# Now we generate a dictionary which looks like cell -> cycle -> dataframe 
import pickle
df = {}
           
for cell in cells:
     last_cycle_number =  int(cell_data[cell]['Cycle_Index'].values[-1])
     df[cell] = {}
     df[cell]['Cycles'] = {}
     
     for i in range(1,last_cycle_number+1):
         df[cell]['Cycles'][str(i)] = {}
         
         cycle_data = cell_data[cell].iloc[cell_data[cell]['Cycle_Index'].values == i]
         
         for col in cycle_data.columns:
             # drop some columns
             if col == 'Cycle_Index':
                 continue
             df[cell]['Cycles'][str(i)][col] = cycle_data[col].values
             
with open('snl_cycle_data.pkl', 'wb') as file:      
    pickle.dump(df, file)         
             
