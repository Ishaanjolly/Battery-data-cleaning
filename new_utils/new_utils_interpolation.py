# -*- coding: utf-8 -*-
"""
Interpolation function to ensure all variables lie on the same time step. This work makes use of interpolation within Utils module.

"""

#print("Program starts executing")

#print("Program starts executing")
import numpy as np 
import pickle 
from scipy.interpolate import interp1d
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from scipy.integrate import cumtrapz as cumtrapz
from datetime import datetime


def interpolation_timeseries(data_dict, group_name:str, vars_ = ['I','V', 'Q','C', 'CE','DE' 'CT','ICT'], time_freq = 20, thershold = 100, store = ['yes', 'no']):
    ## Initialise the lists
    cycles_imputed = 0
    cycles_removed = 0

    # Initialise dict
    interpld_data = dict()

    for cell, cell_values in data_dict.items(): 

        interpld_data[cell] = dict()
        last_cycle_correct = None

        for cycle, cycle_value in cell_values['Cycles'].items():
            
            # This was done to be sure that that there are no cycles with empty sequences that are considered 
            cycle_time = cycle_value['In_Cycle_Time (s)']
            try: 
                arg_max = np.argmax(np.diff(cycle_time) > thershold)

            except ValueError: 
                print(cell, cycle)
                print("There is some error in time series extraction, please check the files.")            

            if arg_max != 0:

            # If no previous data that is correct available, skip this cycle
                if last_cycle_correct is None:
                    cycles_removed += 1
                    continue
                else:
                    cycle_value = cell_values['Cycles'][last_cycle_correct]
                cycles_imputed += 1

            else:
                last_cycle_correct = cycle

            interpld_data[cell][cycle] = dict()

            time = cycle_value['In_Cycle_Time (s)']
            current = cycle_value['Current (A)']
            voltage = cycle_value['Voltage (V)']
            charge = np.insert(cumtrapz(current, time), 0, 0)
            charge_capacity = cycle_value['Charge_Capacity (Ah)'] # done
            charge_energy = cycle_value['Charge_Energy (Wh)']  
            discharge_energy = cycle_value['Discharge_Energy (Wh)']
            cell_temp = cycle_value['Cell_Temperature (C)']
            regular_time = np.arange(np.min(time), np.max(time), time_freq)

                #if np.array(time).size >0 and np.array(current).size >0 and np.array(voltage).size >0 and np.array(charge).size >0 and np.array(charge_capacity).size >0 and np.array(charge_energy).size >0 and np.array(cell_temp).size >0 and np.array(regular_time).size > 0: 
                
                # To make sure that the size of both the arrays is more than 2 to do interpolation 
            if 'I' in vars_ : 
                if time.size and current.size >=2: 
                    try: 
                        f_i = interp1d(time, current)
                        interpld_data[cell][cycle]['Current (A)'] = f_i(regular_time)
                    except ValueError: pass 
                        #print(cell, cycle)
                        #print(f_i(regular_time))
            if 'V' in vars_: 
                if time.size and voltage.size >=2:
                    try: 
                        f_v = interp1d(time, voltage)
                        interpld_data[cell][cycle]['Voltage (V) '] = f_v(regular_time)
                    except ValueError: pass 
            if 'Q' in vars_: 
                if time.size and charge.size >=2 : 
                    try: 
                        f_q = interp1d(time, charge)
                        interpld_data[cell][cycle]['Charge (C)'] = f_q(regular_time)
                    except ValueError: pass
                
            if 'C' in vars_: 
                if time.size and charge_capacity.size  >=2: 
                    try: 
                        f_cc = interp1d(time, charge_capacity)
                        interpld_data[cell][cycle]['Capacity (Ah)'] = f_cc(regular_time)
                    except ValueError: pass
                
            if 'CE' in vars_: 
                if time.size and charge_energy.size >=2: 
                    try: 
                        f_ce = interp1d(time,charge_energy)
                        interpld_data[cell][cycle]['Charge_Energy (Wh)'] = f_ce(regular_time) 
                    except ValueError: pass
            if 'DE' in vars_: 
                if time.size and discharge_energy.size >=2: 
                    try: 
                        f_de = interp1d(time,discharge_energy)
                        interpld_data[cell][cycle]['Discharge_Energy (Wh)'] = f_de(regular_time)
                    except ValueError: pass 
                
            if 'CT' in vars_: 
                if time.size and cell_temp.size >=2: 
                    try: 
                        f_t = interp1d(time,cell_temp)
                        interpld_data[cell][cycle]['Cell_Temperature (C)'] = f_t(regular_time)
                    except ValueError: pass
            if 'ICT' in vars_: 
                if time.size and regular_time.size >=2: 
                    try: 
                        interpld_data[cell][cycle]['Reg_In_Cycle_Time (s)'] = regular_time
                    except ValueError: pass

    print('{} cycles imputed in the dataset'.format(cycles_imputed))
    print('{} cycles removed from the dataset'.format(cycles_removed))

    if 'yes' in store: 
        print("Pickle execution starts")
        date_id = (datetime.today()).strftime('%Y%m%d')
        file_name = f'{group_name}_timeseries_interpolated_{date_id}.pkl'

        with open(file_name, 'wb') as file:  
            pickle.dump(interpld_data, file)      

        print("Program is executed")  

    elif 'no' in store: 
        print("Not storing the file")

    return interpld_data



## For testing purposes only

#file_1 = open('/Users/ishaanjolly/Desktop/Research - Github/sns_timeseries_20220407.pkl','rb')
#time_series_data = pickle.load(file_1)

#interpld_data = interpolation_timeseries(time_series_data, vars_ = ['I','V','C','ICT'], time_freq = 20, thershold = 100, store = ['yes'])
