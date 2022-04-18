"""
This script was made to do unit testing, and catch some errors that might intervene when processing the codes (most importantly to aid the user experience.)

"""
import numpy as np 
from new_utils import new_utils_gen_helper as hp 


def var_population(dct:dict): 
    """
    When doing timeseries extraction, some key errors were observed and led to failing of interpolation function.
    This function will help identify if any such errors are produced. 

    """
    ###print("testing begins") Sanity check! 
    for cell, cell_value in dct.items():
        for cycle, cycle_value in cell_value['Cycles'].items(): 
            # Create array vectors
            cycle_time = cycle_value['In_Cycle_Time (s)']
            current = cycle_value['Current (A)']
            voltage = cycle_value['Voltage (V)']
            temp = cycle_value['Cell_Temperature (C)']
            capacity = cycle_value['Charge_Capacity (Ah)']
            try: 
                
                arg_max = np.argmax(np.diff(temp) > 2) #checks if values exist, if null should raise an error.
                arg_max_1 = np.argmax(np.diff(capacity) > 2)
                arg_max_2 = np.argmax(np.diff(current) >2)
                arg_max_3 = np.argmax(np.diff(temp) > 2 )
                arg_max_4 = np.argmax(np.diff(voltage) >2)
                arg_max_5 = np.argmax(np.diff(cycle_time) >2)
            
            except ValueError:
                print(cell,cycle)

def data_verification(labels, interpolated_data, thershold = 900, vars_ = ['I', 'V', 'Q'], verbose = False):
    """ 
    Verifies that the data imported is correct, as well as prints the variables present in the dataset. 
    
    Args: 
    ======= 
    labels: labels obtained from unsupervised learning: K-means with DTW. 
    interpolated_data: data obtained after running 
    
    Outputs: 
    ========= 
    Displays the variable present in interpolated data

    """
    cells = labels.keys() 
    
    # Remove extreme cycles if any 
    cleaned_interpld = hp.remove_outliers(interpolated_data, cells, thershold = thershold , vars_ = vars_, verbose = verbose) 
    
    list_unique_vars = []
    for cell in cells: 
        for cycle in cleaned_interpld[cell].keys(): 
            for var_ in cleaned_interpld[cell][cycle].keys(): 
                if var_ in list_unique_vars: 
                    continue 
                else:
                    list_unique_vars.append(var_)

    
    assert len(cleaned_interpld) == 86 # Ensure that it contains 86 cells only. 
    
    # Generate maximum capacity per cycle
    capacity_dict, none, none = hp.generate_maximum_values(cleaned_interpld, cells,  vars_ = ['C'], all_ = ['Y']) # single dimension 
    capacity_array = hp.max_cycles(capacity_dict,cells, all_ = ['Y']) # two dimensional. 

    for cell in cells: 
        assert len(labels[cell]) == len(capacity_dict[cell]) == len(capacity_array[cell]) # Ensure that they have same lengths. 
    
    print(f"Variables to be analysed: {list_unique_vars}")
    print("Data verified, can be used for analysis")


    