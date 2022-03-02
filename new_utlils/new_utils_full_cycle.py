# -*- coding: utf-8 -*-
"""

# This script contains the functions used for identification of full_cycles and also carrries functions to explore the results through visualisations

@author: Ishaan

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")



def EQ_cycles_detection(padded_dict, cells, interpld_data): 
    """ 
    This function calcuates the length of each cycle of a cell to the lenght of a full_cycle. We assume that cells charged from 0 -100 
    have full cycles. The variable is fixed to 'Current (A)' but could be anything. 
    
    Args: 
    padded_dict: dictionary of a variable with each cycle of equal length
    cells: list of cells to be considered
    interpld_data: cleaned_interpolated_data without outliers (extreme values)
    
    Output: 

    full_cycles_LFP, full_cycles_NMC,full_cycles_NCA: list of divided cycle lengths of LFP, NCA and NMC cells
    
    """ 
    search_key_1 = '0-100' # Full cycles of cells
    list_cells_temp = []
    concerned_LFP = []
    concerned_NMC = []
    concerned_NCA = []
    
    for cell in cells: 
        if search_key_1 in cell: 
            list_cells_temp.append(cell)
    for cell in list_cells_temp: 
        if cell.startswith('./Data/LFP'): 
            concerned_LFP.append(cell)
        if cell.startswith('./Data/NMC'): 
            concerned_NMC.append(cell)
        if cell.startswith('./Data/NCA'): 
            concerned_NCA.append(cell)

    # Consider the first cells in each of the above lists 

    concerned_LFP_1 = concerned_LFP[0] 
    concerned_NCA_1 = concerned_NCA[0]
    concerned_NMC_1 = concerned_NMC[0]

    print(f"{concerned_LFP_1} cycle length is {padded_dict[concerned_LFP_1].shape[1]}") # Consider the first cell length for LFP
    print(f"{concerned_NCA_1} cycle length is {padded_dict[concerned_NCA_1].shape[1]}") # Consider the first cell length for NCA
    print(f"{concerned_NMC_1} cycle length is {padded_dict[concerned_NMC_1].shape[1]}") # Consider the first cell length for NMC

    full_cycles_LFP = defaultdict(list)
    full_cycles_NCA = defaultdict(list)
    full_cycles_NMC = defaultdict(list)
    
    for cell in cells: 
        if cell.startswith('./Data/LFP'): 
            for cycle in interpld_data[cell].keys():
                # Divide each cycle of cleaned_dict with length of a full cycle 
                full_cycles_LFP[cell].append(len(interpld_data[cell][cycle]['Current (A)'])/padded_dict[concerned_LFP_1].shape[1])

        elif cell.startswith('./Data/NMC'): 
            for cycle in interpld_data[cell].keys():
                full_cycles_NMC[cell].append(len(interpld_data[cell][cycle]['Current (A)'])/padded_dict[concerned_NMC_1].shape[1])
        
        elif cell.startswith('./Data/NCA'): 
            for cycle in interpld_data[cell].keys():
                full_cycles_NCA[cell].append(len(interpld_data[cell][cycle]['Current (A)'])/padded_dict[concerned_NCA_1].shape[1])
    
    return full_cycles_LFP, full_cycles_NMC,full_cycles_NCA


def percentage_eq_cycles(padded_dict): 
    """
    The number of test cycles in each of the cells are a percentage of the charge and discharge rates. We will only be considering 
    charge rates: 
    
    Explanation: if NMC_35C_0-100_0.5-1C_b is cycled from 0 (charge) to 100 (charge), then the equivalent test cycles would be 
    total cycles * (100 - 0/) 100 %. Similarly for others. 
    
    Args
    ===========
    padded_dict: dictionary in which cycles are of equal length 
    
    
    Outputs: 
    ===============
    percentage of test cycles in each cell.
    
    """
    search_key_1 = '0-100' 
    search_key_2 = '20-80'
    search_key_3 = '40-60'
    EFC_1 = {}
    EFC_2 = {}
    EFC_3 = {}
    for cell in padded_dict.keys(): 
        if search_key_1 in cell:
            EFC_1[cell] = int(padded_dict[cell].shape[0] * (1))
        elif search_key_2 in cell: 
            EFC_2[cell] = int(padded_dict[cell].shape[0] * (0.8))
        elif search_key_3 in cell: 
            EFC_3[cell] = int(padded_dict[cell].shape[0] * (0.6))
            
    return EFC_1 , EFC_2, EFC_3
            

def EFC_detection(divided_len_dict, max_dev): 

    """
    Args: 
    ====================
    max_dev: max_deviation to be considered
    divided_len_dict: dictionary which contains the len of each cycle of a cell / len of a full cycle of 0-100 cell
    

    Output:
    ==================== 
    outlier: list of outlier values
    outlier_index: index of the outlier values

    """
    mean = {}
    std_dev = {}
    dist_mean = {}
    outlier_index = {}
    outliers = {}
    for cell in divided_len_dict.keys(): 
        mean[cell] = np.mean(divided_len_dict[cell])
        std_dev[cell] = np.std(divided_len_dict[cell])
        dist_mean[cell] = abs(divided_len_dict[cell] - mean[cell])
        max_deviations = max_dev 
        outlier_index[cell] = dist_mean[cell] > max_deviations * std_dev[cell]
        outliers[cell] = np.where(outlier_index[cell] == True, divided_len_dict[cell], np.nan) 

        assert np.array(divided_len_dict[cell]).shape  == outliers[cell].shape 

    return outliers, outlier_index

def plot_eq_full_cycles(full_cycles_LFP, full_cycles_NMC, full_cycles_NCA, outliers_LFP, outliers_NMC, outliers_NCA): 
    
    """
    This function will plot the likely equivalent full cycles of each cell (we assume that if the values are closer to one then it's an equivalent full_cycle)
    Args: 
    ============
    Full_cycles_LFP, full_cycles_NMC, full_cycles_NCA: 
    outliers_LFP, outliers_NMC, outliers_NCA
    
    """
    
    for cell in full_cycles_LFP.keys(): 
        plt.plot(full_cycles_LFP[cell], 'g--')
        plt.plot( outliers_LFP[cell], 'o')
        plt.title(cell)
        plt.xlabel('Cycles')
        plt.ylabel('len of Cycle/len of a full cycle of LFP')
        plt.show()
    for cell in full_cycles_NMC.keys(): 
        plt.plot(full_cycles_NMC[cell], 'b--')
        plt.plot(outliers_NMC[cell], 'o')
        plt.title(cell)
        plt.xlabel('Cycles')
        plt.ylabel('len of Cycle/len of a full cycle of LFP')
        plt.show()
    for cell in full_cycles_NCA.keys(): 
        plt.plot(full_cycles_NCA[cell], 'r--')
        plt.plot(outliers_NCA[cell], 'o')
        plt.title(cell)
        plt.xlabel('Cycles')
        plt.ylabel('len of Cycle/len of a full cycle of LFP')
        plt.show()