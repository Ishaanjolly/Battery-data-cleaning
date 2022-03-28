"""

This script contains the functions used for identification of full_cycles and also carries functions to explore the results
through visualisations

@author: Ishaan 

"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")
from itertools import chain


def EQ_cycles_detection_1(padded_dict, cells, interpld_data, verbose = False): 
    """ 
    This function calcuates the length of each cycle of a cell to the lenght of a full_cycle. 
    We assume that cells charged from 0 -100 have full cycles. 
    
    // It is important to note that this function is to be used before 
    calculation of test cycles. 
    
    The variable is fixed to 'Current (A)' but could be anything. 
    
    Args: 
    ============
    padded_dict: dictionary of a variable with each cycle of equal length
    cells: list of cells to be considered
    interpld_data: cleaned_interpolated_data without outliers (extreme values)
    verbose: parameter to control the dislay of cells considered for full cycle calculation
    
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
    
    if verbose: 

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
                # Divide each cycle of cleaned_dict with length of a full cycle 
                full_cycles_NMC[cell].append(len(interpld_data[cell][cycle]['Current (A)'])/padded_dict[concerned_NMC_1].shape[1])
        
        elif cell.startswith('./Data/NCA'): 
            for cycle in interpld_data[cell].keys():
                # Divide each cycle of cleaned_dict with length of a full cycle 
                full_cycles_NCA[cell].append(len(interpld_data[cell][cycle]['Current (A)'])/padded_dict[concerned_NCA_1].shape[1])
    
    return full_cycles_LFP, full_cycles_NMC,full_cycles_NCA


def remove_testcycles(xnew, x): 
    """
    This function will remove the test cycles, from normal cycles, in order to be able to find the full cycles. 
    
    Args: 
    ========= 
    xnew (dict): Dict of interpolated cycles (all cycles)
    x (dict): Dict of test cycles identified from clustering. 
  

    Output: 
    =========
    x_dash (dict): Dict exluding the test cycles. 

    """
    x_dash = {}
    for cell in xnew.keys(): 
        x_dash[cell] = set(xnew[cell]) - set(x[cell]) # Fastest way. 
        x_dash[cell] = np.array(list(x_dash[cell]))
        

    return x_dash


def mask_dict(padded_dict, unpadded_dict, xnew): 
    
    """
    This function takes identified non-test cycles and masks the original dictionaries: padded and unpadded with their indices.
    
    Args: 
    ==========
    padded_dict: dictionary of a variable with each cycle of equal length
    unpadded_dict: dictionary of variable with each cycle of unequal length (not padded)
    xnew: dictionary of interpolated cycle values 
    
    
    Output: 
    ===========
    masked_padded_dict: Takes the current cycles only classfied as test cycles. 
    Each cycle has equal length. 
    
    masked_unpadded_dict: Takes the current cycles only classfied as test cycles. 
    Each cycle has unequal length. 
    
    """
    masked_unpadded_dict = {}
    masked_padded_dict = {}
    for cell in xnew.keys(): #  keys are interpolated cycles 
        masked_padded_dict[cell] = padded_dict[cell][xnew[cell].astype(int)] # mask the padded dictionary with indices of the interpolated cycles
        masked_unpadded_dict[cell] = unpadded_dict[cell][xnew[cell].astype(int)] # mask the unpadded dictionary with indices of the interpolated cycles
    
    return masked_padded_dict, masked_unpadded_dict



def EQ_cycles_detection_2(padded_dict, cells, unpadded_dict, verbose = False): 
    
    """ 
    This function calcuates the length of each cycle of a cell to the lenght of a full_cycle.
    We assume that cells charged from 0 -100 have full cycles. 
    
    // This function is to be used after finding the test cycles. Use mask_dict first and then this function. 
    
    The variable is fixed to 'Current (A)' but could be anything. 
    
    Args: 
    ================
    
    padded_dict: dictionary of a variable with each cycle of equal length
    cells: list of cells to be considered
    unpadded_dict: dictionary of variable with each cycle of unequal length (not padded)
    verbose: parameter to control the dislay of cells considered for full cycle calculation

    Output: 
    ================

    full_cycles_LFP, full_cycles_NMC,full_cycles_NCA: list of divided cycle lengths of LFP, NCA and NMC cells
    
    """ 
    search_key_1 = '0-100' # Full cycles of cells
    list_cells_temp = []
    concerned_LFP = []
    concerned_NMC = []
    concerned_NCA = []
    series_lengths_LFP = {}
    series_lengths_NMC = {}
    series_lengths_NCA = {}
    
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
    
    if verbose: 
        print(f"{concerned_LFP_1} cycle length is {padded_dict[concerned_LFP_1].shape[1]}") # Consider the first cell length for LFP
        print(f"{concerned_NCA_1} cycle length is {padded_dict[concerned_NCA_1].shape[1]}") # Consider the first cell length for NCA
        print(f"{concerned_NMC_1} cycle length is {padded_dict[concerned_NMC_1].shape[1]}") # Consider the first cell length for NMC
    
    # Create default lists to store full cycles
    full_cycles_LFP = defaultdict(list) 
    full_cycles_NCA = defaultdict(list)
    full_cycles_NMC = defaultdict(list)
    
    for cell in cells: 
        if cell.startswith('./Data/LFP'): 
            # Divide each series within unpadded dict with length of a full cycle of LFC cell
            series_lengths_LFP[cell] = {len(series)/padded_dict[concerned_LFP_1].shape[1] for series in unpadded_dict[cell]}
            for series in series_lengths_LFP[cell]: 
                full_cycles_LFP[cell].append(series)

        elif cell.startswith('./Data/NMC'): 
            # Divide each series within unpadded dict with length of a full cycle of NMC cell
            series_lengths_NMC[cell] = {len(series)/ padded_dict[concerned_NMC_1].shape[1] for series in unpadded_dict[cell]}
            for series in series_lengths_NMC[cell]: 
                full_cycles_NMC[cell].append(series)
        
        elif cell.startswith('./Data/NCA'): 
            # Divide each series within unpadded dict with length of a full cycle of NCA cell
            series_lengths_NCA[cell] = {len(series)/padded_dict[concerned_NCA_1].shape[1] for series in unpadded_dict[cell]}
            for series in series_lengths_NCA[cell]:
                full_cycles_NCA[cell].append(series)
    
    return full_cycles_LFP, full_cycles_NMC ,full_cycles_NCA

def merge_dictionaries(*args):
    """
    Trivial function to merge dictionaries based on dict *args provided 
    
    """
    return dict(chain.from_iterable(d.items() for d in args))

def EQ_cycles_detection_3(padded_dict, cells, unpadded_dict, verbose = False): 
    """
    This function calcuates the length of each cycle of a cell to the lenght of a full_cycle whilst also taking into account the *temperature* as well. 
    We assume that cells charged from 0 -100 have full cycles. 
    
    // This function is to be used after finding the test cycles. Use mask_dict first and then this function. 
    
    The variable is fixed to 'Current (A)' but could be anything. 

    Args: 
    ================
    padded_dict: dictionary of a variable with each cycle of equal length
    cells: list of cells to be considered
    unpadded_dict: dictionary of variable with each cycle of unequal length (not padded)
    verbose: parameter to control the dislay of cells considered for full cycle calculation
    
    Output: 
    =================
    full_cycles_LFP, full_cycles_NMC,full_cycles_NCA: list of divided cycle lengths of LFP, NCA and NMC cells
    
    """
    # keys for full cycle
    search_key_1 = '0-100' # Full cycles of cells
    
    # Keys for different temps
    search_key_temp1 = '1C'
    search_key_temp2 = '2C'
    search_key_temp3 = '3C'
    search_key_temp4 = '0.5C'
    list_cells = []
    
    ## Inefficient way of doing stuff. 
    concerned_LFP = []
    concerned_LFP_1 = []
    concerned_LFP_2 = []
    concerned_LFP_3 = []
    concerned_LFP_4 = []
    concerned_NMC = []
    concerned_NMC_1 = []
    concerned_NMC_2 = []
    concerned_NMC_3 = []
    concerned_NMC_4 = []
    concerned_NCA = []
    concerned_NCA_1 = []
    concerned_NCA_2 = []
    concerned_NCA_3 = []
    concerned_NCA_4 = []

    series_lengths_LFP = {}
    series_lengths_NMC = {}
    series_lengths_NCA = {}
    
    series_lengths_LFP_1 = {}
    series_lengths_LFP_2 = {}
    series_lengths_LFP_3 = {}
    series_lengths_LFP_4 = {}
    
    series_lengths_NMC_1 = {}
    series_lengths_NMC_2 = {}
    series_lengths_NMC_3 = {}
    series_lengths_NMC_4 = {}
    
    series_lengths_NCA_1 = {}
    series_lengths_NCA_2 = {}
    series_lengths_NCA_3 = {}
    series_lengths_NCA_4 = {}
    
    for cell in cells: 
        if search_key_1 in cell: 
            list_cells.append(cell)
    
    for cell in list_cells: 
        if cell.startswith('./Data/LFP'): 
            concerned_LFP.append(cell)
        elif cell.startswith('./Data/NMC'): 
            concerned_NMC.append(cell)
        elif cell.startswith('./Data/NCA'): 
            concerned_NCA.append(cell)
    
    for cell in concerned_LFP:
        if search_key_temp1 in cell: 
            concerned_LFP_1.append(cell)
        elif search_key_temp2 in cell: 
            concerned_LFP_2.append(cell)
        elif search_key_temp3 in cell: 
            concerned_LFP_3.append(cell)
        elif search_key_temp4 in cell: 
            concerned_LFP_4.append(cell)
        
    for cell in concerned_NMC: 
        if search_key_temp1 in cell: 
            concerned_NMC_1.append(cell)
        elif search_key_temp2 in cell: 
            concerned_NMC_2.append(cell)
        elif search_key_temp3 in cell: 
            concerned_NMC_3.append(cell)
        elif search_key_temp4 in cell: 
            concerned_NMC_4.append(cell)
    
    for cell in concerned_NCA: 
        if search_key_temp1 in cell: 
            concerned_NCA_1.append(cell)
        elif search_key_temp2 in cell: 
            concerned_NCA_2.append(cell)
        elif search_key_temp3 in cell: 
            concerned_NCA_3.append(cell)
        elif search_key_temp4 in cell: 
            concerned_NCA_4.append(cell)
    
    #print(concerned_LFP)
    #print(concerned_NCA)
    #print(concerned_NMC)
    
    if verbose: 
        print(f"{concerned_LFP_1[0]} cycle length is {padded_dict[concerned_LFP_1[0]].shape[1]}") 
        print(f"{concerned_LFP_2[0]} cycle length is {padded_dict[concerned_LFP_2[0]].shape[1]}") 
        print(f"{concerned_LFP_3[0]} cycle length is {padded_dict[concerned_LFP_3[0]].shape[1]}") 
        print(f"{concerned_LFP_4[0]} cycle length is {padded_dict[concerned_LFP_4[0]].shape[1]}") 
        print(f"{concerned_NCA_1[0]} cycle length is {padded_dict[concerned_NCA_1[0]].shape[1]}") 
        print(f"{concerned_NCA_2[0]} cycle length is {padded_dict[concerned_NCA_1[0]].shape[1]}") 
        print(f"{concerned_NCA_3[0]} cycle length is {padded_dict[concerned_NCA_1[0]].shape[1]}")
        print(f"{concerned_NCA_4[0]} cycle length is {padded_dict[concerned_NCA_1[0]].shape[1]}") 
        print(f"{concerned_NMC_1[0]} cycle length is {padded_dict[concerned_NMC_1[0]].shape[1]}") 
        print(f"{concerned_NMC_2[0]} cycle length is {padded_dict[concerned_NMC_2[0]].shape[1]}") 
        print(f"{concerned_NMC_3[0]} cycle length is {padded_dict[concerned_NMC_3[0]].shape[1]}") 
        print(f"{concerned_NMC_4[0]} cycle length is {padded_dict[concerned_NMC_4[0]].shape[1]}")
    
    full_cycles_LFP = defaultdict(list) 
    full_cycles_NCA = defaultdict(list)
    full_cycles_NMC = defaultdict(list)
    
    for cell in cells: 
        if cell.startswith('./Data/LFP'): 
            if search_key_temp1 in cell: 
                # Take the first cell of each list
                series_lengths_LFP_1[cell] = {len(series)/padded_dict[concerned_LFP_1[0]].shape[1] for series in unpadded_dict[cell]}
            elif search_key_temp2 in cell: 
                series_lengths_LFP_2[cell] = {len(series)/padded_dict[concerned_LFP_2[0]].shape[1] for series in unpadded_dict[cell]}
            elif search_key_temp3 in cell: 
                series_lengths_LFP_3[cell] = {len(series)/padded_dict[concerned_LFP_3[0]].shape[1] for series in unpadded_dict[cell]}
            elif search_key_temp4 in cell: 
                series_lengths_LFP_4[cell] = {len(series)/padded_dict[concerned_LFP_4[0]].shape[1] for series in unpadded_dict[cell]}
        
            series_lengths_LFP = merge_dictionaries(series_lengths_LFP_1, series_lengths_LFP_2, series_lengths_LFP_3,series_lengths_LFP_4)

            for series in series_lengths_LFP[cell]: 
                full_cycles_LFP[cell].append(series)
        
        
        if cell.startswith('./Data/NMC'): 
            if search_key_temp1 in cell: 
                series_lengths_NMC_1[cell] = {len(series)/padded_dict[concerned_NMC_1[0]].shape[1] for series in unpadded_dict[cell]}
            elif search_key_temp2 in cell: 
                series_lengths_NMC_2[cell] = {len(series)/padded_dict[concerned_NMC_2[0]].shape[1] for series in unpadded_dict[cell]}
            elif search_key_temp3 in cell: 
                series_lengths_NMC_3[cell] = {len(series)/padded_dict[concerned_NMC_3[0]].shape[1] for series in unpadded_dict[cell]}
            elif search_key_temp4 in cell: 
                series_lengths_NMC_4[cell] = {len(series)/padded_dict[concerned_NMC_4[0]].shape[1] for series in unpadded_dict[cell]}
        
            series_lengths_NMC = merge_dictionaries(series_lengths_NMC_1, series_lengths_NMC_2, series_lengths_NMC_3, series_lengths_NMC_4)
            for series in series_lengths_NMC[cell]: 
                full_cycles_NMC[cell].append(series)
        
        if cell.startswith('./Data/NCA'): 
            if search_key_temp1 in cell: 
                series_lengths_NCA_1[cell] = {len(series)/padded_dict[concerned_NCA_1[0]].shape[1] for series in unpadded_dict[cell]}
            elif search_key_temp2 in cell: 
                series_lengths_NCA_2[cell] = {len(series)/padded_dict[concerned_NCA_2[0]].shape[1] for series in unpadded_dict[cell]}
            elif search_key_temp3 in cell: 
                series_lengths_NCA_3[cell] = {len(series)/padded_dict[concerned_NCA_3[0]].shape[1] for series in unpadded_dict[cell]}
            elif search_key_temp4 in cell: 
                series_lengths_NCA_4[cell] = {len(series)/padded_dict[concerned_NCA_4[0]].shape[1] for series in unpadded_dict[cell]}
        
            series_lengths_NCA = merge_dictionaries(series_lengths_NCA_1, series_lengths_NCA_2, series_lengths_NCA_3, series_lengths_NCA_4)
            for series in series_lengths_NCA[cell]: 
                full_cycles_NCA[cell].append(series)
            
        
    return full_cycles_LFP,full_cycles_NMC,full_cycles_NCA
            

def percentage_eq_cycles(padded_dict): 
    """
    The number of test cycles in each of the cells are a percentage of the charge and discharge rates. We will only be considering 
    charge rates: 
    
    Explanation: if NMC_35C_0-100_0.5-1C_b is cycled from 0 (charge) to 100 (charge), then the equivalent test cycles would be 
    total cycles * (100 - 0/) 100 %. Similarly for others. 
    
    Args: 
    ===========
    padded_dict: dictionary in which cycles are of equal length 
    
    Outputs: 
    ===============
    percentage of test cycles in each cell.
    
    """
    # Search keys for the dictionary 
    search_key_1 = '0-100' 
    search_key_2 = '20-80'
    search_key_3 = '40-60'
    
    # Intialise Empty dicts
    EFC_1 = {}
    EFC_2 = {}
    EFC_3 = {}
    for cell in padded_dict.keys(): 
        if search_key_1 in cell:
            EFC_1[cell] = int(padded_dict[cell].shape[0] * (1)) 
         
        elif search_key_2 in cell: 
            EFC_2[cell] = int(padded_dict[cell].shape[0] * (0.6))
 
        elif search_key_3 in cell: 
            EFC_3[cell] = int(padded_dict[cell].shape[0] * (0.2))
            
    return EFC_1, EFC_2, EFC_3
            

def EQ_cycle_detection_3(x_dash): 
    """
    This function considers DOD and the index of the cycle within each cell obtained after identification of test cycles. 
    
    Args:
    =============
    x_das h(dict): Cycle values that are not test cycles. 
    
    Output: 
    ==============
    EQ_detect_1, EQ_detect_2, EQ_detect_3 (dict): Respective dictionaries for each DOD. 
    
    """
    search_key_1 = '0-100' 
    search_key_2 = '20-80'
    search_key_3 = '40-60' 
    
    EQ_detect_1 = {}
    EQ_detect_2 = {}
    EQ_detect_3 = {}
    
    # Magic numbers: percentage of DOD
    DOD_1 = 1 
    DOD_2 = 0.6 
    DOD_3 = 0.2
    
    for cell in x_dash.keys(): # Perfom EQ_detection on cells that passed interpolation. 
        if search_key_1 in cell: 
            EQ_detect_1[cell] = x_dash[cell] * (1)
            EQ_detect_1[cell] = np.cumsum(EQ_detect_1[cell])

        elif search_key_2 in cell: 
            EQ_detect_2[cell] = x_dash[cell] * (0.6)
            EQ_detect_2[cell] = np.cumsum(EQ_detect_2[cell])
            
        elif search_key_3 in cell: 
            EQ_detect_3[cell] = x_dash[cell] * (0.2)
            EQ_detect_3[cell] = np.cumsum(EQ_detect_3[cell]) # not very sure about this method. 
        
    return EQ_detect_1, EQ_detect_2, EQ_detect_3 
            
  

def EFC_detection_distance(divided_len_dict, max_dev): 

    """
    This is an outlier detection algorithm, based on the distance of the point from the mean and standard deviation. 
    
    Args: 
    ====================
    max_dev: max_deviation to be considered. 
    divided_len_dict (dict): dictionary which contains the len of each cycle of a cell / len of a full cycle of 0-100 cell. 
    
    Output:
    ==================== 
    outlier: list of outlier values. 
    outlier_index: index of the outlier values. 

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


def EFC_detection_quantile(divided_dict, quantile_val = 0.7):
    """
    Args: 

    divided_dict (dict): dictionary which contains the len of each cycle of a cell / len of a full cycle of 0-100 cell
    quantile_val: default: 0.7
    
    Output:
    ==================== 
    outlier_LFP, outliers_NCA, outliers_NMC: Dict of respective chemistries with values which are greater than quantile. 
    
    """ 
    outliers_LFP ={}
    outliers_NMC = {}
    outliers_NCA = {}
    for cell in divided_dict.keys(): 
        
        if cell.startswith('./Data/LFP'): 
            outliers_LFP[cell] = np.where(divided_dict[cell] > np.quantile(divided_dict[cell],quantile_val), divided_dict[cell], np.nan)
        
        if cell.startswith('./Data/NMC'): 
            outliers_NMC[cell] = np.where(divided_dict[cell] > np.quantile(divided_dict[cell],quantile_val), divided_dict[cell], np.nan)
        
        if cell.startswith('./Data/NCA'): 
            outliers_NCA[cell] = np.where(divided_dict[cell] > np.quantile(divided_dict[cell],quantile_val), divided_dict[cell], np.nan)
        
    return outliers_LFP, outliers_NMC, outliers_NCA
        


def plot_eqf_cycles(full_cycles_LFP, full_cycles_NMC, full_cycles_NCA, outliers_LFP, outliers_NMC, outliers_NCA): 
    
    """
    This function will plot the likely equivalent full cycles of each cell (we assume that if the values 
    are closer to one then it's an equivalent full_cycle)
    
    Args: 
    ============
    Full_cycles_LFP, full_cycles_NMC, full_cycles_NCA: 
    outliers_LFP, outliers_NMC, outliers_NCA
    
    Output: 
    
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
        
        


