"""
Created on 2 Jan 2022 

This is a general script used for plotting, clustering and general data management. 

@author: Ishaan Jolly

"""

# General libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")
import seaborn as sns
from itertools import chain
import pickle 
import time
import re 

#ts learn libraries
from tslearn.utils import to_time_series_dataset
from tslearn.clustering import TimeSeriesKMeans
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from tslearn.clustering import silhouette_score

# Sklearn libraries 
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans 
from sklearn.preprocessing import normalize

# Scipy libraries
from scipy import interpolate
from scipy.signal import find_peaks, peak_prominences
from scipy import integrate



def plot_eol_batteries(y, y_NCA, x_NCA, y_LFP, x_LFP, y_NMC, x_NMC): 
    """
    Args: 
    y_NCA (dict): interpolated cycles for batteries of NCA chemistry 
    x_NCA (dict): interpolated capacity per nominal capacity of NCA chemistry 
    y_LFP (dict): interpolated cycles for batteries of LFP chemistry 
    x_LFP (dict): interpolated capacity per nominal capacity of LFP chemistry 
    y_NMC (dict): interpolated cycles for batteries of NMC chemistry 
    x_NMC (dict): interpolated capacity per nominal capacity of NMC chemistry 

    Output: 
    Plots of batteries with upto 80% capacity
    """
    x_NMC_temp = {}
    y_NMC_temp = {}
    x_NCA_temp = {}
    y_NCA_temp = {}
    x_LFP_temp = {}
    y_LFP_temp = {}


    for cell in y.keys() : 
        if cell.startswith('NMC'): 
            try:  # select the values above 0.8 only. This ensures that the cells have reached alteast 80% capacity 
                y_NMC_temp[cell]= y_NMC[cell][y_NMC[cell]>0.8]
                x_NMC_temp[cell] = x_NMC[cell][y_NMC[cell]>0.8]
                plt.plot(x_NMC_temp[cell].flat, y_NMC_temp[cell].flat, color = 'red')
            except KeyError: 
                pass
        if cell.startswith('LFP'):
            try: 
                y_LFP_temp[cell]= y_LFP[cell][y_LFP[cell]>0.8]
                x_LFP_temp[cell] = x_LFP[cell][y_LFP[cell]>0.8]
                plt.plot(x_LFP_temp[cell].flat, y_LFP_temp[cell].flat, color = 'blue' )
            except KeyError: 
                pass
        if cell.startswith('NCA'):
            try: 
                y_NCA_temp[cell]= y_NCA[cell][y_NCA[cell]>0.8]
                x_NCA_temp[cell] = x_NCA[cell][y_NCA[cell]>0.8]
                plt.plot(x_NCA_temp[cell].flat, y_NCA_temp[cell].flat, color = 'black')
            except KeyError: 
                pass
            plt.xlabel("Cycles")
            plt.ylabel("% Initial Capacity")
            
    plt.show()


def plot_interpolated_capacity_temp_wise(x, y, x_NMC, y_NMC, x_NCA, y_NCA, y_LFP, x_LFP, temp = ['15C','25C', '35C']): 
      
    """
    The goal of this function is to plot cells of different temperatures together
    
    Args: 
    =======
    x (dict): test cycles of all chemistries 
    y (dict): test capacities of all chemistries
    y_NCA (dict): interpolated cycles for batteries of NCA chemistry 
    x_NCA (dict): interpolated capacity per nominal capacity of NCA chemistry 
    y_LFP (dict): interpolated cycles for batteries of LFP chemistry 
    x_LFP (dict): interpolated capacity per nominal capacity of LFP chemistry 
    y_NMC (dict): interpolated cycles for batteries of NMC chemistry 
    x_NMC (dict): interpolated capacity per nominal capacity of NMC chemistry 
    
    Output: 
    ============
    Temperature wise plots
    
    """
    x_NMC_temp = {}
    y_NMC_temp = {}
    x_NCA_temp = {}
    y_NCA_temp = {}
    x_LFP_temp = {}
    y_LFP_temp = {}
    
    
    # Group cells of the same temperature together 
    if '25C' in temp: 
        for cell in y.keys() : 
            if cell.startswith('NMC_25C'): 
                try: 
                    # select the values above 0.8 only. This ensures that the cells have reached alteast 80% capacity 
                    y_NMC_temp[cell]= y_NMC[cell][y_NMC[cell]>0.8]
                    x_NMC_temp[cell] = x_NMC[cell][y_NMC[cell]>0.8]
                    plt.plot(x_NMC_temp[cell].flat, y_NMC_temp[cell].flat, color = 'blue')
                except KeyError: 
                    continue
            if cell.startswith('LFP_25C'):
                try: 
                    y_LFP_temp[cell]= y_LFP[cell][y_LFP[cell]>0.8]
                    x_LFP_temp[cell] = x_LFP[cell][y_LFP[cell]>0.8]
                    plt.plot(x_LFP_temp[cell].flat, y_LFP_temp[cell].flat, color = 'red' )
                except KeyError: 
                    continue
            if cell.startswith('NCA_25C'):
                try: 
                    y_NCA_temp[cell]= y_NCA[cell][y_NCA[cell]>0.8]
                    x_NCA_temp[cell] = x_NCA[cell][y_NCA[cell]>0.8]
                    plt.plot(x_NCA_temp[cell].flat, y_NCA_temp[cell].flat, color = 'black')
                except KeyError: 
                    continue 
            #sns.scatterplot(x[cell].flat, y[cell].flat, marker = 's')
            plt.xlabel("Cycles")
            plt.ylabel("Initial Capacity (%)")
        plt.show()
    
    if '35C' in temp: 

        for cell in y.keys() : 
            if cell.startswith('NMC_35C'): 
                try: 
                    y_NMC_temp[cell]= y_NMC[cell][y_NMC[cell]>0.8]
                    x_NMC_temp[cell] = x_NMC[cell][y_NMC[cell]>0.8]

                    plt.plot(x_NMC_temp[cell].flat, y_NMC_temp[cell].flat, color = 'blue')
                except KeyError: 
                    continue 
            if cell.startswith('LFP_35C'):
                try: 
                    y_LFP_temp[cell]= y_LFP[cell][y_LFP[cell]>0.8]
                    x_LFP_temp[cell] = x_LFP[cell][y_LFP[cell]>0.8]
                    plt.plot(x_LFP_temp[cell].flat, y_LFP_temp[cell].flat, color = 'red')
                except KeyError: 
                    continue        
            if cell.startswith('NCA_35C'):
                try: 
                    y_NCA_temp[cell]= y_NCA[cell][y_NCA[cell]>0.8]
                    x_NCA_temp[cell] = x_NCA[cell][y_NCA[cell]>0.8]
                    plt.plot(x_NCA_temp[cell].flat, y_NCA_temp[cell].flat, color = 'black')
                except KeyError: 
                    continue     
            
            plt.xlabel("Cycles")
            plt.ylabel("Initial Capacity (%)")
        plt.show()
    
    if '15C' in temp: 

        for cell in y.keys() : 
            if cell.startswith('NMC_15C'): 
                try: 
                    y_NMC_temp[cell]= y_NMC[cell][y_NMC[cell]>0.8]
                    x_NMC_temp[cell] = x_NMC[cell][y_NMC[cell]>0.8]
                    plt.plot(x_NMC_temp[cell].flat, y_NMC_temp[cell].flat, color = 'blue', label = 'NMC')
                except KeyError: 
                    continue
            if cell.startswith('LFP_15C'):
                try: 
                    y_LFP_temp[cell]= y_LFP[cell][y_LFP[cell]>0.8]
                    x_LFP_temp[cell] = x_LFP[cell][y_LFP[cell]>0.8]
                    plt.plot(x_LFP_temp[cell].flat, y_LFP_temp[cell].flat, color = 'red', label = 'LFP')
                except KeyError: 
                    continue
                
            if cell.startswith('NCA_15C'):
                try: 
                    y_NCA_temp[cell]= y_NCA[cell][y_NCA[cell]>0.8]
                    x_NCA_temp[cell] = x_NCA[cell][y_NCA[cell]>0.8]
                    plt.plot(x_NCA_temp[cell].flat, y_NCA_temp[cell].flat,color = 'black', label = 'NCA')
                except KeyError: 
                    continue

            plt.xlabel("Cycles")
            plt.ylabel("Initial Capacity (%)")
        plt.show()
            
    return None


def EOL_evaluation(xnew, ynew): 

    """ 
    We evaluate each cell to identify which of them reach the end of life

    Args: 
    =============
    xnew (dict): interpolated cycles
    ynew (dict): interpolated capacities 
    cells (list): list of cells 

    Output: 
    =============
    y_NCA (dict): interpolated cycles for batteries of NCA chemistry 
    x_NCA (dict): interpolated capacity per nominal capacity of NCA chemistry 
    y_LFP (dict): interpolated cycles for batteries of LFP chemistry 
    x_LFP (dict): interpolated capacity per nominal capacity of LFP chemistry 
    y_NMC (dict): interpolated cycles for batteries of NMC chemistry 
    x_NMC (dict): interpolated capacity per nominal capacity of NMC chemistry 

    EOL_NCA (dict): End of life for NCA chemistry  
    EOL_LFP (dict): End of life for LFP chemistry 
    EOL_NMC (dict): End of life for NMC chemistry 
    """
    
    NOM_NMC = 3
    NOM_LFP = 1.1
    NOM_NCA = 3.2


    test_NMC_interpolated = {}
    test_LFP_interpolated = {}
    test_NCA_interpolated = {}
    EOL_NCA = {} 
    EOL_LFP= {}
    EOL_NMC = {}
    y_NCA = {}
    y_NMC = {} 
    y_LFP = {}
    x_NCA = {}
    x_NMC = {}
    x_LFP = {}

    for cell in ynew.keys(): 

        if len(ynew[cell]) > 1: # Ensure that the there is alteast one test cycle enough to interpolate

            if cell.startswith('NCA'):
                test_NCA_interpolated[cell] = []
                test_NCA_interpolated[cell].append([xnew[cell], ynew[cell]])
                y_NCA[cell] = np.array(test_NCA_interpolated[cell])[:,1]/NOM_NCA ## Dividing by the nominal capacitiy for NCA, which is 3.2
                x_NCA[cell]= np.array(test_NCA_interpolated[cell])[:,0]
                for val in y_NCA[cell].flat: # Array flattening is done to compare each element within an array 
                    if val <= 0.8: # consider values below 
                        for cycle in x_NCA[cell].flat: 
                            EOL_NCA[cell] = cycle
             
             
            if cell.startswith('LFP'):  
                test_LFP_interpolated[cell] = []
                test_LFP_interpolated[cell].append([xnew[cell], ynew[cell]])
                y_LFP[cell] = np.array(test_LFP_interpolated[cell])[:,1]/NOM_LFP  ## Dividing by the nominal capacitiy for LFP, which is 1.1 
                x_LFP[cell] = np.array(test_LFP_interpolated[cell])[:,0]
                for val in y_LFP[cell].flat: 
                    if val <= 0.8:
                        for cycle in x_LFP[cell].flat: 
                            EOL_LFP[cell] = cycle
            

            if cell.startswith('NMC'): 
                test_NMC_interpolated[cell] = []
                test_NMC_interpolated[cell].append([xnew[cell], ynew[cell]])
                y_NMC[cell] = np.array(test_NMC_interpolated[cell])[:,1]/NOM_NMC  # Dividing by the nominal capacity for NMC, which is 3
                x_NMC[cell] = np.array(test_NMC_interpolated[cell])[:,0]
                for val in y_NMC[cell].flat: 
                    if val <=0.8: 
                        for cycle in x_NMC[cell].flat: 
                            EOL_NMC[cell] = cycle
                            
    Total_len = len(y_NCA.keys()) + len(y_NMC.keys()) + len(y_LFP.keys())   
    Total_len_eol = len(EOL_NCA.keys()) + len(EOL_NMC.keys()) + len(EOL_LFP.keys())  
     
    print(f"{Total_len}/86 cells have been interpolated")
    print(f"{Total_len_eol}/86 cells have have reached their EOL")
    
    return y_NCA, x_NCA, y_LFP, x_LFP, y_NMC, x_NMC, EOL_NCA, EOL_LFP, EOL_NMC

def generate_binary_values_scipy(cycle_index, capacity_array): 
    """
    If cycle index match to location in cycle = 1, else 0
    Args: 
    ========
    cycle_index (dict): cycles that are predicted to be test cycles 
    capacity_array (dict): array containing list of cycles. 

    """
    cycles ={}
    for cell in capacity_array.keys(): 
        cycles[cell] = np.array(capacity_array[cell])[:,0].astype(int)
        for i,val in enumerate(cycles[cell]): 
            if i in cycle_index[cell]-1:  
                cycles[cell][i] = 1
            else: 
                cycles[cell][i] = 0
    
    return cycles


def capacity_interpolation(capacity_list, cells, labels, outliers = None, label_val = 1,  verbose = False, plot = False):

    """ 
    Capacity interpolation is done for clusters that are identified to be test cycles [deviants from the normal cycles]
    The interpolation method is fixed to be "linear" although other methods could be used 

    Args: 
    ===============
    capacity_list (list/array) : Unfiltered capacity list in which no prevous interpolation is performed 
    labels (dict) : cluster labels obtained
    label_val (discrete) : cluster label values identified to be test cycles
    verbose (binary) : Default = False, there will no printing of capacity values. 
    plot (binary) : Default = False, there will be no plot for the capacity interpolation

    Output: 
    ==============
    test_capacity_interpolated (list): interpolated list
    xnew (dict): interpolated cycles 
    ynew (dict): interpolated cycle values 

    """ 

    x = {}
    y = {}
    x_top = {}
    y_top ={}
    f = {}
    xnew = {}
    ynew = {}

    test_capacity_interpolated = {}
    for cell in cells:
        test_capacity_interpolated[cell] = []
        if outliers is not None: 
            x[cell] = np.array(capacity_list[cell])[:,0].flatten()[np.where((labels[cell] == label_val) & (outliers[cell] == True))] # Cycle 
            y[cell] = np.array(capacity_list[cell])[:,1].flatten()[np.where((labels[cell] == label_val) & (outliers[cell] == True))] # Capacity 
        else: 
            x[cell] = np.array(capacity_list[cell])[:,0].flatten()[np.where(labels[cell] == label_val)] # Cycle 
            y[cell] = np.array(capacity_list[cell])[:,1].flatten()[np.where(labels[cell] == label_val)] # Capacity 
                
        #y_cell[cell] = np.where(y[cell] > np.mean(y[cell]), y[cell], np.nan) # This would consider all values above the mean 
        #x_cell[cell] = np.where(y[cell] > np.mean(y[cell]) , x[cell], np.nan)
        
        #idx_max[cell] = np.argmax(y[cell])
        # Take the minimum capacity
        #y_max[cell] = y[cell][idx_max[cell]]
        #y_max[cell] = np.minimum.accumulate(y[cell])
        #y[cell] = np.minimum.accumulate(y[cell])
        
        x_top[cell] = []
        y_top[cell]= []

        for i in range(1, len(y[cell])-1):
            if y[cell][i] > y[cell][i+1] and y[cell][i-1] > y[cell][i]:
                y_top[cell].append(y[cell][i])
                x_top[cell].append(x[cell][i])

        if len(y_top[cell]) > 1: 
                if verbose: 
                    print(f"{cell} has appropriate length to proceed to interpolation")
                f[cell]= interpolate.interp1d(x_top[cell], y_top[cell], kind = 'linear', bounds_error=False) # Bound_error = False, out of bounds values are assigned fill_value
                # Interpolate between the first and last cycle values.
                xnew[cell] = np.arange(x[cell][0],x[cell][-1])
                ynew[cell] = f[cell](xnew[cell])
                
                if plot: 
                    plt.plot(x_top[cell], y_top[cell], 'o', xnew[cell], ynew[cell], 'b--')
                    plt.title(cell)
                    plt.xlabel('Cycle')
                    plt.ylabel('Max Capacity (Ah)/ Cycle')
                    plt.show()

                test_capacity_interpolated[cell].append([xnew[cell], ynew[cell]])
                
                if verbose: 
                    print(test_capacity_interpolated[cell])

    return test_capacity_interpolated, xnew, ynew, x, y

def plot_capacities(capacity_dict, cells, type = ['all', 'indv']): 
    """
    General plotting function to plot just capacity curves per cycle. 
    
    Args: 
    ================
    capacity_dict (dict): capacity dictionary containing maximum value of capacity per cycle 
    cells (list): list of cells being considered
    type: 'all' =  individual plots are plotted for each cell, 'indv' =  plots are plotted for each cell 
    
    Returns: 
    ===================
    plots of capacity versus cycle
    
    """
    if 'indv' in type: 
        for cell in cells: 
            plt.plot(capacity_dict[cell]) 
            plt.xlabel("Cycles")
            plt.ylabel("Max Capacity (Ah) /Cycle")
            plt.title(cell)
            plt.show()
            
    if 'all' in type: 
        for cell in cells: 
            plt.plot(capacity_dict[cell]) 
            plt.xlabel("Cycles")
            plt.ylabel("Max Capacity (Ah)/ Cycle")
            #plt.title(cell)
        plt.show()      
            

def plot_test_capacities(capacity_list, capacity_dict,cells, labels, label_val = 1, type = ['all', 'indv']): 
    """
    Plot test capacities that have not been filtered according to every third cycle lemma. 
    
    Args: 
    ===================
    capacity_list (list/array): capacity list of cycles per capacity value // this is the unfiltered capacity list 
    capacity_dict (dict): capacity dictionary containing maximum value of capacity per cycle 
    cells (list): list of cells being considered
    labels (dict): cluster labels obtained 
    label_val (discrete): value of cluster identified to be the test cycle
    type: 'all' =  individual plots are plotted for each cell, 'indv' =  plots are plotted for each cell 

    Returns: 
    ===================
    plot of capacity, indicating the test cycles marked by 'x' 
    
    """
    x = {}
    y = {}
    if 'indv' in type: 
        for cell in cells: 

            # Select x values for fixed cluster labels
            x[cell] = np.array(capacity_list[cell])[:,0].flatten()[np.where(labels[cell] == label_val)] # Cycle 
            y[cell] = np.array(capacity_list[cell])[:,1].flatten()[np.where(labels[cell] == label_val)] # Capacity value     

            sns.scatterplot(x[cell],y[cell], marker = 's', color = 'green')
            
            plt.plot(capacity_dict[cell]) 
            plt.xlabel("Cycles")
            plt.ylabel("Max Capacity (Ah) /Cycle")
            plt.title(cell)
            plt.show()
    
    if 'all' in type: 
        for cell in cells: 

            x[cell] = np.array(capacity_list[cell])[:,0].flatten()[np.where(labels[cell] == label_val)] # Cycle 
            y[cell] = np.array(capacity_list[cell])[:,1].flatten()[np.where(labels[cell] == label_val)] # Capacity value     

            sns.scatterplot(x[cell],y[cell], marker = 's', color = 'green')

            plt.plot(capacity_dict[cell]) 
            plt.xlabel("Cycles")
            plt.ylabel("Max Capacity (Ah)/ Cycle")
            #plt.title(cell)
        plt.show()


def plot_vars(data_dict, cells, var_ = ['I', 'V', 'Q','SOC']): 
    """ 
    General plotting function to ease plotting of different variables such as current, voltage. Other vars can be added per the requirement. 
    """
    if 'I' in var_:
        for cell in cells: 
            for cycle in data_dict[cell].keys(): 
                plt.plot(data_dict[cell][cycle]['Current (A)'])
            plt.title(cell)
            plt.xlabel('In_cycle_time (s)')
            plt.ylabel('Current (A)')
            plt.show()
            
    elif 'V' in var_: 
        for cell in cells: 
            for cycle in data_dict[cell].keys(): 
                plt.plot(data_dict[cell][cycle]['Voltage (V) '])
            plt.title(cell)
            plt.xlabel('In_cycle_time (s)')
            plt.ylabel('Voltage (V)')
            plt.show()
    elif 'Q' in var_: 
        for cell in cells: 
            for cycle in data_dict[cell].keys(): 
                plt.plot(data_dict[cell][cycle]['Charge (C)'])
            plt.title(cell)
            plt.xlabel('In_cycle_time (s)')
            plt.ylabel('Charge (C)')
            plt.show()
    elif 'SOC' in var_: 
        for cell in cells: 
            for cycle in data_dict[cell].keys(): 
                plt.plot(data_dict[cell][cycle]['Charge (C)'])
            plt.title(cell)
            plt.xlabel('In_cycle_time (s)')
            plt.ylabel('Charge (C)')
            plt.show()
            
        
            
                
def plot_test_capacities_filtered(capacity_dict,cells, capacity_array, type = ['all', 'indv']):

    """
    In this function we plot the filtered capacities (under assumption that every third cycle is test cycle)
    
    Args: 
    ==================
    capacity_dict (dict) : capacity dict 
    cells (list) : selected cells for which we want to do interpolation 
    type (binary) : all = all plots on the same axis, indv =  plots on different axis 
    
    Output: 
    ==================
    plot of the capacities
    
    """

    if 'all' in type: 
        plt.figure(figsize=(8,16))
        for cell in cells:  
            if np.array(capacity_array[cell]).size > 0: 
                plt.scatter(np.array(capacity_array[cell])[:, 0], np.array(capacity_array[cell])[:, 1], marker='x')
                plt.title(cell)
                plt.xlabel('Cycle')
                plt.ylabel('Max Capacity (Ah)/ Cycle')
                plt.plot(capacity_dict[cell])             
        plt.show()

    if 'indv' in type: 
        for cell in cells:  
            if np.array(capacity_array[cell]).size > 0: 
                plt.scatter(np.array(capacity_array[cell])[:, 0], np.array(capacity_array[cell])[:, 1], marker='x')
                plt.title(cell)
                plt.xlabel('Cycle')
                plt.ylabel('Max Capacity (Ah)/ Cycle')
                plt.plot(capacity_dict[cell])             
            plt.show()

# not used
def difference_capacities(capacity_dict, cells = None, all_ = ['Y', 'N']): 

    """
    To approximate the error in the observations for capacities per cycle, we find the mean and variance in the observersation 
    
    Args: 
    ================
    capacity_dict (dict) : capacity dict 
    cells (list) : selected cells for which we want to do interpolation 
    all_ (binary) : Y: if selected cell is required to be used, 'N' otherwise
    
    Returns: 
    ================
    Mean and variance of the cells. 

    """
    if 'Y' in all_:
        mean = {}
        var = {}
        for cell in cells: 
            mean[cell] = np.mean(capacity_dict[cell])
            var[cell] = np.var(capacity_dict[cell])
            print(f"{cell} has {mean[cell]} and {var[cell]} for capacity" )
    
    if 'N' in all_: 
        mean = {}
        var = {}
        for cell in capacity_dict.keys(): 
            mean[cell] = np.mean(capacity_dict[cell])
            var[cell] = np.var(capacity_dict[cell])
            print(f"{cell} has {mean[cell]} and {var[cell]} for capacity")


def sil_score(data_dict:dict,cells, labels:dict) -> dict: 
    """
    Calculates the silhuoette score for our unsupervised clustering. 
    
    sil_score = b - a / max(a, b). sil_score -> 1 implies good cluster. 
    
    Args : 
    ========
    trigger: yes: if a sil score of smaller length is required. 
    data_dict: variable(current, voltage, charge) based dictionary
    labels: cluster labels obtained from time series clustering. 
    
    """
    sil_score = {}
    for cell in cells: 
        try: 
            sil_score[cell] = silhouette_score(data_dict[cell][:600], labels[cell][:600], metric = 'dtw')
            print(cell)
        except ValueError: 
            pass
    
    return sil_score


def max_cycles(max_data_dict, cells, all_ = ['Y', 'N']): 
    """
    Convert a dictionary to a list with cycles and capacity values

    Args: 
    =================
    capacity_dict (dict) : capacity dict 
    cells (list) : selected cells for which we want to do interpolation 
    all_ (binary) : Y: if selected cell is required to be used, 'N' otherwise

    Output: 
    ====================
    test_capacity (list): list of cycle, capacity per cell // this is the unfiltered list
    """
    temp = {}

    if 'Y' in all_: 
        for cell in cells: 
            temp[cell] = []
            for i in range(len(max_data_dict[cell])): 
                # Take the index of the cycle and the maximum capacity value associated with it. 
                temp[cell].append([i, max_data_dict[cell][i]])


    if 'N' in all_: 
        for cell in max_data_dict.keys(): 
            temp[cell] = []
            for i in range(len(max_data_dict[cell])): 
                temp[cell].append([i, max_data_dict[cell][i]])

    return temp

def test_capacity_signals(capacity_dict, cells = None, lower_lim=0.010, upper_lim=1): 
    """
    
    This function will be utilising the Scipy signal function to detect the test cycles using Scipy. 
    
    """
    test_cycles = {}
    test_peak_prom = {}
    
    if cells: 
        for cell in cells: 
            test_cycles[cell], _ = find_peaks(np.array(capacity_dict[cell]), prominence=(lower_lim, upper_lim)) # This needs to be tunned further. 
            test_cycles[cell] = test_cycles[cell].astype(int)
            test_peak_prom[cell] = peak_prominences(np.array(capacity_dict[cell]),test_cycles[cell])[0]
    else: 
        for cell in capacity_dict.keys(): 
            test_cycles[cell], _ = find_peaks(np.array(capacity_dict[cell]), prominence=(lower_lim, upper_lim))
            test_cycles[cell] = test_cycles[cell].astype(int)
            test_peak_prom[cell] = peak_prominences(np.array(capacity_dict[cell]),test_cycles[cell])[0]
            
    return test_cycles, test_peak_prom
 
# test_vals[cell] = np.array(capacity_dict[cell])[test_cycles[cell]]


def plot_test_signals(capacity_list, capacity_dict, cells, test_cycles, type = ['all', 'indv']): 
    """
    Plot test capacities that have not been filtered according to every third cycle lemma. 
    
    Args: 
    ===================
    capacity_list (list/array): capacity list of cycles per capacity value // this is the unfiltered capacity list 
    capacity_dict (dict): capacity dictionary containing maximum value of capacity per cycle 
    cells (list): list of cells being considered
    labels (dict): cluster labels obtained 
    label_val (discrete): value of cluster identified to be the test cycle
    type: 'all' =  individual plots are plotted for each cell, 'indv' =  plots are plotted for each cell 

    Returns: 
    ===================
    plot of capacity, indicating the test cycles marked by 'x' 
    
    """
    x = {}
    y = {}
    if 'indv' in type: 
        for cell in cells: 

            # Select x values for fixed cluster labels
            x[cell] = np.array(capacity_list[cell])[:,0][test_cycles[cell]] # Cycle 
            y[cell] = np.array(capacity_list[cell])[:,1][test_cycles[cell]]# Capacity value     

            sns.scatterplot(x[cell],y[cell], marker = 's', color = 'red')
            
            plt.plot(capacity_dict[cell]) 
            plt.xlabel("Cycles")
            plt.ylabel("Max Capacity (Ah) /Cycle")
            plt.title(cell)
            plt.show()
    
    if 'all' in type: 
        for cell in cells: 

            x[cell] = np.array(capacity_list[cell])[:,0][test_cycles[cell]] # Cycle 
            y[cell] = np.array(capacity_list[cell])[:,1][test_cycles[cell]] # Capacity value     

            sns.scatterplot(x[cell],y[cell], marker = 's', color = 'red') # No need to convert into array twice. 

            plt.plot(capacity_dict[cell]) 
            plt.xlabel("Cycles")
            plt.ylabel("Max Capacity (Ah)/ Cycle")
            #plt.title(cell)
        plt.show()


def test_capacity_max_min(capacity_dict, cells = None):
    """ 
    We will be using the local maxima and local minima to obtain the test cycles for batteries. Each local maxima is a test cycle. 
    
    """ 
            
    pass

def common_cycles(true_capacity:dict, predicted_capacity:dict, cells): 
    """
    Find common cycles from unsupervised machine learning: clustering and scipy
    
    """
    pass

def coulomb_counting(data_dict:dict, cells): 
    """
    SOC calculations using standard approach 
    
    Args: 
    ======= 
    data_dict: interpolated data dictionary 
    cells: list of cells
    
    Output: 
    =======
    data dict with SOC

    """
    NOM_LFP = 1.1
    NOM_NCA = 3.2 
    NOM_NMC = 3
    
    for cell in cells:  
        for cycle in data_dict[cell].keys(): 
            if cell.startswith('LFP'): 
                data_dict[cell][cycle]['SOC'] = integrate.cumtrapz(data_dict[cell][cycle]['Current (A)'], x = data_dict[cell][cycle]['Reg_In_Cycle_Time (s)'])/ NOM_LFP
            elif cell.startswith('NCA'): 
                data_dict[cell][cycle]['SOC'] = integrate.cumtrapz(data_dict[cell][cycle]['Current (A)'], x = data_dict [cell][cycle]['Reg_In_Cycle_Time (s)'])/NOM_NCA
            elif cell.startswith('NMC'): 
                data_dict[cell][cycle]['SOC'] = integrate.cumtrapz(data_dict [cell][cycle]['Current (A)'], x = data_dict [cell][cycle]['Reg_In_Cycle_Time (s)'])/NOM_NMC   
    
    return data_dict

def normalise_coulomb_counting(data_dict, cells)->dict: 
    """
    normalise counting to ensure that values lie between 0 and 1 
    
    Args: 
    ========== 
    data_dict: interpolated data dictionary with SOC
    cells: list of cells
    
    Output: 
    ===========
    data dict with normalised SOC values between 0 and 1. 
    """
    #data_dict_new = couloumb_counting(data_dict, cells)
    
    for cell in cells: 
        for cycle in data_dict[cell].keys(): 
            data_dict[cell][cycle]['SOC'] = normalize(np.array(data_dict[cell][cycle]['SOC']).reshape(-1, 1))
    
    return data_dict
    
    
def test_capacity_filtering(capacity_dict, cells = None, all_ = ['Y', 'N']): 

    """
    In this function we filter the test cycles from normal cycles assuming that every third cycle is a test cycle. 

    Args: 
    ====================
    capacity_dict (dict): capacity dict 
    cells (list): selected cells for which we want to do interpolation 
    all_ (binary): Y: if selected cell is required to be used, 'N' otherwise

    Returns: 
    ====================
    test_capacity (list): list of cycle, capacity per cell 
    test_cycles (list): list of test cycles identified
    
    """

    test_cycles = {}
    test_capacity = {}

    if 'Y' in all_: 

        for cell in cells: 
            test_cycles[cell] = len(capacity_dict[cell])*[0]
            test_capacity[cell] = []
            for i in range(len(capacity_dict[cell])): 
                if i in range(0,4):
                    if capacity_dict[cell][i] > capacity_dict[cell][i+4] + 0.2 and capacity_dict[cell][i] > capacity_dict[cell][i+1]:
                        try: 
                            test_cycles[cell][i] = 1
                            test_capacity[cell].append([i, capacity_dict[cell][i]])
                        except KeyError: 
                            print("Something is wrong come back here")

        
                if i  in range(4,len(capacity_dict[cell])-1):
                    if capacity_dict[cell][i] > capacity_dict[cell][i-4] + 0.2 and capacity_dict[cell][i] > capacity_dict[cell][i+1]:
                        try: 
                            test_cycles[cell][i] = 1
                            test_capacity[cell].append([i, capacity_dict[cell][i]])
                        except KeyError: 
                            print("Something is wrong come back here")

    if 'N' in all_: 

        for cell in capacity_dict.keys(): 
            test_cycles[cell] = len(capacity_dict[cell])*[0]
            test_capacity[cell] = []
            for i in range(len(capacity_dict[cell])): 
                if i in range(0,4):
                    if capacity_dict[cell][i] > capacity_dict[cell][i+4] + 0.2 and capacity_dict[cell][i] > capacity_dict[cell][i+1]:
                        try: 
                            test_cycles[cell][i] = 1
                            test_capacity[cell].append([i, capacity_dict[cell][i]])
                        except KeyError: 
                            print("Something is wrong come back here")
    

        
                if i  in range(4,len(capacity_dict[cell])-1):
                    if capacity_dict[cell][i] > capacity_dict[cell][i-4] + 0.2 and capacity_dict[cell][i] > capacity_dict[cell][i+1]:
                        try: 
                            test_cycles[cell][i] = 1
                            test_capacity[cell].append([i, capacity_dict[cell][i]])
                        except KeyError: 
                            print("Something is wrong come back here")

    return test_capacity, test_cycles



def generate_maximum_values(data_dict, cells = None, vars_ = ['C', 'CE', 'DE'],  all_ = ['Y', 'N']): 

    """
    This function generates the maximum value of each variable per cycle. 
    
    Args: 
    ==========
    data_dict (dict): Interpolated data dictionary 
    cells (list): selected cells for which we want the maximum capacity values per cycle 
    all_: Y: if selected cells are to be considered, and N otherwise

    Output 
    ============
    temp_c : list of max values of capacity / cycle
    temp_ce : list of max values of charge energy / cycle 
    temp_de: list of max values of discharge energy / cycle 
    
    """
    # Create default lists for each variable to be considered: Capacity, Charge Energy and Discharge Energy. 
    temp_c = defaultdict(list)
    temp_ce = defaultdict(list)
    temp_de = defaultdict(list)
    
    if 'Y' in all_:  
        for cell in cells: 
            for cycle in data_dict[cell].keys():
                if 'C' in vars_: 
                    temp_c[cell].append(max(data_dict[cell][cycle]['Capacity (Ah)']))
                    #print(f'{cell} processed till now')
                if 'CE' in vars_:
                    temp_ce[cell].append(max(data_dict[cell][cycle]['Charge_Energy (Wh)']))
                    #print(f'{cell} processed till now')
                if 'DE' in vars_: 
                    temp_de[cell].append(max(data_dict[cell][cycle]['Discharge_Energy (Wh)']))
                    #print(f'{cell} processed till now')
 
    if 'N' in all_: 
        for cell, cell_value in data_dict.items: 
             for cycle, cycle_value in cell_value.items():
                if 'C' in vars_: 
                    temp_c[cell].append(max(cycle_value['Capacity (Ah)']))
                    #print(f'{cell} processed till now')
                if 'CE' in vars_:
                    temp_ce[cell].append(max(cycle_value['Charge_Energy (Wh)']))
                    #print(f'{cell} processed till now')
                if 'DE' in vars_: 
                    temp_de[cell].append(max(cycle_value['Discharge_Energy (Wh)']))
                    #print(f'{cell} processed till now')

    return temp_c, temp_ce, temp_de


def identify_test_cycles(labels, cells): 
    """
    With this function we identify the test cycles. 
    
    Args:
    ===========
    
    labels (dict) : These are the predicted values that we get from  
    cells (list) : cells that we are choosing to analyse 

    """
    location_test_cycle = {}
    
    for cell in cells: 
        # Test cycles
        location_test_cycle[cell] = np.where(labels[cell] == 1)
        # Incrementing every element by a number to get cycle values 
        location_test_cycle[cell]= [i+1 for i in location_test_cycle[cell]]
        #print(f'The location of test cycles are for {cell} are {location_test_cycle[cell]}')
        #intersection_cell = set.intersection(*[set(x) for x in location_test_cycle[cell]])
        #print(f"Common test cycles for the cells are {sorted(intersection_cell)}")
        location_test_cycle[cell] = np.array(location_test_cycle[cell] )

    return location_test_cycle



def merge_dictionaries(*args):
    """
    Trivial function to merge dictionaries based on dict *args provided 
    
    """
    return dict(chain.from_iterable(d.items() for d in args))


def time_series_cluster(interpld_data, cells, threshold_val = 900, split = None, cluster_val = 2, store = -1): 

    """
    The goal of this function is to combine processes involved in clustering the time series from interpolation to getting the labels. 
    By default we are only clustering current values, if any other is required please make changes here. 
    
    Args: 
    ==============
    interpld_data (dict): Interpolated data with time series frequency adjusted 
    cells (list): List of cells 
    thershold_val: This value removes the abnormal cycles which were extensively recorded however don't have any accurate data// Default is 900.
    splitting_coef_val: This is the test-train splitting ration 
    cluster_val: Number of cluster for time series
    store(bool): None: it will not store the predicted labels 

    """
    start_time = time.perf_counter ()
    # Step 1: clean the interpolated data // find a way to change the variable here for easier use later
    interpld_data_cleaned = remove_outliers(interpld_data, cells, thershold = threshold_val, vars_ = ['I'] )

    # Step 2: Transform the data into (cycles, cycle length, 1) format
    
    print("By default we are clustering only current values")
    
    data_current, none, none, none, = transform_extend_data(interpld_data_cleaned, cells, vars_ = ['I'], all_ = ['Y'])

    print(f"Zero padding done, here are keys: {data_current.keys()}")

    # Step 3: Scale the time series data 
    train_x_scaled = time_series_scaler(data_current, cells, all_ = ['Y'])

    if split ==  None: 
        # Step 4: Cluster the time series
        y_pred = time_series_kmeans(train_x_scaled, cells, all_ = ['Y'], cluster_value = cluster_val, job_val =None)
        # My machine is not very compatible with parallelisation - this should be attempted on Windows machine's as it might increase the performance
        # 'cause the data size is quite large. 
        if store  == -1: 
            return y_pred
        
        elif store == 1: 
    
            with open('labels.pkl', 'wb') as file:
                pickle.dump(y_pred, file) 

                print("Storing of predictions done")

    elif split == 'True': 
        # Split the data into train_x and train_y sets for quicker time series clustering. Default value is set to 0.6 //
        print("Default value for splitting is set to 0.6")
        
        train_x, train_y = test_train_split(train_x_scaled, cells, splitting_coef = 0.6)
        
        y_pred_1 = time_series_kmeans(train_x, cells, all_ = ['Y'], cluster_value = 2, job_val =None) # 60% of the training data

        y_pred_2 = time_series_kmeans(train_y, cells, all_ = ['Y'], cluster_value = 2, job_val =None) # 40% of the training data 
        # Merge predicted values 
        y_pred = {key:np.hstack([y_pred_1[key],y_pred_2[key]]) for key in y_pred_1.keys()} # Stack both y_pred1 and y_pred2 on top of each other. 
        
    end_time = time.perf_counter()
    print(f"Time elapsed: {end_time - start_time}")
        
    if store  == -1: 
        return y_pred
        
    elif store == 1: 
        with open('labels', 'wb') as file:
            pickle.dump(y_pred_1, file) 

            print("Storing of predictions done")


def time_series_scaler(data_dict, cells = None, all_ = ['Y', 'N']): 
    
    """
    This function is used to scale the time series.

    Args: 
    data_dict: dictionary with array of shape: (cycles, length of cycles, 1)
    cells: cells that you want to be considered
    all_: Y: selected cells will be considered, N: all cells will be considered

    """
    data_scaled = {}

    if 'Y' in all_: 
        for cell in cells: 
            if np.array(data_dict[cell]).size > 1:
                data_scaled[cell] = TimeSeriesScalerMeanVariance().fit_transform(data_dict[cell])
                print(f"{cell} has been scaled")
    
    if 'N' in all_: 
        for cell in data_dict.keys(): 
            if np.array(data_dict[cell]).size > 1:
                data_scaled[cell] = TimeSeriesScalerMeanVariance().fit_transform(data_dict[cell])
                print(f"{cell} has been scaled")
    
    return data_scaled

def time_series_kmeans(data_dict, cells, all_ = ['Y', 'N'], cluster_value = 2, job_val = None, verbose = True): 

    """
    This function clusters the time series with Dynamic Time Wrapping and K Means. 
    
    Args: 
    ================
    data_dict: dictionary with array of shape (x,y,1)
    cells: cells that you want to be considered
    all_: Y: selected cells will be considered, N: all cells will be considered
    job_val: Set as default = None. It is used to exploit the paralleism in order to do the clustering faster. 
    
    Output: 
    ================
    y_pred: labels of the clusters 

    """
    print("By default we are using dtw. If a change to soft dtw is required, please do in the function")
    km = {}
    y_pred = {}
    
    if 'Y' in all_: 
        for cell in cells: 
            print(f"{cell}'s clustering begins")
            km[cell] = TimeSeriesKMeans(n_clusters = cluster_value, verbose = True, metric = 'dtw', n_jobs = job_val, random_state=1234)
            y_pred[cell] = km[cell].fit_predict(data_dict[cell])
            print(f"{cell} has been clustered")

    if 'N' in all_: 
        for cell in data_dict.keys(): 
            print(f"{cell}'s clustering begins")
            km[cell] = TimeSeriesKMeans(n_clusters = cluster_value, verbose = True, metric = 'dtw', n_jobs = job_val, random_state=1234)
            y_pred[cell] = km[cell].fit_predict(data_dict[cell])
            print(f"{cell} has been clustered")


    return y_pred


def test_train_split(data, cells, splitting_coef = 0.6): 
    """
    This function splits the data into 2 parts for efficient clustering. 
    
    Args: 
    ===================
    data (array): 1D array containing per cycle data for each cell 
    cells (list): list of cells to perform the time series clustering 
    splitting_coef (discrete): splitting ration into train and test sets 

    Output: 
    ========================

    train_x (array), test_x (array): spilt data according to splitting coef

    """

    train_x = {}
    train_y = {}
    X = {}
    for cell in cells: 
        X[cell] = int(splitting_coef*(len(data[cell])))
        train_x[cell], train_y[cell] = data[cell][:X[cell]], data[cell][X[cell]:]

    return train_x, train_y


# not used
def nan_counter(data, cells): 

    """
    This function gives us the nan values present in a data dictionary in each array // Useless remove this. 

    """
    list_of_series = data.copy()

    nan_polluted = {}
    for cell in cells: 
        nan_polluted[cell] = 0
        for series in list_of_series[cell]:
            if np.isnan(series).sum()> 0:
                nan_polluted[cell]+=1
        print(nan_polluted[cell])


def array_length(data_dict, cells):
    """
    This function should tell us if length of each array in a data dictionary is same. // In essence it's the length of each cycle. 

    Args: 
    =========
    data_dict(dict): cell data dictionary // This is compatible with interpolated_data dictionary 
    cells(list): selected cells for which we want to find length
    
    Output 
    =========
    Length of cycles in the data dictionary 

    """
    series_lengths = {}
    for cell in cells: 
        series_lengths[cell] = {len(series) for series in data_dict[cell]}
        print(f"{cell} has series lengths {series_lengths[cell]}")


def remove_outliers(data_dict, cells, thershold = 900 , vars_ = ['I', 'V', 'Q', 'C'], verbose = False): 
    """
    This function removes outliers from the data, particularly the data not present. 
    
    Args: 
    ===========
    data_dict (dict): interpolated data dictionary with Current, Voltage, Capacity and Charge values 
    cells(list): cells to be considered for the outlier removal 
    thershold: 
    vars_: variables to be considered 

    Output: 
    =========== 
    cleaned data dictionary without outliers 

    """  
    for cell in cells: 
        for cycle, cycle_value in data_dict[cell].copy().items(): 
            if 'I' in vars_: 
                length = len(cycle_value['Current (A)'])
                if length > thershold: 
                    if verbose: 
                        print(f"This {cell} with cycle {cycle} has length {length}")
                    del data_dict[cell][cycle]
            if 'V' in vars_: 
                length = len(cycle_value['Voltage (V) '])
                if length > thershold: 
                    if verbose: 
                        print(f"This {cell} with cycle{cycle} has length {length}")
                    del data_dict[cell][cycle]
            if 'Q' in vars_: 
                length = len(cycle_value['Charge (C)'])
                if length > thershold: 
                    if verbose: 
                        print(f"This {cell} with  cycle {cycle} has length {length}")
                    del data_dict[cell][cycle]
            if 'C' in vars_: 
                length = len(cycle_value['Capacity (Ah)'])
                if length > thershold: 
                    if verbose: 
                        print(f"This {cell} with {cycle} has length {length}")
                    del data_dict[cell][cycle]

    return data_dict

def remove_outliers_contigency(data_dict, cells, cells_not_considered = None, thershold = 900 , vars_ = ['I', 'V', 'Q', 'C']): 
    """
    This function removes outliers from the data, particularly the data not present. This method also considers 
    
    Args: 
    ===========
    data_dict (dict): interpolated data dictionary with Current, Voltage, Capacity and Charge values // if more values 
    cells(list): cells to be considered for the outlier removal 
    thershold: 
    vars_: variables to be considered 
    cells_not_considered (list): cells do have any such requirement of outlier removal

    Output: 
    =========== 
    cleaned data dictionary without outliers 

    """
    # This is a logistical issue due to the stupidy in my removing of outliers very late in the process. 
    # Typically this should not arise.
    
    cells = list(cells)
    cells_new = [x for x in cells if x not in cells_not_considered ]
    print(f"New number of cells: {len(cells_new)}")
            
    for cell in cells_new: 
        for cycle, cycle_value in data_dict[cell].copy().items(): 
            if 'I' in vars_: 
                length = len(cycle_value['Current (A)'])
                if length > thershold: 
                    print(f"This {cell} with cycle {cycle} has length {length}")
                    del data_dict[cell][cycle]
            if 'V' in vars_: 
                length = len(cycle_value['Voltage (V) '])
                if length > thershold: 
                    print(f"This {cell} with cycle{cycle} has length {length}")
                    del data_dict[cell][cycle]
            if 'Q' in vars_: 
                length = len(cycle_value['Charge (C)'])
                if length > thershold: 
                    print(f"This {cell} with  cycle {cycle} has length {length}")
                    del data_dict[cell][cycle]
            if 'C' in vars_: 
                length = len(cycle_value['Capacity (Ah)'])
                if length > thershold: 
                    print(f"This {cell} with {cycle} has length {length}")
                    del data_dict[cell][cycle]

    return data_dict


def transform_data(data_dict, cells = None, vars_ = ['I', 'V' , 'Q', 'C', 'CE', 'DE', 'SOC'], all_ = ['Y','N']): 

    """
    This function just transform the data into shape (cycle, cycle len, 1) for each cell. Each cycle is not of the same length.
    
    Args: 
    ====================
    data_dict (dict) : Interpolated dictionary of all the cells
    cells (list) : list of cells to consider for analysis at a time
    vars_ (discrete) : I: Current, V: Voltage, Q: Charge, C: Capacity 
    all_ (binary): 'Y' select cells will be processed else 'N' all cells will be processed

    Output: 
    ===================
    
    time series data with shape (dict): (cycles, max extended lenght, 1)
    data_current (dict):  dict for current 
    data_voltage (dict): dict for voltage 
    data_charge (dict): dict for charge
    data_capacity (dict): dict for capacity 
    data_SOC (dict): dict for SOC

    """
    #print("function has started executing")
    
    temp_list_current = defaultdict(list)
    temp_list_voltage = defaultdict(list)
    temp_list_charge = defaultdict(list)
    temp_list_capacity = defaultdict(list)
    temp_list_charge_energy = defaultdict(list)
    temp_list_discharge_energy = defaultdict(list)
    temp_list_SOC = defaultdict(list)

    data_current = dict()
    data_voltage = dict()
    data_charge = dict()
    data_capacity = dict()
    data_charge_energy = dict()
    data_discharge_energy = dict()
    data_SOC = dict()

    if 'Y' in all_: 

        for cell in cells: 
            for cycle in data_dict[cell].keys():

                if 'I' in vars_: 
                    temp_list_current[cell].append(data_dict[cell][cycle]['Current (A)'])
                    data_current[cell] = np.nan_to_num(temp_list_current[cell])
                    print(f'{cell} and {cycle} processed till now')

                if 'V' in vars_: 
                    temp_list_voltage[cell].append(data_dict[cell][cycle]['Voltage (V) '])
                    data_voltage[cell] = np.nan_to_num(temp_list_voltage[cell])
                    print(f'{cell} and {cycle} processed till now')

                if 'Q' in vars_: 
                    temp_list_charge[cell].append(data_dict[cell][cycle]['Charge (C)'])
                    data_charge[cell] = np.nan_to_num(temp_list_charge[cell])
                    print(f'{cell} and {cycle} processed till now')
                
                if 'C' in vars_: 
                    temp_list_capacity[cell].append(data_dict[cell][cycle]['Capacity (Ah)'])
                    data_capacity[cell] = np.nan_to_num(temp_list_capacity[cell])
                    print(f'{cell} and {cycle} processed till now')
                
                if 'CE' in vars_: 
                    temp_list_charge_energy[cell].append(data_dict[cell][cycle]['Charge_Energy (Wh)'])
                    data_charge_energy[cell] = np.nan_to_num(temp_list_charge_energy[cell])
                    print(f'{cell} and {cycle} processed till now')
                
                if 'DE' in vars_: 
                    temp_list_discharge_energy[cell].append(data_dict[cell][cycle]['Discharge_Energy (Wh)'])
                    data_discharge_energy[cell] = np.nan_to_num(temp_list_discharge_energy[cell])
                    print(f'{cell} and {cycle} processed till now')
                
                if 'SOC' in vars_: 
                    temp_list_SOC[cell].append(data_dict[cell][cycle]['SOC'])
                    data_SOC[cell] = np.nan_to_num(temp_list_SOC[cell])
                    print(f'{cell} and {cycle} processed till now')
                    
                    

    if 'N' in all_: 

        for cell, cell_value in data_dict.items(): 
            for cycle, cycle_value in cell_value.items(): 

                if 'I' in vars_: 
                    temp_list_current[cell].append(data_dict[cell][cycle]['Current (A)'])
                    data_current[cell] = np.nan_to_num(temp_list_current[cell])
                    print(f'{cell} and {cycle} processed till now')

                if 'V' in vars_: 
                    temp_list_voltage[cell].append(data_dict[cell][cycle]['Voltage (V) '])
                    data_voltage[cell] = np.nan_to_num(temp_list_voltage[cell])
                    print(f'{cell} and {cycle} processed till now')

                if 'Q' in vars_: 
                    temp_list_charge[cell].append(data_dict[cell][cycle]['Charge (C)'])
                    data_charge[cell] = np.nan_to_num(temp_list_charge[cell])
                    print(f'{cell} and {cycle} processed till now')
                
                if 'C' in vars_: 
                    temp_list_capacity[cell].append(data_dict[cell][cycle]['Capacity (Ah)'])
                    data_capacity[cell] = np.nan_to_num(temp_list_capacity[cell])
                    print(f'{cell} and {cycle} processed till now')
                
                if 'CE' in vars_: 
                    temp_list_charge_energy[cell].append(data_dict[cell][cycle]['Charge_Energy (Wh)'])
                    data_charge_energy[cell] = np.nan_to_num(temp_list_charge_energy[cell])
                    print(f'{cell} and {cycle} processed till now')
                
                if 'DE' in vars_: 
                    temp_list_discharge_energy[cell].append(data_dict[cell][cycle]['Discharge_Energy (Wh)'])
                    data_discharge_energy[cell] = np.nan_to_num(temp_list_discharge_energy[cell])
                    print(f'{cell} and {cycle} processed till now')
                
                if 'SOC' in vars_: 
                    temp_list_SOC[cell].append(data_dict[cell][cycle]['SOC'])
                    data_SOC[cell] = np.nan_to_num(temp_list_SOC[cell])
                    print(f'{cell} and {cycle} processed till now')
            

    #print("function has finished executing")
    
    return data_current, data_voltage, data_charge, data_capacity, data_charge_energy, data_discharge_energy, data_SOC



def transform_extend_data_contigency(data_dict, cells, vars_ = ['I', 'V' , 'Q', 'C'], all_ = ['Y', 'N'], max_cycles = 2000 ): 

    """
    This is a contigency function which considered only partial cycles for clustering. Each of the max_cycles are extended to the same length per the max length of each cell. 
    
    Args: 
    ====================
    data_dict (dict) : Interpolated dictionary of all the cells
    cells (list) : list of cells to consider for analysis at a time
    vars_ (discrete) : I: Current, V: Voltage, Q: Charge, C: Capacity 
    all_ (binary): 'Y' select cells will be processed else 'N' all cells will be processed

    Output: 
    ===================
    
    time series data with shape (dict): (cycles, max extended lenght, 1)
    data_current (dict):  dict for current 
    data_voltage (dict): dict for voltage 
    data_charge (dict): dict for charge
    data_capacity (dict): dict for capacity 

    """
    #print("function has started executing")
    
    temp_list_current = defaultdict(list)
    temp_list_voltage = defaultdict(list)
    temp_list_charge = defaultdict(list)
    temp_list_capacity = defaultdict(list)

    data_current = dict()
    data_voltage = dict()
    data_charge = dict()
    data_capacity = dict()

    if 'Y' in all_: 
        for cell in cells: 
            for cycle in data_dict[cell].keys():

                if 'I' in vars_: 
                    temp_list_current[cell].append(data_dict[cell][cycle]['Current (A)'])
                    data_current[cell] = to_time_series_dataset(temp_list_current[cell][:max_cycles])
                    data_current[cell] = np.nan_to_num(data_current[cell])
                    print(f'{cell} and {cycle} processed till now')

                if 'V' in vars_: 
                    temp_list_voltage[cell].append(data_dict[cell][cycle]['Voltage (V) '])
                    data_voltage[cell] = to_time_series_dataset(temp_list_voltage[cell][:max_cycles])
                    data_voltage[cell] = np.nan_to_num(data_voltage[cell])
                    print(f'{cell} and {cycle} processed till now')

                if 'Q' in vars_: 
                    temp_list_charge[cell].append(data_dict[cell][cycle]['Charge (C)'])
                    data_charge[cell] = to_time_series_dataset(temp_list_charge[cell][:max_cycles])
                    data_charge[cell] = np.nan_to_num(data_charge[cell])
                    print(f'{cell} and {cycle} processed till now')
            
                if 'C' in vars_: 
                    temp_list_capacity[cell].append(data_dict[cell][cycle]['Capacity (Ah)'])
                    data_capacity[cell] = to_time_series_dataset(temp_list_capacity[cell][:max_cycles])
                    data_capacity[cell] = np.nan_to_num(data_capacity[cell])
                    print(f'{cell} and {cycle} processed till now')
    
    if 'N' in all_: 

        for cell, cell_value in data_dict.items(): 
            for cycle, cycle_value in cell_value.items(): 

                if 'I' in vars_: 
                    temp_list_current[cell].append(data_dict[cell][cycle]['Current (A)'])
                    data_current[cell] = to_time_series_dataset(temp_list_current[cell][:max_cycles])
                    data_current[cell] = np.nan_to_num(temp_list_current[cell])
                    print(f'{cell} and {cycle} processed till now')

                if 'V' in vars_: 
                    temp_list_voltage[cell].append(data_dict[cell][cycle]['Voltage (V) '])
                    data_voltage[cell] = to_time_series_dataset(temp_list_voltage[cell][:max_cycles])
                    data_voltage[cell] = np.nan_to_num(temp_list_voltage[cell])
                    print(f'{cell} and {cycle} processed till now')

                if 'Q' in vars_: 
                    temp_list_charge[cell].append(data_dict[cell][cycle]['Charge (C)'])
                    data_charge[cell] = to_time_series_dataset(temp_list_charge[cell][:max_cycles])
                    data_charge[cell] = np.nan_to_num(temp_list_charge[cell])
                    print(f'{cell} and {cycle} processed till now')
                
                if 'C' in vars_: 
                    temp_list_capacity[cell].append(data_dict[cell][cycle]['Capacity (Ah)'])
                    data_capacity[cell] = to_time_series_dataset(temp_list_capacity[cell][:max_cycles])
                    data_capacity[cell] = np.nan_to_num(temp_list_capacity[cell])
                    print(f'{cell} and {cycle} processed till now')


    #print("function has finished executing") # Sanity check
    
    return data_current, data_voltage, data_capacity, data_charge



def transform_extend_data(data_dict, cells, vars_ = ['I', 'V' , 'Q', 'C'], all_ = ['Y', 'N']): 

    """
    This function tranforms the extended data in order to get each cycle within a cell to same lenght
    
    Args: 
    ====================
    data_dict (dict) : Interpolated dictionary of all the cells
    cells (list) : list of cells to consider for analysis at a time
    vars_ (discrete) : I: Current, V: Voltage, Q: Charge, C: Capacity 
    all_ (binary): 'Y' select cells will be processed else 'N' all cells will be processed

    Output: 
    time series data with shape (dict): (cycles, max extended lenght, 1)
    data_current (dict):  dict for current 
    data_voltage (dict): dict for voltage 
    data_charge (dict): dict for charge
    data_capacity (dict): dict for capacity 

    """
    #print("function has started executing")
    
    # Define initial dictionaries 
    temp_list_current = defaultdict(list)
    temp_list_voltage = defaultdict(list)
    temp_list_charge = defaultdict(list)
    temp_list_capacity = defaultdict(list)

    data_current = dict()
    data_voltage = dict()
    data_charge = dict()
    data_capacity = dict()

    if 'Y' in all_: 
        for cell in cells: 
            for cycle in data_dict[cell].keys():

                if 'I' in vars_: 
                    temp_list_current[cell].append(data_dict[cell][cycle]['Current (A)'])
                    data_current[cell] = to_time_series_dataset(temp_list_current[cell]) # Shape change to (cycles, max cycle len, 1)
                    data_current[cell] = np.nan_to_num(data_current[cell])
                    print(f'{cell} and {cycle} processed till now')

                if 'V' in vars_: 
                    temp_list_voltage[cell].append(data_dict[cell][cycle]['Voltage (V) '])
                    data_voltage[cell] = to_time_series_dataset(temp_list_voltage[cell])
                    data_voltage[cell] = np.nan_to_num(data_voltage[cell])
                    print(f'{cell} and {cycle} processed till now')

                if 'Q' in vars_: 
                    temp_list_charge[cell].append(data_dict[cell][cycle]['Charge (C)'])
                    data_charge[cell] = to_time_series_dataset(temp_list_charge[cell])
                    data_charge[cell] = np.nan_to_num(data_charge[cell])
                    print(f'{cell} and {cycle} processed till now')
            
                if 'C' in vars_: 
                    temp_list_capacity[cell].append(data_dict[cell][cycle]['Capacity (Ah)'])
                    data_capacity[cell] = to_time_series_dataset(temp_list_capacity[cell])
                    data_capacity[cell] = np.nan_to_num(data_capacity[cell])
                    print(f'{cell} and {cycle} processed till now')
    
    if 'N' in all_: 

        for cell, cell_value in data_dict.items(): 
            for cycle, cycle_value in cell_value.items(): 

                if 'I' in vars_: 
                    temp_list_current[cell].append(data_dict[cell][cycle]['Current (A)'])
                    data_current[cell] = to_time_series_dataset(temp_list_current[cell])
                    data_current[cell] = np.nan_to_num(temp_list_current[cell])
                    print(f'{cell} and {cycle} processed till now')

                if 'V' in vars_: 
                    temp_list_voltage[cell].append(data_dict[cell][cycle]['Voltage (V) '])
                    data_voltage[cell] = to_time_series_dataset(temp_list_voltage[cell])
                    data_voltage[cell] = np.nan_to_num(temp_list_voltage[cell])
                    print(f'{cell} and {cycle} processed till now')

                if 'Q' in vars_: 
                    temp_list_charge[cell].append(data_dict[cell][cycle]['Charge (C)'])
                    data_charge[cell] = to_time_series_dataset(temp_list_charge[cell])
                    data_charge[cell] = np.nan_to_num(temp_list_charge[cell])
                    print(f'{cell} and {cycle} processed till now')
                
                if 'C' in vars_: 
                    temp_list_capacity[cell].append(data_dict[cell][cycle]['Capacity (Ah)'])
                    data_capacity[cell] = to_time_series_dataset(temp_list_capacity[cell])
                    data_capacity[cell] = np.nan_to_num(temp_list_capacity[cell])
                    print(f'{cell} and {cycle} processed till now')

    #print("function has finished executing") # Sanity check
    
    return data_current, data_voltage, data_capacity, data_charge


def plot_clusters(data_dict, cells, labels, alpha_val = 1, vars_ = ['I','V','Q','C']): 
    """
    Plot the clustered and non clustered cycles per cell.

    Args: 
    data_dict: dictionary with arrays of shape(x,y,1)
    cells: specific cells 
    labels: cluster labels obtained from time series clustering // can work with any clustering
    alpha_val: opacity of cycle values

    """
    for cell in cells:

        plt.figure(figsize=(6, 5))

        for yi in range(2):   

            for xx in data_dict[cell][labels[cell]== yi]: 

                plt.plot(xx.ravel(), alpha = alpha_val) # Flattens the lables array to mask it with a variable array with shape (cycle, cycle len, 1)
            plt.title(f"{cell} with cluster {yi}")

            if 'I' in vars_: 
                plt.ylabel("Current (A)")
            if 'V' in vars_: 
                plt.ylabel('Voltage (V)')
            if 'Q' in vars_: 
                plt.ylabel('Charge (C)')
            if 'C' in vars_: 
                plt.ylabel('Capacity (Ah')

            plt.xlabel("In_Cycle_Time (s)")

            plt.tight_layout()
            plt.show()


def plot_transformed_data(data_dict, cells, alpha_val = 1, vars_ = ['I','V','Q','C']): 

    """
    Plot the transformed data of shape: (x,y,1)

    Args: 
    data_dict: dictionary with arrays of shape(x,y,1)
    cells: specific cells 
    alpha_val: opacity of cycle values
    
    """

    for cell in cells: 

        plt.figure(figsize=(6, 5))

        for xx in data_dict[cell]: 

            plt.plot(xx.ravel(), alpha = alpha_val)

        plt.title(cell)
        if 'I' in vars_: 
            plt.ylabel("Current (A)")
        if 'V' in vars_: 
            plt.ylabel('Voltage (V)')
        if 'Q' in vars_: 
            plt.ylabel('Charge (C)')
        if 'C' in vars_: 
            plt.ylabel('Capacity (Ah')

        plt.xlabel("In_Cycle_Time (s)")
        plt.tight_layout()
        plt.show()

# Not used
def dim_reduction(data_dict, cells, num_comp=2): 
    ''' 
    We use this function to perfom PCA analysis on time series data. Our goal is to reduce multi-dimension data to two dimensions
    Args: 

    train_x:/ data_dict: time series data with shape: (cycles, max extended lenght, 1)  
    cells: list of cells to consider at a time 

    Output:
    mySeries_transformed: 2 dimensional dictionary with transformed values 
    ''' 
    # Initialise empty dictionaries 
    pca = {}
    my_series_transformed = {}
    train_2_x = {}
    n_samples = {}
    nx = {}
    ny = {}

    for cell in cells:
        n_samples[cell], nx[cell], ny[cell] = data_dict[cell].shape
        # Reshape this two from a 2D array from a 1D array 
        train_2_x[cell] = data_dict[cell].reshape((n_samples[cell],nx[cell]*ny[cell]))
        # Convert the nan values to zero 
        train_2_x[cell] = np.nan_to_num(train_2_x[cell])
        # PCA dim reduction to two components
        pca[cell] = PCA(n_components= num_comp)
        # Transform the series to 2D 
        my_series_transformed[cell]= pca[cell].fit_transform(train_2_x[cell])
        
    return my_series_transformed
        
# Not used        
def Kmeans_clustering(data_dict, cells, cluster_val =2, mx_iter = 5000): 

    """
    We use this function to do KMeans clustering post-finding doing the PCA 
    
    data_dict: 2D data dictionary 
    
    cells: list of cells to be considered for analysis 
    mx_iter: fix the number of iterations for Kmeans. This might not might not resut in optimal clusters. 
    """
    
    k_clusters = {}
    labels = {}

    for cell in cells:
        k_clusters[cell] = KMeans(n_clusters = cluster_val, max_iter = mx_iter, random_state=1234)
        labels[cell] = k_clusters[cell].fit_predict(data_dict[cell])

    return labels

def pickle_load(file:str):
    """
    Trivial function to load a pickle file
    
    file (str): string name of the file
    
    """ 
    file_1 = open(file,'rb')
    pickle_data = pickle.load(file_1)
    return pickle_data


def replace_keys(dct:dict): 
    """
    Typical function to replace dictionary keys. 
    
    """
    set2 = list(map(lambda x: x.replace('./Data/','').replace('_timeseries.csv',''), dct.keys()))
    df_temp = dct.copy()
    
    for key, n_key in zip(df_temp.keys(), set2):
        dct[n_key] = dct.pop(key)

    #print(dct.keys()) Sanity check 
    
    return dct 


def change_value(dict): 

    result = {}
    for key in dict.keys():
        result[key] = re.sub(r'_timeseries.csv','',key)
    return result

def change_values_again(dict): 
    result = {}
    for key in dict.values(): 
        if key.startswith('./SNL'): 
            if 'LFP' in key: 
                result[key] = re.sub(r'^.*?_LFP','LFP',key)
            if 'NCA' in key: 
                result[key] = re.sub(r'^.*?_NCA','NCA',key)
            if 'NMC' in key: 
                result[key] = re.sub(r'^.*?_NMC','NMC',key)                
        if key.startswith('./OX'): 
            result[key] = re.sub(r'^.*?_LCO','LCO',key)
        elif key.startswith('./UL'): 
            result[key] = re.sub(r'^.*?_NCA','NCA',key)
        elif key.startswith('./CALCE'): 
            result[key] = re.sub(r'^.*?_LCO','LCO', key)
        elif key.startswith('./HNEI'): 
            result[key] = re.sub(r'^.*?_NMC_LCO','NMC_LCO', key)
    
    return result 

def subsitute_keys(dct:dict): 
    
    df_temp = dct.copy()
    
    results = change_value(dct)
    results_new = change_values_again(results)
    
    for key, n_key in zip(df_temp.keys(), results_new.values()):
        dct[n_key] = dct.pop(key)
    
    print(dct.keys()) #Sanity check 
    
    return dct