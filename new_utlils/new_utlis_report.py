"""
This is a general file used for making the report for Battery data cleaning. I have used fast dtw for plotting. This however was not used when clustering. 

@author: Ishaan 


"""
import numpy as np 
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt 

from scipy.stats import t
from scipy import spatial
from scipy.spatial.distance import euclidean

from fastdtw import fastdtw

import seaborn as sns 

def confidence_interval(sil_score:dict): 
    """
    Aims to provide confidence interval for silhouette score
    """
    
    x = np.array(list(sil_score.values()))
    
    m = x.mean() 
    s = x.std() 
    dof = len(x)-1 
    confidence = 0.95
    t_crit = np.abs(t.ppf((1-confidence)/2,dof))
    confidence_interval = (m-s*t_crit/np.sqrt(len(x)), m+s*t_crit/np.sqrt(len(x))) 
    
    print(confidence_interval)
    
def percentile_based_interval(sil_score:dict): 
    """
    Percentile based confidence interval for silhouette score
    
    """
    x =  np.array(list(sil_score.values()))
    confidence = 0.95
    confidence_interval = np.percentile(x,[100*(1-confidence)/2,100*(1-(1-confidence)/2)])
    
    print(confidence_interval)
    
def latex_table_generator(dct:dict): 
    """
    Prints latex tables for the report 
    """
    df = pd.DataFrame(dct.values(), dct.keys())
    print(df.to_latex())


def calculate_cosine_distance(a, b):
    """
    Calculates cosine distance between two arrays 
    
    """
    cosine_distance = float(spatial.distance.cosine(a, b))
    return cosine_distance

def calculate_cosine_similarity(a, b):
    """
    Calculates cosine similarity between two arrays
    
    """
    cosine_similarity = 1 - calculate_cosine_distance(a, b)
    return cosine_similarity

def extract_select_cycles(data_dict, cells, cycle_1, cycle_2): 
    """
    Use select cycles to show DTW distance exceution

    """
    cycle_1 = str(cycle_1) 
    cycle_2 = str(cycle_2)
    
    for cell in cells: 
        #for cycle in data_dict[cell].keys(): 
        x = np.array(data_dict[cell][cycle_1]['Current (A)']) 
        y = np.array(data_dict[cell][cycle_2]['Current (A)']) 
    return x, y
    

def compute_euclidean_distance_matrix(x, y): 
    """
    Computes euclidean distance matrix for the report. 
    """
    dist = np.zeros((len(y), len(x)))
    for i in range(len(y)):
        for j in range(len(x)):
            dist[i,j] = (x[j]-y[i])**2
    return dist

def compute_accumulated_cost_matrix(x, y):
    """
    Computes the accumilated cost matrix for the report. 
    """
    distances = compute_euclidean_distance_matrix(x, y)

    # Initialization
    cost = np.zeros((len(y), len(x)))
    cost[0,0] = distances[0,0]
    
    for i in range(1, len(y)):
        cost[i, 0] = distances[i, 0] + cost[i-1, 0]  
        
    for j in range(1, len(x)):
        cost[0, j] = distances[0, j] + cost[0, j-1]  

    # Accumulated warp path cost
    for i in range(1, len(y)):
        for j in range(1, len(x)):
            cost[i, j] = min(
                cost[i-1, j],    # insertion
                cost[i, j-1],    # deletion
                cost[i-1, j-1]   # match
            ) + distances[i, j] 
            
    return cost

def dtw_cost_path(x,y): 
    """ 
    calculates dtw distance and wrap path for the report
    
    """
    dtw_distance, warp_path = fastdtw(x, y, dist= euclidean)
    
    return dtw_distance, warp_path

def plot_cost_matrix(warp_path, cost_matrix):  
    """
    cost matrix and dtw showcasing
    
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    ax = sns.heatmap(cost_matrix, annot=True, square=True, linewidths=0.1, cmap="YlGnBu", ax=ax)
    ax.invert_yaxis()

    # Get the warp path in x and y directions
    path_x = [p[0] for p in warp_path]
    path_y = [p[1] for p in warp_path]

    # Align the path from the center of each cell
    path_xx = [x+0.5 for x in path_x]
    path_yy = [y+0.5 for y in path_y]

    ax.plot(path_xx, path_yy, color='blue', linewidth=3, alpha=0.2)

def plot_dtw_distance(wrap_path, x, y): 
    """
    Plots DTW distance from one battery to another
    
    """
    fig, ax = plt.subplots(figsize=(20,30))

    # Remove the border and axes ticks
    fig.patch.set_visible(False)
    ax.axis('off')

    for [map_x, map_y] in wrap_path:
        ax.plot([map_x, map_y], [x[map_x], y[map_y]], '--k', linewidth=6)

    ax.plot(x, '-ro', linewidth=2)
    ax.plot(y, '-bo', linewidth=2)
    
    #ax.set_title("DTW Distance", fontsize=, fontweight="bold")
    
