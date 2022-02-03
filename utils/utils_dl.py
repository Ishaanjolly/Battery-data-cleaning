from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
import numpy as np
from scipy.interpolate import interp1d
import pandas as pd
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from scipy.integrate import cumtrapz as cumtrapz

def stack_windows(data, window_size, overlap=0, cell_name='cell'):
    '''
    Args:
        - data: 2-dimensional array (num_cycles, num_inputs)
        - window_size: number of cycles in each group
        - overlap: number of cycles of overlap between two consecutive windows
        - cell_name: name of the cell(str)
        
    Returns: 
        - cell_data: array of (num of windows, num inputs in each window)
        - cell_index: list of indices for the dataframe, for this cell
    '''
    
    assert window_size > overlap

    # Create array with all cycles
    list_cycles = np.arange(data.shape[0])

    # Define the rows to take in each window
    ol_indices = [list_cycles[i:i+window_size] for i in range(0, len(list_cycles), window_size-overlap)]

    # Extract data for each window and stack horizontally first (cycles) and then vertically (windows)
    # We have to truncate to the last window of length window_size
    cell_data = np.vstack([np.hstack(data[idx, :]) for idx in ol_indices if len(idx) == window_size])

    # Generate indices for the dataframe (cell - first cycle - last cycle)
    cell_index = ['{}_{}_{}'.format(cell_name, idx[0], idx[-1]) for idx in ol_indices if len(idx) == window_size]

    return cell_data, cell_index

# def windowed_rul(lifespan, window_size, num_cycles):
    ''' Create array of remaining useful life values with respect to lifespan
    
    Args:
        - lifespan (int): reference lifespan
        - window_size (int): length of each group of cycles
        - num_cycles (int): number of cycles in the data
        
    Return:
        - list of integers - rul
    '''
    # return [lifespan - window_size * (group + 1) for group in range(num_cycles // window_size)]


def create_class_labels(bins, doubleknee=False, knee='P1'):
    ''' 
    Create strings of class labels, given numeric bins. It adds an extra class to consider
    the cycles between the knee and the knee onset
    '''
    
    if doubleknee:
        knee = 'P1'
    else:
        knee == knee
    
    labels = []
    labels.append('> {} to {}'.format(bins[0], knee))

    for i in range(len(bins)):
        if i < len(bins) - 1:
            labels.append('{} - {} to {}'.format(bins[i], bins[i + 1], knee))
    
    if doubleknee:
        labels.append('P1 to P2'.format(bins[-1]))
        knee = 'P2'
        
    labels.append('passed {}'.format(knee))

    return labels

def create_validation_folds(cell_labels, data_labels, folds=5):
    '''
    Creates an array val_fold where val_fold[i] indicates the test split that sample [i] belongs to
    
    Args:
        - cell_labels (list): list of unique cells in the data
        - data_labels (list): cells that each training example belongs to (shuffled and not unique)
        - folds (int): number of folds for cross validation
    '''
    
    val_fold = np.zeros(len(data_labels), dtype='int8')
    cells_cv = np.array_split(np.array(cell_labels), indices_or_sections=folds)

    for fold in range(folds):
        if fold > 0:
            val_fold[[elem in cells_cv[fold] for elem in data_labels]] = fold
            
    return val_fold


def tune_hyperparameter(model, param_dict, X, Y, cv=5, verbose=1, mode='grid', n_iter=10 ,n_jobs=-1):
    '''
    Hyperparameter tuning pipeline with cross validation
    
    Args:
        - model: estimator to be tuned
        - param_grid: dictionary of parameters
        - X: training data
        - Y: training outcome variable
        - cv: cross validation parameter, int or PredefinedSplit instance
        
    Returns:
        - dictionary with optimal hyperparameter values
    
    '''
    # define grid and tune
    if mode == 'grid':
        cvsearch = GridSearchCV(estimator=model, param_grid=param_dict, 
                                n_jobs=n_jobs, cv=cv, verbose=verbose)
        
    elif mode == 'random':
        cvsearch = RandomizedSearchCV(estimator=model, param_distributions=param_dict, 
                                      n_jobs=n_jobs, cv=cv, verbose=verbose, n_iter=n_iter)
    cvsearch_result = cvsearch.fit(X, Y)
    
    # summarize results
    if verbose >= 1:
        print("\nBest: %f using %s" % (cvsearch_result.best_score_, cvsearch_result.best_params_))
        print()
    means = cvsearch_result.cv_results_['mean_test_score']
    stds = cvsearch_result.cv_results_['std_test_score']
    params = cvsearch_result.cv_results_['params']
    
    if verbose >= 1:
        for mean, stdev, param in zip(means, stds, params):
            print("%f (%f) with: %r" % (mean, stdev, param))
        
    return cvsearch_result.best_params_ 

def interpolate_data(data_dict, vars_=['V', 'I', 'T', 'Q'], time_freq=4, verbose=False):

    
    cycles_imputed = 0
    cycles_removed = 0

    # Initialise dict
    interpld_data = dict()

    for cell, cell_values in data_dict.items():

        if verbose:
            print(cell)
        # Initialise cell dict
        interpld_data[cell] = dict()

        last_cycle_correct = None

        for cycle, cycle_values in cell_values['Cycles'].items():

            # Ignore entries with anomalies in time recording (e.g. 4000 min between two recordings)
            anomaly_idx = np.argmax(np.diff(cycle_values['Step_Time']) > 180)

            # If there is an anomaly in this cycle, use data from previous cycle
            if anomaly_idx != 0:

                # If no previous data that is correct available, skip this cycle
                if last_cycle_correct is None:
                    cycles_removed += 1
                    continue
                else:
                    cycle_values = cell_values['Cycles'][last_cycle_correct]
                cycles_imputed += 1

            else:
                last_cycle_correct = cycle

            # Initialise cycle dict
            interpld_data[cell][cycle] = dict()

            time = cycle_values['Test_Time']
            current = cycle_values['Current']
            voltage = cycle_values['Voltage']
            temperature = cycle_values['Auxiliary_01']
            charge = np.insert(cumtrapz(current, time), 0, 0)

            regular_time = np.arange(np.min(time), np.max(time), time_freq)

            if 'I' in vars_:
                f_i = interp1d(time, current)
                interpld_data[cell][cycle]['I'] = f_i(regular_time)  
            if 'V' in vars_:
                f_v = interp1d(time, voltage)
                interpld_data[cell][cycle]['V'] = f_v(regular_time)
            if 'T' in vars_:
                f_T = interp1d(time, temperature)
                interpld_data[cell][cycle]['T'] = f_T(regular_time)
            if 'Q' in vars_:
                f_Q = interp1d(time, charge)
                interpld_data[cell][cycle]['Q'] = f_Q(regular_time)                
            
    print('{} cycles imputed in the dataset'.format(cycles_imputed))
    print('{} cycles removed from the dataset'.format(cycles_removed))
    
    return interpld_data

def extend_data_to_max_length(data, mode='zeros'):

    new_data = data.copy()
    max_len = 0
    for k1, v1 in data.items():
        for k2, v2 in v1.items():
            if len(v2[list(v2.keys())[0]]) > max_len:
                max_len = len(v2[list(v2.keys())[0]])

    print('Max length is {}'.format(max_len))
    
    for cell in data.keys():
        for cycle in data[cell].keys():
            
            # Current number of time inputs for this cell and cycle
            curr_len = len(data[cell][cycle][list(v2.keys())[0]])
            
            # For each of the variables, populate array up to max length with last value
            if mode == 'zeros':
                mask_value = 0  
            elif mode == 'nan':
                mask_value = np.nan
            for var in data[cell][cycle].keys():

                if mode == 'last_value':
                    mask_value = data[cell][cycle][var][-1]
                new_data[cell][cycle][var] = np.append(
                    data[cell][cycle][var], 
                    np.repeat(mask_value, max_len - curr_len))

    return new_data

def extend_data_to_given_length(data, length, mode='zeros'):

    new_data = data.copy()
    max_len = length
    for k1, v1 in data.items():
        for k2, v2 in v1.items():
            if len(v2[list(v2.keys())[0]]) > max_len:
                max_len = len(v2[list(v2.keys())[0]])
                
    if max_len > length:
        print('Inputed data has length greater than requested, cannot extend data to requested length.')
    
    print('Max length is {}'.format(max_len))
    
    for cell in data.keys():
        for cycle in data[cell].keys():
            
            # Current number of time inputs for this cell and cycle
            curr_len = len(data[cell][cycle][list(v2.keys())[0]])
            
            # For each of the variables, populate array up to max length with last value
            if mode == 'zeros':
                mask_value = 0  
            elif mode == 'nan':
                mask_value = np.nan
            for var in data[cell][cycle].keys():

                if mode == 'last_value':
                    mask_value = data[cell][cycle][var][-1]
                new_data[cell][cycle][var] = np.append(
                    data[cell][cycle][var], 
                    np.repeat(mask_value, max_len - curr_len))

    return new_data

def dict_to_3d_array(data, window_size, overlap):
    cell_input = dict()
    var_data = dict()
    index_ = []
    update_index = True

    for var in data[list(data.keys())[0]]['3'].keys():
        print(var)
        for cell in data.keys():

            cell_data = np.vstack([data[cell][cycle][var].astype('float32') for cycle in data[cell].keys()]).astype('float32')

            # Stack data
            cell_input[cell], cell_index = stack_windows(cell_data, window_size, overlap, cell)

            if update_index:
                index_.append(cell_index)

        var_data[var] = np.vstack(list(cell_input.values()))
        update_index = False

    # Stack in a 3-dimensional array of size (n_samples, n_steps, n_features)
    X = np.dstack(list(var_data.values()))
    
    # Stack all indices
    index_ = np.hstack(index_)

    assert X.shape[0] == len(index_)

    return X, index_


def create_target_variable(window_size, data_dict, knee_series, bins, labels, overlap=0, second_series=None):
    # Initialise dataframe for output data
    Y = pd.DataFrame(columns=labels)

    # output_classes = []

    for cell, value in data_dict.items():
        # num_cycles = len(v1['cycle_dict'].keys())    
        # temp_index_ = ['{}_{}_{}'.format(cell, group*window_size, (group+1)*window_size) 
                  # for group in range(num_cycles // window_size)]

        list_cycles = np.arange(len(value['cycle_dict'].keys()))
        ol_indices = [list_cycles[i:i+window_size] for i in range(0, len(list_cycles), window_size-overlap)]

        # Generate indices for the dataframe (cell - first cycle - last cycle)
        cell_index = ['{}_{}_{}'.format(cell, idx[0], idx[-1]) for idx in ol_indices if len(idx) == window_size]
        last_cycles = [int(idx[-1]) for idx in ol_indices if len(idx) == window_size] 

        # Compute RUL for each window
        rul_k = [int(knee_series[cell]) - last_cycle for last_cycle in last_cycles]

        # Encode categorical variable
        cell_classes = np.digitize(rul_k, bins)

        if second_series is not None:
            rul_second = [int(second_series[cell]) - last_cycle for last_cycle in last_cycles]
            second_class = (np.array(rul_second) < 0)*1
            cell_classes += second_class

        cell_encoded = to_categorical(cell_classes, num_classes=len(labels), dtype='float32')

        # Append to output dataframe
        Y = Y.append(pd.DataFrame(cell_encoded, index=cell_index, columns=labels))

    return Y


def stratify_train_val_test_split(list_cells, bins, val_perc, test_perc, strat_vals, random_state=42):

    dummy_classes = np.digitize(strat_vals, bins=bins)    
    
    # Stratified split. first separate test...
    temp_train_cells, test_cells, temp_train_classes, _ = train_test_split(
        list_cells, 
        dummy_classes, 
        stratify=dummy_classes, 
        random_state=random_state,
        test_size=test_perc)

    # ...then get validation set from training set
    train_cells, val_cells, _, _ = train_test_split(
        temp_train_cells, 
        temp_train_classes, 
        stratify=temp_train_classes, 
        random_state=random_state,
        test_size=val_perc/(1-test_perc))
    
    return train_cells, val_cells, test_cells

def standard_scaler_3d(x_train, x_val, x_test, scaler=False):
    # set scaler = True if we want to return the scaler
    
    sc = RobustScaler()

    _, num_steps, num_features = x_train.shape
    
    temp = x_train.reshape(-1, num_features)
    temp_sc = sc.fit_transform(temp)
    x_train_sc = temp_sc.reshape(-1, num_steps, num_features)

    temp = x_val.reshape(-1, num_features)
    temp_sc = sc.transform(temp)
    x_val_sc = temp_sc.reshape(-1, num_steps, num_features)

    temp = x_test.reshape(-1, num_features)
    temp_sc = sc.transform(temp)
    x_test_sc = temp_sc.reshape(-1, num_steps, num_features)
    
    if scaler:
        return x_train_sc, x_val_sc, x_test_sc, sc
    else:
        return x_train_sc, x_val_sc, x_test_sc

def windows_to_new_dimension(array, window_size):
    array_4d = array.reshape(
        array.shape[0], 
        window_size, 
        array.shape[1] // window_size, 
        array.shape[2])
    
    return array_4d

def reshape_same_length(data, new_res):

    """ 
    data is numpy array? 
    
    """
    
    new_data = np.zeros((data.shape[0], new_res, data.shape[2]))
    for var in range(data.shape[2]):

        for sample in range(data.shape[0]):

            vector = data[sample, :, var]
            filtered = vector[~np.isnan(vector)]

            time = np.arange(len(filtered))
            f = interp1d(time, filtered)

            new_time = np.linspace(0, max(time), new_res)

            new_data[sample, :, var] = f(new_time)
            
            
    return new_data
