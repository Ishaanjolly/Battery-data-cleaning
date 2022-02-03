import h5py
import numpy as np
from matplotlib import cm
from scipy.interpolate import interp1d
from scipy.signal import medfilt
import scipy
import matplotlib.pyplot as plt
import pandas as pd
import tsfresh.feature_extraction.feature_calculators as fc



def impute_mean_neighbours(x, max_shift=5):
    ''' Impute missing values in a curve with mean of previous and next value
    
    Args:
    =====
    - x: vector with missing values

    '''

    shift = 1
    x_impute = x.copy()
    # Increase window progressively until no more nans or window too big
    while shift < max_shift:

        if np.isnan(x).sum() > 0:
            x_impute = np.where(np.isnan(x_impute), 
                (np.roll(x, -shift, axis=1) + np.roll(x_impute, shift, axis=1))/2., 
                 x_impute)

            shift += 1
        else:
            break
    
    return x_impute


def load_data(filename, batch_num, num_cycles=None):
    ''' 
    Load matlab data for one batch into a dictionary
    
    Args: 
    ====
    - filename:     string with the path of the data file
    - batch_number: index of this batch
    - num_cycles:   number of cycles to be loaded
    
    Returns:
    =======
    dictionary with data for each cell in the batch
    '''
    f = h5py.File(filename, 'r')
    batch = f['batch']

    # Number of cells in this batch
    num_cells = batch['summary'].shape[0]

    # Initialise batch dictionary
    batch_dict = {}

    summary_feats = ["IR", "QCharge", "QDischarge", "Tavg", "Tmin", 
                     "Tmax", "chargetime", "cycle"]
    cycle_feats = ["I", "Qc", "Qd", "Qdlin", "T", "Tdlin", "V", "discharge_dQdV", "t"]

    for i in range(num_cells):

        # Determine how many cycles will be loaded
        if num_cycles is None:
            loaded_cycles = f[batch['cycles'][i,0]]['I'].shape[0]
        else:
            loaded_cycles = min(num_cycles, f[batch['cycles'][i,0]]['I'].shape[0])

        if i % 5 == 0:
            print("* {} cells loaded ({} cycles)".format(i, loaded_cycles))

        # Initialise dictionary for this cell
        cell_dict = {}

        # 1) Cycle life    
        if batch_num != 3:
            cell_dict["cycle_life"] = f[batch["cycle_life"][i,0]][()]
        else:
            # There seems to be an offset for batch 3
            cell_dict["cycle_life"] = f[batch["cycle_life"][i,0]][()] + 1

        # 2) Policy
        cell_dict["charge_policy"] = f[batch["policy_readable"][i,0]][()].tobytes()[::2].decode()

        # 3) Summary features
        cell_dict["summary"] = {}
        for feat in summary_feats:
            cell_dict["summary"][feat] = np.hstack(f[batch['summary'][i,0]][feat][0,:].tolist())

        # 4) Detail cycle data
        # (VERY SLOW STEP)
        cell_dict["cycle_dict"] = {}

        for j in range(loaded_cycles):
            cell_dict["cycle_dict"][str(j+1)] = {}
            for feat in cycle_feats:
                cell_dict["cycle_dict"][str(j+1)][feat] = np.hstack( (f[f[batch['cycles'][i,0]][feat][j,0]][()]))


        # Add to the batch dictionary
        batch_dict['b{}c{}'.format(batch_num, i)] = cell_dict

    return batch_dict


def filter_qd_curve(v, qd, thresV=3.5, epsV=1e-2, additional_field=None):
    ''' 
    Function that takes the data dictionary containing cycle data
    and returns the first and last indices of the data that measures 
    the discharge process, namely, from Qd > ~0 until V ~ 2 again
        
    Args: 
    ====
    - v:    voltage array
    - qd:   discharge curve
    - epsQ: tolerance for values of Q close to 0
    - epsV: tolerance for values of V close to 2

    Returns:
    =======
    filtered arrays of voltage and discharge energy
    '''    
    # If there was a measurement error (eg cell b1c18, cycle 49)
    if np.max(v) > 4.5:
        v = v[:np.argmax(v > 4.5)]

    first_filter = len(v) - np.argmax(v[::-1] < 2.5)
    v_trunc = v[:first_filter]
    qd_trunc = qd[:first_filter]

    lenv = len(v_trunc)
    a = np.zeros(lenv)
    a[np.argwhere(v_trunc > thresV)] = 1
    grad = np.gradient(a)
    
    end = lenv - np.argmin(grad[::-1])
    start = lenv - np.argmax(grad[::-1])
    
    first_ix = np.argmax(v_trunc[start:end]) + start
    last_ix = np.argmax(v[first_ix:] < 2 + epsV) + first_ix + 1

    filtered_v = v[first_ix:last_ix]
    filtered_qd = qd[first_ix:last_ix]

    if additional_field is not None:
        filtered_other = additional_field[first_ix:last_ix]
        return filtered_v, filtered_qd, filtered_other
    else:
        return filtered_v, filtered_qd


# Lambda function to check if an array is sorted
is_sorted = lambda a: np.all(a[:-1] <= a[1:])


def interpolate_qd_curve(v, qd, v_points=None, minv=None, maxv=None, vnew=None):
    ''' 
    Interpolate values of the discharge curve given the voltage
    
    Args:
    ====   
    - v:        voltage array
    - qd:       discharge array
    - v_points: number of points in the new voltage array
    - minv:     first value of the new voltage array
    - maxv:     last value of the new voltage array
    - vnew:     x values for interpolation
    
    Returns:
    =======
    (vnew, qdnew) new values for voltage and discharge curve
    '''
    # Only one value given
    assert (vnew is not None) ^ (v_points is not None)
    
    # Sort values of Qd by values of voltage
    order = np.argsort(v)
    v_sorted = v[order]
    qd_sorted = qd[order]
    assert is_sorted(v_sorted)

    # Create interpolation function
    f = interp1d(v_sorted, qd_sorted)
    
    # Calculate new voltage values
    if vnew is None:
        vnew = np.linspace(minv, maxv, num=v_points, endpoint=True)
    qdnew = f(vnew)
    
    return vnew, qdnew


def calculate_delta_qd(data_dict, cell, c1, c2, evenly_sp_v=True):
    ''' 
    Function to calculate the curve delta Q between 2 given cycles
    
    Args:
    ====
    - data_dict:   dictionary containing all the data
    - cell:        str of cell id
    - c1:          str of first cycle id (reference for voltage)
    - c2:          str of second cycle id (interpolated)
    - maxV:        criteria for selecting the starting point in filtering
    - evenly_sp_v: True is we want to interpolate using an evenly spaced
                   array of v values
    
    Returns:
    =======
    - vnew: new array of voltage
    - delta_qd: difference between the two discharge curves
    '''
    
    v1 = data_dict[cell]['cycle_dict'][c1]['V']
    qd1 = data_dict[cell]['cycle_dict'][c1]['Qd']
    
    v2 = data_dict[cell]['cycle_dict'][c2]['V']
    qd2 = data_dict[cell]['cycle_dict'][c2]['Qd']
    
    # Select discharge data only
    v1_filter, qd1_filter = filter_qd_curve(v1, qd1)
    v2_filter, qd2_filter = filter_qd_curve(v2, qd2)

    # Clean outliers
    v1_clean, qd1_clean, _ = remove_out(v1_filter, qd1_filter, 
        cell=cell, plot_graphs=False)   
    v2_clean, qd2_clean, _ = remove_out(v2_filter, qd2_filter, 
        cell=cell, plot_graphs=False) 

    # Fix the new voltage values to those of the c1
    vnew = np.sort(v1_clean)

    # Ensure we don't use values in the interpolation that are out of range (extrapolation)
    minv = max(min(v1_clean), min(v2_clean))
    maxv = min(max(v1_clean), max(v2_clean))

    if evenly_sp_v:
        vnew, qd1_new = interpolate_qd_curve(
            v1_clean, qd1_clean, v_points=500, minv=minv, maxv=maxv)
        vnew, qd2_new = interpolate_qd_curve(
            v2_clean, qd2_clean, v_points=500, minv=minv, maxv=maxv)

    else:
        in_range_ix = (v1_clean > minv) & (v1_clean < maxv)
        vnew = v1_clean[in_range_ix]
        qd1_new = qd1_clean[in_range_ix]

        # Interpolate the Qd values of cycle c2 based on voltage values of c1
        _, qd2_new = interpolate_qd_curve(v2_clean, qd2_clean, vnew=vnew)
    
    # Calculate difference
    delta_qd = qd2_new - qd1_new
    
    return vnew, delta_qd


def clean_qd_curves(v, qd, maxV=False, minv=None, maxv=None, 
                       sav_par=15):
    '''
    Preprocess discharge curve data, performing filtering, interpolation
    and smoothing

    REPLACED WITH PREPROCESS_QD_CURVES

    Args:
    ====
    - v:        array of voltage values (x)
    - qd:       array of discharge values (y)
    - maxV:     criteria for selecting the starting point in filtering
    - minv:     lowest value used in interpolation
    - maxv:     highest value used in interpolation
    - sav_par:  savitsky golay parameter

    Returns:
    =======
    - v_lin, qd_smooth: arrays of clean voltage and discharge values
    '''
    # Select discharge data only
    v_filter, qd_filter = filter_qd_curve(v, qd, maxV=maxV)

    # Clean outliers
    v_clean, qd_clean = remove_out(v_filter, qd_filter)

    if minv is None:
        # Ensure we don't use values in the interpolation that are 
        # out of range (extrapolation)
        minv = min(v_clean)
        maxv = max(v_clean)

    v_lin, qd_lin = interpolate_qd_curve(
        v_clean, qd_clean, v_points=500, minv=minv, maxv=maxv)

    qd_smooth = scipy.signal.savgol_filter(qd_lin, sav_par, 2)

    return v_lin, qd_smooth


def movingaverage (values, window):
    weights = np.repeat(1.0, window)/window
    sma = np.convolve(values, weights, 'valid')
    sma = np.concatenate((sma, [sma[-1]]*(window-1)))
    return sma


def preprocess_qd_curves(v, q, kernel_par=15, sg_par=25, n=1000,
                         minv=2.01, maxv=3.6, plot_progress=False,
                         cid_ce_thres=5, **kwargs):

    '''
    Apply preprocessing steps to voltage-discharge curves

    Args:
    ====
    - v:                voltage curve
    - qd:               discharge curve
    - kernel_par:       parameter for median filter
    - sg_par:           smoothing parameter for savitzky-golay filter
    - n:                number of voltage points in linear interpolation
    - minv:             lowest value for linear interpolation
    - maxv:             highest value for linear interpolation
    - plot_progress:    boolean, true if plot of progress is needed
    - **kwargs:         additional arguments for plotting

    Returns:
    =======
    (v_smooth, qd_smooth) tuple of preprocessed arrays of length n

    '''
    # Select discharage portion of the curve
    v_filter, qd_filter = filter_qd_curve(v, q)
    
    # Apply linear interpolation on evenly spaced values of voltage
    v_lint, qd_lint = interpolate_qd_curve(v_filter, qd_filter, n, 
        minv=minv, maxv=maxv)

    # If outliers in the data, remove this pair
    curve_complex = fc.cid_ce(movingaverage(qd_lint, 5) - qd_lint, True)
    if curve_complex > cid_ce_thres:
        print('complexity of moving average - curve: {:3.2f}'.format(curve_complex))
        v_smooth = None
        qd_smooth = None

    else:
        # Proceed to smooth the curves
        qd_smooth = scipy.signal.savgol_filter(qd_lint, sg_par, 2)
        v_smooth = scipy.signal.savgol_filter(v_lint, sg_par, 2)

    if plot_progress and v_smooth is None:

        options = {
            "figsize": (9, 9),
            "alpha": [0.5, 0.5, 0.5, 1],
            "alpha_grid": 0.3,
            "linewidth": [1.0] * 4,
            "xlim": [3, 3.15],
            "ylim": [0.3, 0.8],
            "title": "Some cell, some cycle"}

        options.update(kwargs)

        v_labels =  ['filtered', 'linear_int']
        v_arrays = [v_filter, v_lint]
        qd_arrays = [qd_filter, qd_lint]
        cols = ['k', 'b']

        plt.figure(figsize=options['figsize'])

        for i in range(2):
            plt.plot(v_arrays[i], qd_arrays[i], cols[i], 
                     linewidth=options['linewidth'][i], 
                     alpha=options['alpha'][i], 
                     label=v_labels[i]) 

        plt.xlim(options['xlim'])
        plt.ylim(options['ylim'])
        plt.grid(alpha=options['alpha_grid'])
        plt.legend(loc='best')
        plt.title(options['title'])
        plt.xlabel('V')
        plt.ylabel('Qd')
        plt.show()

    return v_smooth, qd_smooth



def remove_out(v, qd, mult=7, thres=0.005, cell='cell', extremeVal = 10, 
               plot_graphs=False, percentile=False):
    ''' Function to remove outliers from a curve based on the second 
    gradient

    REPLACED WITH MEDIAN FILTER FROM SCIPY
    
    Args:
    ====
    - v:            curve with potential outliers
    - qd:           second curve that needs to be cleaned
    - mult:         multiplies the IQR to define outlier threshold
    - cell:         str, cell name
    - plot_graphs:  boolean, plot graphs of every cell with outliers
        
    Returns:
    =======
    - Curves without outliers 
    '''
    # Calculate second gradient and IQR
    first_ix = np.argmax(v < 3.17)
    last_ix = np.argmax(v < 3.0)

    # second_dev = np.abs(np.gradient(np.gradient(v[first_ix:last_ix])))
    # second_dev = np.abs(np.gradient(v[first_ix:last_ix]))
    second_dev = np.abs(np.diff(v[first_ix:last_ix]))
    second_dev = np.insert(second_dev, -1, 0, axis=0)

    iqr = scipy.stats.iqr(np.abs(second_dev))
    
    # Indices of outliers
    # out_ix = np.argwhere(second_dev > mult * iqr) + first_ix
    if percentile:

        diff = np.abs(np.diff(v))
        perc= pd.Series(diff).rolling(window = 50, center = False).quantile(.05)
        perc[np.isnan(perc.values)] = perc[np.argmax(~np.isnan(perc.values))]

        out_ix = np.argwhere(diff > perc)
    else:
        out_ix = np.argwhere(second_dev > thres) + first_ix + 1

    # print(out_ix)
    # print(first_ix)
    # print(last_ix)
        out_ix = out_ix[(out_ix > first_ix) & (out_ix < last_ix)]

    # print(out_ix)

    # Don't consider outliers in the extremes of the curve
    # extremeIx = len(v) // extremeVal
    # out_ix = out_ix[(out_ix > extremeIx) & (out_ix < 9 * extremeIx)]

    # Eliminate outliers from arrays
    removed_out_v = np.delete(v, out_ix)
    removed_out_qd = np.delete(qd, out_ix)
        
    if (len(out_ix) > 0 and plot_graphs):
        # Plot before, after and second derivative with threshold
        fig, ax = plt.subplots(1, 3, figsize=(16,5))

        ax[0].plot(qd, v, 'bo', alpha=0.1)
        ax[0].plot(qd, v, 'k-', alpha=1)
        ax[0].set_title("V")
        ax[0].set_ylim([3, 3.2])

        ax[1].plot(qd[first_ix:last_ix], second_dev,'bo-', alpha=0.1)
        ax[1].axhline(y=iqr * mult, color='r', linestyle='-')
        ax[1].axhline(y=thres, color='k', linestyle='-')
        ax[1].set_title('Outliers cell {}'.format(cell))

        ax[2].plot(removed_out_qd, removed_out_v, 'bo', alpha=0.1)
        ax[2].plot(removed_out_qd, removed_out_v, 'k-')
        ax[2].set_title("Clean V")
        ax[2].set_ylim([3, 3.2])

        plt.show()
        print("outliers", len(out_ix))
    
    return removed_out_v, removed_out_qd, len(out_ix)


def percentile_filt(x, pth, mult=5):

    pth_val = np.percentile(x, pth) 

    if pth > 50:
        outliers = np.argwhere(x > pth_val * mult)
        x_clean = x.copy()
    else:
        outliers = np.argwhere(x < pth_val / mult)
        x_clean = x.copy()
    
    if len(outliers) > 0:
        for o in outliers:
            if o == 0:
                x_clean[o] = x[1]
            if o == len(x) - 1:
                x_clean[o] = x[-2]
            else:
                x_clean[o] = (x_clean[o-1] + x_clean[o+1]) / 2    

    return x_clean, len(outliers)



def zero_runs(x, min_length=None):
    ''' 
    Compute ranges of consecutive zeros in an arange
    '''
    # Create an array that is 1 where a is 0, and pad each end with an extra 0.
    iszero = np.concatenate(([0], np.equal(x, 0).view(np.int8), [0]))
    absdiff = np.abs(np.diff(iszero))
    
    # Runs start and end where absdiff is 1.
    ranges = np.where(absdiff == 1)[0].reshape(-1, 2)
    
    if min_length is not None:
        ranges = np.array([r for r in ranges if r[1] - r[0] > min_length])
    
    return ranges


def get_step_chars(x, grad_tol=0.05, var_tol=1e-3, mean_tol=0.1, min_length=25):
    
    '''
    Get heights, durations and start indices of steps in a staircase function
    '''
    gradient = np.gradient(x)
    step_bool = 1*(np.abs(gradient) > grad_tol)

    # Step positions
    ranges = zero_runs(1*step_bool, min_length)
    
    x_heights = []
    x_lengths = []
    x_pos = []
    for r in ranges:
        x_mean = x[r[0]:r[1]].mean()
        x_var = x[r[0]:r[1]].var()

        if (x_mean > mean_tol) and (x_var < var_tol):
            x_heights.append(x_mean)
            x_lengths.append(r[1] - r[0])
            x_pos.append(r[0])
            
    return x_heights, x_lengths, x_pos