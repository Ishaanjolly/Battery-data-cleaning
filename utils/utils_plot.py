from matplotlib import cm
import numpy as np
import matplotlib.pyplot as plt
from decimal import Decimal
import seaborn as sns


def plot_train_test_split(Y_cont, Y_bin, title=None, fig=None, ax=None):
    
    order = np.argsort(Y_cont)
    Y_sorted = Y_cont[order]
    Y_bin_sorted = Y_bin[order]

    if fig is None:
        fig, ax = plt.subplots(figsize=(16,5))

    ax.scatter(np.arange(len(Y_sorted)), Y_sorted, c=Y_bin_sorted, 
                edgecolor='grey', s=100, alpha=0.8, cmap='YlGnBu_r')
    ax.grid(alpha=0.3)
    ax.set_xlabel('Index', fontsize=14)
    # ax.set_ylabel('Log cycle life', fontsize=14)
    if title is not None:
        ax.set_title(title, fontsize=16)

    return fig, ax


def create_color_dict(labels, values, cmap='RdBu', maxv=None, minv=None):
    '''
    Function to create a dictionary of colors for each cell

    Args:
    ====
    - labels: list of strings with cell ids
    - values: values for the color scale
    - map:    matplotlib color map

    Returns:
    =======
    dictionary with a cmap value for each cell
    '''
    # Create array based on values of cycle life
    values = np.array(values)
    if maxv is None:
        maxv = np.max(values)
    if minv is None:
        minv = np.min(values)

    cmap = cm.get_cmap(cmap)
    colors = cmap((values - minv) / (maxv - minv))

    # Create dictionary with colors for each cell based on cycle_life
    color_dict = dict(zip(list(labels), colors))

    return color_dict


def plot_univariate(x, y, x_name, y_name, c=None, odd=None, cells=None,
                    figsize=(6,6), ax=None, title=None, 
                    alpha=1, cmap='RdBu', s=70):
    ''' 
    Function to plot a scatter plot of one predictor vs the outcome variable,
    colour coded by the cycle life, and annotating odd cells
    
    Args:
    ===
    - x:        array with x axis values
    - y:        array with y axis values
    - x_name:   str column name of predictor
    - y_name:   str column name of outcome variable
    - c:        array with values for the color scale
    - odd:      array with cell id for odd cells, empty otherwise
    - figsize:  figure size
    - ax:       ax object
    - fig:      fig object
    - title:    graph title
    - alpha:    transparency parameters
    - cmap:     color map
    
    Returns:
    =======
    axis object
    '''
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
   
    if c is None:
        ax.scatter(x, y, c='b', cmap=cmap, s=s, alpha=alpha)
    else:
        ax.scatter(x, y, c=c, cmap=cmap, s=s, alpha=alpha)

    if title is not None:
        ax.set_title(title)
    else:
        ax.set_xlabel(x_name)
        ax.set_ylabel(y_name)

    # Annotate the cells that may have been excluded from analysis
    if odd is not None:
        for i, v in enumerate(odd):
            if v == 1:
                ax.annotate(cells[i], (x[i], y[i]))

    ax.grid(alpha=0.5)

    return ax


def heatmap(data, parameters, cmap='RdBu', figsize=(9,9), 
    title=None, fig=None, ax=None, annot=True):
    '''
    Function to plot an annotated heatmap with a suitable format

    Args:
    ====
    - data:         numpy array with data for the heatmap
    - paramters:    dictionary with parameter names and values
    - cmap:         color map
    - figsize:      fig size
    - title:        str graph title
    - fig:          figure object
    - ax:           axis object

    Returns:
    =======
    figiure, axis objects
    '''
    if fig is None:
        fig, ax = plt.subplots(figsize=figsize)
    
    im = ax.imshow(data, cmap=cmap)

    par_names = list(parameters.keys())
    par_values = list(parameters.values())

    # # We want to show all ticks...
    ax.set_xticks(np.arange(len(par_values[1])))
    ax.set_yticks(np.arange(len(par_values[0])))
    
    # ... and label them with the respective list entries
    ax.set_xticklabels(['%.1e' % Decimal(val) for val in par_values[1]])
    ax.set_yticklabels(['%.1e' % Decimal(val) for val in par_values[0]])
    
    # Rotate the tick labels and set their alignment.
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
        rotation_mode="anchor")

    ax.set_xlabel(par_names[1])
    ax.set_ylabel(par_names[0])
    
    # Loop over data dimensions and create text annotations.
    if annot == True:
        for i in range(len(par_values[0])):
            for j in range(len(par_values[1])):
                text = ax.text(j, i, '%.2f' % Decimal(data[i, j]),
                               ha="center", va="center", color="w")
    
    if title is not None:
        ax.set_title(title)
        
    return fig, ax


def abline(slope, intercept, ax=None, fig=None, figsize=(6,6), 
           label='model'):
    '''
    Plot a line from slope and intercept

    Args:
    ====
    - slope:        float with slope of the line
    - intercept:    float with intercept of the line
    - ax:           axis object
    - fig:          figure object
    - figsize:      size of figure
    - label:        str for legend

    Returns:
    =======
    figure, axis objects
    '''
    if fig is None:
        fig, ax = plt.subplots(figsize=figsize)
    x_vals = np.array(ax.get_xlim())
    y_vals = intercept + slope * x_vals
    ax.plot(x_vals, y_vals, '--', label=label)
    
    return fig, ax


def plot_regression_line(xs, ys, slope, intercept, model, axis_names,
                         alpha=1, ax=None, fig=None, figsize=(6,6)):
    ''' 
    Plot relationship between a variable and log cycle life, 
    with fitted regression line

    Args:
    ====
    - xs:           list of 3 arrays with x values
    - ys:           list of 3 arrays with y values
    - slope:        float with slope of the line
    - intercept:    float with intercept of the line
    - model:        str for legend
    - axis_names:   list of 2 strings (x name, y name)
    - alpha:        transparency parameter
    - ax:           axis object
    - fig:          figure object
    - figsize:      size of figure

    Returns:
    =======
    figure, axis objects
    '''
    x_train = xs[0]
    x_test = xs[1]
    x_sec_test = xs[2]

    y_train = ys[0]
    y_test = ys[1]
    y_sec_test = ys[2]

    if ax is None:
        fig, ax = plt.subplots(figsize=(5,5))
        
    ax.scatter(x_train, y_train, c='b', label='train', alpha=alpha)
    ax.scatter(x_test, y_test, c='r', label='test', alpha=alpha)
    ax.scatter(x_sec_test, y_sec_test, c='g', label='secondary test', alpha=alpha)

    fig, ax = abline(slope, intercept, ax, fig, label=model)

    ax.set_xlabel(axis_names[0])
    ax.set_ylabel(axis_names[1])
    ax.legend()
    ax.grid()
    
    return ax, fig


def plot_true_vs_pred(true, pred, labels, cols, model, 
                      alpha=1, ax=None, fig=None, figsize=(6,6)):
    ''' 
    Plot relationship between a variable and log cycle life, 
    with fitted regression line
    
    Args:
    ====
    - true:     list of 3 arrays with true values
    - pred:     list of 3 arrays with predicted values
    - labels:   list of 3 strings with set names for legend
    - model:    str with name of the model
    - alpha:    transparency parameter
    - ax:axis   object
    - fig:      figure object
    - figsize:  size of figure

    Returns:
    =======
    - figure, axis objects
    '''
    
    if fig is None:
        fig, ax = plt.subplots(figsize=figsize)
        
    for i in range(len(true)):
        ax.scatter(np.exp(true[i]), np.exp(pred[i]), c=cols[i], label=labels[i], alpha=alpha)

    fig, ax = abline(1, 0, ax, fig, label=model)

    ax.set_xlabel('true cycle life')
    ax.set_ylabel('predicted cycle life')
    ax.axis('equal')
    ax.legend()
    ax.grid()
    
    return fig, ax


def plot_confusion_matrix(cm, classes=None, title='Confusion matrix', 
                          normalise=False):
    '''
    Plots a confusion matrix.
    
    Args:
    ====
    - cm: matrix with confusion matrix data
    - classes: list of strings
    - title: str with plot title
    '''
    if normalise:
        vmax = 1.
    else:
        vmax = np.sum(cm)

    if classes is not None:
        sns.heatmap(cm, xticklabels=classes, yticklabels=classes, vmin=0., 
                    vmax=vmax, annot=True)
    else:
        sns.heatmap(cm, vmin=0., vmax=vmax)
    plt.title(title)
    plt.ylabel('True label')


def autolabel(rects, ax):
    ''' 
    Automatic labelling for bar plots

    Usage:
    =====

    bar_plot = ax.bar(x, y, width, ...)
    autolabel(bar_plot)
    '''
    for rect in rects:
        h = rect.get_height()
        ax.text(rect.get_x()+rect.get_width()/2., 1.05*h, "{:4.2f}".format(h),
                ha='center', va='bottom')