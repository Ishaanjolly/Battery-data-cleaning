import numpy as np
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split, GridSearchCV, LeaveOneOut
from sklearn.metrics import mean_squared_error, median_absolute_error, log_loss, accuracy_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.manifold import TSNE
from sklearn.feature_selection import SelectFromModel, RFE
import xgboost as xgb
from sklearn.svm import SVR, SVC
from utils import utils_plot, utils_aux
import random
import matplotlib.pyplot as plt
import itertools
from datetime import datetime
from sklearn.model_selection import KFold


def continuous_to_categorical(x, labels=4, minx=None, maxx=None):
    '''
    Take continuous array and convert it to a categorical array of bins

    Args:
    ====
    - x:        1D array
    - labels:   number of bins

    Returns:
    =======
    Array with categorical values

    '''

    if minx is None:
        minx = min(x)
    if maxx is None:
        maxx = max(x)

    bins = np.linspace(minx, maxx + 1e-7, labels + 1)

    bins[0] = min(x) - 1e-4
    bins[-1] = max(x) + 1e-4

    x_binned = np.digitize(x, bins) - 1
    
    return x_binned


def create_matrices(df, predictors, target, exc_ind=None):
    ''' 
    Create matrices of predictors (x) and target variable (y)

    Args:
    ====
    - df:       pandas dataframe with all the data
    - predicts: list of str to select predictor columns
    - target:   str, name of column with outcome variable
    - exc_ind:  str, name of column with outlier indicator

    Returns:
    =======
    x, y: numpy array with predictors values and outcome variable
    '''
    if exc_ind is not None:
        df_clean = df[df[exc_ind] == 0]
    x = df_clean[predictors]
    y = df_clean[target]
    
    return x, y


def fit_elastic_net(alpha, l1_ratio, x_train, y_train, x_test, y_test, 
                    max_iter=1000):
    
    '''
    Fit elastic net model given hyperparameters
    and obtain optimal parameters and score
    
    Args:
    ====
    - alpha:    regularisation parameter
    - l1_ratio: relative contribution of lasso (vs ridge)
    - x_train:  predictors in train set
    - y_train:  outcome in train set
    - x_test:   predictors in test set
    - y_test:   outcome in test set   
    - max_iter: max iterations if convergence not found
    
    Returns:
    =======
    - elNet:        elastic net model
    - coef:         predictor weights
    - intercept:    intercept
    - r2_score:     R^2 on test set
    '''
    # Fit model
    elNet = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=max_iter)
    elNet.fit(x_train, y_train)

    # Get linear regression weights
    coef = elNet.coef_
    intercept = elNet.intercept_
    
    r2_score = elNet.score(x_test, y_test)
    
    return elNet, coef, intercept, r2_score


def mean_percentage_error(true, pred):
    ''' 
    Calculate average percentage error 
    
    Args:
    ====
    - true: array of true values
    - pred: array of predicted values

    Returns:
    =======
    - float R^2 score
    '''
    ape = np.mean(np.abs(true - pred) / true)
    
    return ape


def calculate_regression_scores(true, pred, metric):
    
    scores = []
    if metric == 'rmse':
        for i in range(len(true)):
            this_mse = mean_squared_error(np.exp(true[i]), np.exp(pred[i]))
            scores.append(np.sqrt(this_mse))

    elif metric == 'mpe':
        for i in range(len(true)):
            this_mpe = mean_percentage_error(np.exp(true[i]), np.exp(pred[i]))
            scores.append(this_mpe)

    elif metric == 'mae':
        for i in range(len(true)):
            this_mae = median_absolute_error(np.exp(true[i]), np.exp(pred[i]))
            scores.append(this_mae)
    
    return scores


def split_xy(x, y):
    '''
    Split predictor and outcome matrices in 2 balanced halves, 
    based on outcome variable values

    Args:
    ====
    - x: matrix of predictor values
    - y: array of outcome variable

    Returns:
    =======
    x1, x2, y1, y2: two groups of predictor and outcome matrices
    '''
    
    # Sort both arrays by values of y
    order = np.argsort(y)
    x_sorted = x[order]
    y_sorted = y[order]
    
    # Split arrays in 2 halves
    split_ix = len(x) // 2
    x1, y1 = x_sorted[:split_ix, :], y_sorted[:split_ix]
    x2, y2 = x_sorted[split_ix:, :], y_sorted[split_ix:]
    
    return x1, x2, y1, y2



def create_balanced_folds(x, y, folds, random_state=42):
    '''
    Create balanced folds based on values of y

    Args:
    ====
    - x: matrix of predictor values
    - y: array of outcome variable
    - folds: int, number of folds

    Returns:
    =======
    dictionaries with train/test x predictor/outcome matrices
    for each fold
    '''
    # Split x and y into 2 groups, based on values of y
    x1, x2, y1, y2 = split_xy(x, y)

    # Initialise train, test dictionaries for each group
    x1_train, x1_test, y1_train, y1_test = [{} for i in range(4)]
    x2_train, x2_test, y2_train, y2_test = [{} for i in range(4)]

    # Initialise K-Fold
    kf = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    kf.get_n_splits(x1)

    # Create kfold splits
    k = 0
    for train_index, test_index in kf.split(x1):    
        x1_train[k], x1_test[k] = x1[train_index], x1[test_index]
        y1_train[k], y1_test[k] = y1[train_index], y1[test_index]
        k += 1

    # Re-initialise K-Fold
    kf = KFold(n_splits=folds, shuffle=True, random_state=random_state) 
    kf.get_n_splits(x2) 

    # Create kfold splits
    k = 0
    for train_index, test_index in kf.split(x2):    
        x2_train[k], x2_test[k] = x2[train_index], x2[test_index]
        y2_train[k], y2_test[k] = y2[train_index], y2[test_index]
        k += 1

    x_train_kf, x_test_kf, y_train_kf, y_test_kf = [{} for i in range(4)]

    # Append both splits for each fold
    for k in range(folds):
        x_train_kf[k] = np.append(x1_train[k], x2_train[k], axis=0)
        y_train_kf[k] = np.append(y1_train[k], y2_train[k], axis=0)

        x_test_kf[k] = np.append(x1_test[k], x2_test[k], axis=0)    
        y_test_kf[k] = np.append(y1_test[k], y2_test[k], axis=0)
    
    return x_train_kf, y_train_kf, x_test_kf, y_test_kf


def balanced_cells_split(dict_, test_perc=0.3, random_seed=42,
                         verbose=0):
    '''
    Create two balanced sets of cells based on cycle life
    
    Args:
    ====
    - dict: dictionary with cell names as keys and cyclelife as values
    - test_perc: percentage reserved for testing
    
    Returns:
    =======
    (cells_train, cells_test): tuple with ids of cells in each set
    '''
    
    random.seed(random_seed)
    
    cycle_lives = list(dict_.values())
    cell_names = list(dict_.keys())
    
    order = np.argsort(cycle_lives)
    cells_sorted = np.array(cell_names)[order]
    
    split_ix = len(cell_names) // 2
    cells_low = cells_sorted[:split_ix]
    cells_high = cells_sorted[split_ix:]
    
    cells_train = []
    cells_test = []
    
    for group in [cells_low, cells_high]:
        
        test_samples = int(len(group) * test_perc)
        train_samples = len(group) - test_samples
        
        this_train = random.sample(list(group), train_samples)
        this_test = [s for s in list(group) if s not in this_train]
        np.random.shuffle(this_test)

        cells_train.extend(this_train)
        cells_test.extend(this_test)

    if verbose > 0:
        print("* {} cells for training".format(len(cells_train)))
        print("* {} cells for testing".format(len(cells_test)))

        train_cl = [dict_[cell] for cell in cells_train]
        test_cl = [dict_[cell] for cell in cells_test]

        if verbose > 1:
            plt.figure(figsize=(5,3))
            plt.plot(train_cl, 'bo', alpha=0.5, label='train')
            plt.plot(test_cl, 'ro', alpha=0.5, label='test')
            plt.xlabel('index')
            plt.ylabel('cycle life')
            plt.legend()
            plt.grid(alpha=0.5)
            plt.show()
        
    return cells_train, cells_test


def stratify_train_test_split(df, features, target, test_perc, 
                              strat_var=None, bins=None, random_state=None):

    # Create matrices X, Y of predictors and outcome
    assert (strat_var is None) ^ (bins is None)

    X = df[features].values
    Y = df[target].values

    if strat_var is None:
        Y_strat = continuous_to_categorical(Y, bins)
    else:
        Y_strat = df[strat_var]

    # Create train and test sets
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, 
                                                        test_size=test_perc, 
                                                        stratify=Y_strat,
                                                        random_state=random_state)
    return X_train, X_test, Y_train, Y_test


def optimise_evaluate_pipeline(df, features, test_perc, target, num_folds, model,
                               parameters, random_state=None, cont_to_cat=True,
                               scaling=False, verbose=1, bins=4, n_est_gs=200, pca=False,
                               n_est_tr=5000, max_iter=1e7, tol=0.001, pca_comp=10, model_name=None):
    
    X_train, X_test, Y_train, Y_test = stratify_train_test_split(
        df, features, target, test_perc, bins=bins, random_state=random_state
        )

    if verbose > 0: 
        print("\n * X_train shape:", X_train.shape)
        print(" * X_test shape:", X_test.shape)

    # Create machine learning pipeline (preprocessing + algorithms)
    steps = []
    if scaling == 'standard':
        steps.append(('sc', StandardScaler()))
        
    elif scaling == 'robust':
        steps.append(('rsc', RobustScaler()))

    if pca:
        steps.append(('pca', PCA(n_components=pca_comp)))


    steps.append((model_name, model))

    pipeline = Pipeline(steps, verbose=verbose>2)

    # Create stratified folds (balancing labels associated with cycle life)
    Y_train_binned = continuous_to_categorical(Y_train, bins)
    
    skf = StratifiedKFold(n_splits=num_folds, random_state=random_state, shuffle=True)
    skf_iterator = skf.split(X_train, Y_train_binned)

    # Fit grid search - cross validation object
    param_grid = {model_name + '__' + k:v for k,v in parameters.items()}
    gscv = GridSearchCV(pipeline, 
                        param_grid=param_grid, 
                        cv=skf_iterator, 
                        iid=True,
                       ).fit(X_train, Y_train)
    
    if verbose  > 0:  
        print("\nBest hyperparameters:\n===========")
        for key, value in gscv.best_params_.items():
            if isinstance(value, str):
                print(" * {:20}: {:15}".format(key, value)) 
            elif isinstance(value, tuple):
                print(" * {:20}: {}".format(key, value)) 
            else:
                print(" * {:20}: {:15.8f}".format(key, value)) 

        print("\nBest score:\n===========")
        print(" * {:2.4f}".format(gscv.best_score_))
        
    # Plot heatmap if only 2 hyperparameters
    if verbose > 1 and len(parameters.keys()) == 2:
        heatmap_data = gscv.cv_results_['mean_test_score'].reshape(
            len(list(parameters.values())[0]),
            len(list(parameters.values())[1]))
        utils_plot.heatmap(heatmap_data, parameters, figsize=(6,6), annot=False)

    # Update pipeline with optimal hyperparameters
    best_params = {}
    for k1, v1 in gscv.best_params_.items():
        for k2 in parameters.keys():
            if k2 in k1:
                best_params[k2] = v1 
    pipeline.named_steps[model_name].set_params(**best_params)
    

    # Increase number of iterations for final training
    if model_name in ['rf', 'xgb']:
        pipeline.named_steps[model_name].set_params(n_estimators=n_est_tr)

    pipeline.fit(X_train, Y_train)   

    # Make predictions
    Y_train_pred = pipeline.predict(X_train)
    Y_test_pred = pipeline.predict(X_test)

    # Evaluate model
    scores = []
    Y_true = [Y_train, Y_test]
    Y_pred = [Y_train_pred, Y_test_pred]

    for metric in ['rmse', 'mae', 'mpe']:
        this_score = calculate_regression_scores(Y_true, Y_pred, metric)
        if verbose > 0:
            print('\n' + metric.upper() + '\n========')
            print('*  Train: {:7.4f}'.format(this_score[0]))
            print('*  Test: {:7.4f}'.format(this_score[1]))
        scores.extend(this_score)
        
    return scores, pipeline


def feature_preprocessing(X_train, Y_train, features=None, scale=False, reduce_features=False, 
                          pca=False, pca_ratio=None, verbose=1, reduce_thres=0.005, 
                          random_state=None, X_test=None, Y_test=None, sel_model=None):
    
    
    X_train_tr = X_train.copy()
    if X_test is not None:
        X_test_tr = X_test.copy()
    # print("       1st element {:4.2f}".format(X_train_tr[0,0]))

    if scale:
        sc = StandardScaler().fit(X_train_tr)
        
        X_train_tr = sc.transform(X_train_tr)
        if X_test is not None:
            X_test_tr = sc.transform(X_test_tr)
        
        if verbose > 1:
            print("* Data scaled to zero mean, unit variance")

    if reduce_features:
        if sel_model is None:
            if verbose > 1:
                print('* ExtraTreesClassifier selected for feature selection')
            estimator = ExtraTreesClassifier(random_state=random_state, 
                                             bootstrap=True, 
                                             n_estimators=300)

            sel_model = SelectFromModel(estimator, prefit=False, threshold=reduce_thres)

        # Feed the selection model
        sel_model.fit(X_train_tr, Y_train)

        try:
            if (features is not None) and (verbose > 2):
                print("\nImportant features selected")
                for feat in np.array(features)[sel_model.support_]:
                    print("  -- {}".format(feat))
        except:
            print("Model selector does not have a support feature")

        # Transform the data
        X_train_tr = sel_model.transform(X_train_tr)
        if X_test is not None:
            X_test_tr = sel_model.transform(X_test_tr)


    if pca:
        pca_model = PCA().fit(X_train_tr)
        
        X_train_tr = pca_model.transform(X_train_tr)
        if X_test is not None:
            X_test_tr = pca_model.transform(X_test_tr)

        cum_var = np.cumsum(pca_model.explained_variance_ratio_)
        opt_n_comp = np.argmax(cum_var > pca_ratio) + 1

        X_train_tr = X_train_tr[:, 0:opt_n_comp]
        if X_test is not None:
            X_test_tr = X_test_tr[:, 0:opt_n_comp]

        if verbose > 1:
            print("* Number PCA of components selected:", opt_n_comp) 

    if X_test is None:
        out = X_train_tr

    else:
        out = X_train_tr, X_test_tr
    
    return out 


def kfold_cross_validation(X, Y, kfolds, strat_var, model, verbose=1,
    early_stopping_rounds=None, eval_metric=None, random_state=None,
    class_weight=None, score1='logloss', score2='accuracy', apply_log=False):
    
    kfold_iter = StratifiedKFold(n_splits=kfolds, 
                                 random_state=random_state, 
                                 shuffle=True)
    k_metric1 = []
    k_metric2 = []

    k = 0
    if verbose > 2:
        fig, ax = plt.subplots(
            kfold_iter.n_splits, 
            figsize=(16, kfold_iter.n_splits*3), 
            sharey=True)

    for train_index, test_index in kfold_iter.split(X, strat_var):

        # print(test_index)
        # Fit algorithm
        if isinstance(model, xgb.XGBClassifier):

            # Only populate sample weights if class weights given
            if class_weight is not None:
                # Get the weight of each sample
                sample_weight = list(map(class_weight.get, Y[train_index]))
            else:
                sample_weight = None

            eval_set = [(X[train_index], Y[train_index]), 
                        (X[test_index], Y[test_index])]
            model.fit(
                X[train_index], Y[train_index], 
                eval_metric=eval_metric, 
                eval_set=eval_set, 
                verbose=verbose>3,
                early_stopping_rounds=early_stopping_rounds)
        else:
            model.fit(
                X[train_index], Y[train_index],
                )

        if apply_log:
            Y_test_pred = np.exp(model.predict(X[test_index]))
            Y_test_true = np.exp(Y[test_index])

            k_metric1.append(get_score(Y=Y_test_true, Y_pred=Y_test_pred, score=score1))
            k_metric2.append(get_score(Y=Y_test_true, Y_pred=Y_test_pred, score=score2))

        else:
            # Append this test loss (this fold)
            k_metric1.append(get_score(X=X[test_index], Y=Y[test_index], model=model, score=score1))
            k_metric2.append(get_score(X=X[test_index], Y=Y[test_index], model=model, score=score2))

        k += 1

    # Calculate mean over folds
    cv_metric1 = np.mean(k_metric1)
    cv_metric2 = np.mean(k_metric2)

    return cv_metric1, cv_metric2


def mc_kfold_validation(X, Y, val_perc, strat_var, kfolds, model, verbose=1,
    early_stopping_rounds=None, eval_metric=None, class_weight=None, 
    apply_log=False, score1='logloss', score2='accuracy'):
    
    k_metric1 = []
    k_metric2 = []

    # For each seed
    for k in range(kfolds):

        X_train, X_test, Y_train, Y_test = train_test_split(
            X, Y, test_size=val_perc, stratify=strat_var, random_state=k)

        # Fit algorithm
        if isinstance(model, xgb.XGBClassifier):

            # Only populate sample weights if class weights given
            if class_weight is not None:
                # Get the weight of each sample
                sample_weight = list(map(class_weight.get, Y_train))
            else:
                sample_weight = None

            # Create evaluation set
            eval_set = [(X_train, Y_train), 
                        (X_test, Y_test)]
            model.fit(
                X_train, Y_train, 
                eval_metric=eval_metric, 
                eval_set=eval_set, 
                verbose=verbose>3,
                sample_weight=sample_weight,
                early_stopping_rounds=early_stopping_rounds)
        else:
            model.fit(X_train, Y_train)

        if apply_log:
            Y_test_pred = np.exp(model.predict(X_test))
            Y_test_true = np.exp(Y_test)

            k_metric1.append(get_score(Y=Y_test_true, Y_pred=Y_test_pred, score=score1))
            k_metric2.append(get_score(Y=Y_test_true, Y_pred=Y_test_pred, score=score2))

        else:
            # Append this test loss (this fold)
            k_metric1.append(get_score(X=X_test, Y=Y_test, model=model, score=score1))
            k_metric2.append(get_score(X=X_test, Y=Y_test, model=model, score=score2))

    # Calculate mean over folds
    cv_metric1 = np.mean(k_metric1)
    cv_metric2 = np.mean(k_metric2)

    return cv_metric1, cv_metric2


def get_score(Y, score, model=None, X=None, Y_pred=None):

    if score == 'logloss':
        if Y_pred is None:
            assert (model is not None)
            Y_pred = model.predict_proba(X)
        out = log_loss(Y, Y_pred)

    elif score == 'accuracy':
        if Y_pred is None:
            assert (model is not None)
            Y_pred = model.predict(X)
        out = accuracy_score(Y, Y_pred)

    elif score == 'rmse':
        if Y_pred is None:
            assert (model is not None)
            Y_pred = model.predict(X)
        out = np.sqrt(mean_squared_error(Y, Y_pred))

    elif score == 'mae':
        if Y_pred is None:
            assert (model is not None)
            Y_pred = model.predict(X)
        out = mean_absolute_error(Y, Y_pred)

    return out

def get_std_score(Y_true, Y_pred, score):

    residuals = Y_true - Y_pred

    if score == 'rmse':
        out = np.sqrt(np.std(residuals**2))

    elif score == 'mae':
        out = np.std(np.abs(residuals))

    return out


def hold_out_validation(X, Y, model, val_perc, strat_var, 
                        random_state=None, verbose=1, early_stopping_rounds=None,
                        eval_metric=None, class_weight=None):
    
    # Create train and test sets
    train_x, val_x, train_y, val_y  = train_test_split(
        X, 
        Y, 
        test_size=val_perc, 
        stratify=strat_var,
        random_state=random_state)

    # Fit algorithm
    if isinstance(model, xgb.XGBClassifier):

                # If XGBoost and class weight was given 
        if isinstance(model, xgb.XGBClassifier) and (class_weight is not None):

            # Only populate sample weights if class weights given
            if class_weight is not None:
                # Get the weight of each sample
                sample_weight = list(map(class_weight.get, train_y))
            else:
                sample_weight = None

        model.fit(
            train_x, train_y, 
            eval_metric=eval_metric, 
            eval_set=[(train_x, train_y), (val_x, val_y)], 
            verbose=verbose>3,
            sample_weight=sample_weight,
            early_stopping_rounds=early_stopping_rounds)
    else:
        model.fit(train_x, train_y)

    # Append test loss
    metric1 = get_score(Y=val_y, X=val_x, model=model, score='logloss')
    metric2 = get_score(Y=val_y, X=val_x, model=model, score='accuracy')

    if verbose > 2:
        print('        + validation - test logloss', metric1)
        print('        + validation - test accuracy', metric2)

    return metric1, metric2


def loov(X, Y, model, random_state=None, verbose=1, class_weight=None):
    '''
    Perform leave one out validation
    '''
    
    # Initialise leave one out validation instance
    loo = LeaveOneOut()

    # Get number of splits
    splits = loo.get_n_splits(X)

    # Initialise array to store test results (one per split)
    Y_proba = np.zeros((splits, 3))

    s = 0
    # Iterate over train and test indeces
    for train_index, test_index in loo.split(X):

        if verbose > 2:
            print(' - loov split', s, Y[test_index])

        # If XGBoost and class weight was given 
        if isinstance(model, xgb.XGBClassifier) and (class_weight is not None):

            # Get the weight of each sample
            sample_weight = list(map(class_weight.get, Y[train_index]))
            # Fit the model using sample weights
            model.fit(X[train_index], Y[train_index], sample_weight=sample_weight)
        else:
            # Fit algorithm
            model.fit(X[train_index], Y[train_index])

        # Make predictions for test set
        Y_proba[s, :] = model.predict_proba(X[test_index])

        s += 1
    
    # Class predicted
    Y_pred = np.argmax(Y_proba, axis=1)

    # Append this test loss (this fold)
    v_logloss = log_loss(Y, Y_proba)
    v_accuracy = accuracy_score(Y, Y_pred)

    return v_logloss, v_accuracy


def evaluate_validation_with_strategy(X, Y, model, validation_strategy,
    kfolds=None, strat_var=None, early_stopping_rounds=None, eval_metric=None, 
    val_perc=None, verbose=0, random_state=None, class_weight=None):

    if validation_strategy == 'cross_validation':
        metric1, metric2 = kfold_cross_validation(
            X=X, 
            Y=Y, 
            model=model,
            kfolds=kfolds, 
            early_stopping_rounds=early_stopping_rounds,
            strat_var=strat_var,
            verbose=verbose,
            eval_metric=eval_metric,
            random_state=random_state
            )

    elif validation_strategy == 'hold_out_validation':
        metric1, metric2 = hold_out_validation(
            X=X, 
            Y=Y, 
            model=model,
            val_perc=val_perc, 
            class_weight=class_weight,
            early_stopping_rounds=early_stopping_rounds,
            strat_var=strat_var,
            random_state=random_state,
            verbose=verbose,
            eval_metric=eval_metric
            )

    elif validation_strategy == 'loov':
        metric1, metric2 = loov(
            X=X, 
            Y=Y, 
            model=model,
            random_state=random_state,
            class_weight=class_weight,
            verbose=this_verbose,
            )

    elif validation_strategy == 'mc_kfold_validation':
        metric1, metric2 = mc_kfold_validation(
            X=X, 
            Y=Y,
            model=model,
            val_perc=val_perc,
            strat_var=strat_var, 
            kfolds=kfolds, 
            verbose=verbose,
            class_weight=class_weight,
            early_stopping_rounds=early_stopping_rounds, 
            eval_metric=eval_metric
            )

    return metric1, metric2


def optimise_hyperparameters_gs_cv(X_train, Y_train, model, parameters, search_strategy, 
    kfolds=None, scale=False, pca=False, pca_ratio=None, balance_classes=False, bins=None, 
    verbose=1, random_state=None, cont_var=None, reduce_features=False, reduce_thres=0.005, 
    features=None, n_par_combinations=None, sel_model=None,
    validation_strategy='cross_validation', val_perc=None, early_stopping_rounds=None, eval_metric_xgb=None):
    
    # Apply selected feature preprocessing steps
    X_train_tr = feature_preprocessing(
        X_train, 
        Y_train, 
        scale=scale, 
        reduce_features=reduce_features, 
        features=features,
        pca=pca, 
        pca_ratio=pca_ratio, 
        verbose=verbose, 
        reduce_thres=reduce_thres, 
        sel_model=sel_model,
        random_state=random_state)         

    # Balance classes in the optimisation
    if balance_classes:
        classes = np.unique(Y_train)
        weights = len(Y_train) / (len(classes) * np.bincount(Y_train))
        class_weight = dict(zip(classes, weights))
        model.set_params(**{'class_weight': class_weight})
    else:
        class_weight = None

    # Create stratified folds (balancing labels associated with cycle life)
    if cont_var is not None:
        Y_train_binned = continuous_to_categorical(cont_var, bins)
    else:
        Y_train_binned = Y_train

    # All possible combinatios of par values
    search_results = {}
    search_results['metric1'] = []
    search_results['metric2'] = []

    # Create list of all combinations
    all_combis = hyperparameter_generator(
        param_dict=parameters, 
        strategy=search_strategy, 
        n_combinations=n_par_combinations)

    # Print all combinations generated
    if verbose > 3:
        for item in all_combis:
            print(item)

    # Variables to print progress
    if verbose > 1:
        interval = np.ceil(len(all_combis)/ 10)
    start = utils_aux.timer()

    # Apply CV on each combination
    for j, combi in enumerate(all_combis):

        # Print progress
        if (verbose > 1) and (verbose < 3):
            if j % interval == 0:
                print("  - {}/{} combinations tested ---".format(j, len(all_combis)),
                    utils_aux.timer(start))

        # Update model parameters
        this_par = dict(zip(list(parameters.keys()), combi))
        model.set_params(**this_par)

        if verbose > 2:
            print("\n  *   COMBI")
            print(combi)

        # Evaluate performance on validation set with selected strategy
        v_metric1, v_metric2 = evaluate_validation_with_strategy(
            X=X_train_tr, 
            Y=Y_train, 
            model=model, 
            validation_strategy=validation_strategy,
            kfolds=kfolds, 
            class_weight=class_weight,
            strat_var=Y_train_binned, 
            early_stopping_rounds=early_stopping_rounds, 
            eval_metric=eval_metric_xgb, 
            val_perc=val_perc, 
            verbose=verbose, 
            random_state=random_state)

        if verbose > 2:
            print("  *    cv test log loss", v_metric1)

        # Append average results over folds
        search_results['metric1'].append(v_metric1)
        search_results['metric2'].append(v_metric2)

    # Get best parameters and scores
    best_index = np.argmin(search_results['metric1'])
    best_metric1 = np.min(search_results['metric1'])

    metric2_best_metric1 = search_results['metric2'][best_index]

    best_combi = all_combis[best_index]
    best_parameters = dict(zip(list(parameters.keys()), best_combi))

    # Fit model with best parameters and CV validation
    model.set_params(**best_parameters)

    if verbose >= 1:
        print("\n* CV BEST PARAMETERS:")
        for key, value in best_parameters.items():
            if isinstance(value, str):
                print("      - {}: {}".format(key, value))
            else:
                if value <= 1e-3:
                    print("      - {}: {:4.8f}".format(key, value))
                else:
                    print("      - {}: {:4.3f}".format(key, value))

        print()
        print("* CV BEST LOG LOSS {:6.5f}".format(best_metric1))
        print("* CV ACCURACY {:6.3%}".format(metric2_best_metric1))

    return best_parameters, [best_metric1, metric2_best_metric1]


def fit_eval_classifier(X_train, Y_train, X_test, Y_test, model, random_state=None, 
                        scale=False, balance_classes=False, pca=False, sel_model=None,
                        reduce_features=False, reduce_thres=0.005, pca_ratio=0.999, 
                        verbose=1, features=None, early_stopping_rounds=None,
                        eval_metric_xgb=None):

    # Balance classes in the optimisation
    classes = np.unique(Y_train)
    num_classes = len(classes)
    if balance_classes:
        weights = len(Y_train) / (num_classes * np.bincount(Y_train))
        class_weight = dict(zip(classes, weights))


        if not(isinstance(model, xgb.XGBClassifier)):
            # XGBoost takes the class weights during training
            model.set_params(**{'class_weight': class_weight})

        if verbose > 1:
            print("* Classes weights given to estimator")

    X_train_tr, X_test_tr = feature_preprocessing(
        X_train, 
        Y_train, 
        X_test=X_test,
        Y_test=Y_test,
        scale=scale, 
        reduce_features=reduce_features, 
        features=features,
        pca=pca, 
        pca_ratio=pca_ratio, 
        sel_model=sel_model,
        verbose=verbose, 
        reduce_thres=reduce_thres, 
        random_state=random_state)        

    # Fit algorithm
    if isinstance(model, xgb.XGBClassifier):

        if balance_classes:
            sample_weight = list(map(class_weight.get, Y_train))
        else:
            sample_weight = None

        if early_stopping_rounds is not None:
            assert (eval_metric_xgb is not None)

            # Use a validation set to stop the training
            X_train_tr, X_val, Y_train, Y_val  = train_test_split(
                X_train_tr, 
                Y_train, 
                test_size=0.1, 
                stratify=Y_train,
                random_state=None)
            # eval_set = [(X_train_tr, Y_train), (X_val, Y_val)]
            eval_set = [(X_test_tr, Y_test), (X_val, Y_val)]
        else:
            eval_set = None

        model.fit(
            X_train_tr, Y_train,
            eval_set=eval_set,
            early_stopping_rounds=early_stopping_rounds,
            verbose=verbose>3,
            sample_weight=sample_weight,
            eval_metric=eval_metric_xgb)

        if (early_stopping_rounds is not None) and (verbose == 3):
            validation_results = model.evals_result()
            plt.plot(validation_results['validation_0'][eval_metric_xgb], label='Train')
            plt.plot(validation_results['validation_1'][eval_metric_xgb], label='Validation')
            plt.grid(alpha=0.3)
            plt.ylabel(eval_metric_xgb)
            plt.legend()
            plt.xlabel('epoch')
            plt.show()
    else:
        model.fit(X_train_tr, Y_train)

    Y_train_pred = model.predict_proba(X_train_tr)
    Y_test_pred = model.predict_proba(X_test_tr)

    train_metric1 = get_score(X=X_train_tr, Y=Y_train, model=model, score='logloss')
    train_metric2 = get_score(X=X_train_tr, Y=Y_train, model=model, score='accuracy')

    # Append this test loss and accuracy
    # We can only calculate log loss if there is more than one sample in the test set
    if Y_test_pred.shape[0] > 1:
        test_metric1 = get_score(X=X_test_tr, Y=Y_test, model=model, score='logloss')
        test_metric2 = get_score(X=X_test_tr, Y=Y_test, model=model, score='accuracy')

        if verbose >= 1:
            print()
            print(" * TRAIN LOG LOSS: {:6.5f}".format(train_metric1))
            print(" * TEST LOG LOSS: {:6.5f}".format(test_metric1))
            print()
            print(" * TRAIN ACCURACY: {:6.3%}".format(train_metric2))
            print(" * TEST ACCURACY: {:6.3%}".format(test_metric2))

    # Otherwise, return empty objects, we only want the predicted probabilities
    else:
        test_metric1 = None
        test_metric2 = None

    return train_metric1, test_metric1, train_metric2, test_metric2, model, Y_train_pred, Y_test_pred


def hyperparameter_generator(param_dict, strategy, n_combinations=None, random_state=None):
    '''
    Takes a dictionary with parameter ranges/distributions and returns a
    list of generated combinations

    Args:
    ====
    - param_dict: dictionary with parameter names as keys, ranges/distributions as values
                if strategy is 'grid', values will be lists, otherwhise, they must be distributions
                that take the 'rvs' method (like scipy.stats distributions)
    - strategy: strategy to use in the search, either 'grid' or 'random'
    - n_combinations: must be integer when strategy is 'random'
  
   
    assert (strategy == 'grid') ^ (n_combinations is not None), \
            "number of combinations must be given"
    
    assert strategy in ['grid', 'random'], \
            "strategy must be either grid or random"
            
    assert (n_combinations is None) or (isinstance(n_combinations, int)), \
            n_combinations must be an integer
            
    Returns:
    =======
    list of tupes, with generated combinations

    '''
    if len(param_dict.keys()) == 0:
        return [()]

    if strategy == 'grid':
        out = list(itertools.product(*param_dict.values()))
        
    else:
        # all_combis = []
        # for i in range(n_combinations):
        #     this_combi = tuple([distr.rvs(1)[0] for distr in param_dict.values()])
        #     all_combis.append(this_combi)


        all_combis = np.zeros((len(param_dict.values()), n_combinations))

        for i, distr in enumerate(param_dict.values()):
            all_combis[i, :] = distr.rvs(n_combinations, random_state=random_state)

        out = []
        for n in range(all_combis.shape[1]):
            out.append(tuple(all_combis[:, n]))
        
    return out
