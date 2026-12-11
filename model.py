"""
NumPy House Price Regression

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impute_nan_with_mean
def impute_nan_with_mean(X):
    """Replace every NaN in X with that column's nan-aware mean (all-NaN cols -> 0).

    Args:
        X: (N, F) array-like of floats, may contain NaN.

    Returns:
        (N, F) float ndarray with no NaNs.
    """
    # TODO: Replace every NaN with that column's nan-aware mean...

    X = np.array(X, dtype=float)
    means = np.nanmean(X, axis=0)
    means = np.where(np.isnan(means), 0.0, means)
    mask = np.isnan(X)
    return np.where(mask, means, X)

    pass

# Step 2 - compute_iqr_bounds
def compute_iqr_bounds(X, k=1.5):
    # TODO: Compute per-column lower/upper clip bounds using the IQR rule.

    q1 = np.percentile(X, 25, axis=0)
    q3 = np.percentile(X, 75, axis=0)

    iqr = q3 - q1

    lower = q1 - k * iqr 
    upper = q3 + k * iqr 

    return (lower, upper)


    pass

# Step 3 - clip_columns
def clip_columns(X, lower, upper):
    # TODO: Clip every entry of a feature matrix to per-column lower/upper bounds.

    X = np.array(X, dtype=float)

    return np.clip(X, lower, upper)
    pass

# Step 4 - make_ratio_feature
def make_ratio_feature(numerator, denominator, eps=1e-8):
    # TODO: Form a derived ratio feature from two 1-D arrays with safe division.
    return numerator / (denominator + eps)
    pass

# Step 5 - append_column
def append_column(X, col):
    # TODO: Horizontally append one 1-D feature column onto a design matrix.
    return np.column_stack([X, col])
    pass

# Step 6 - one_hot_encode
def one_hot_encode(labels):
    # TODO: Convert a 1-D array of categorical labels into a dense binary one-hot matrix.
    labels = np.asarray(labels)
    unique_labels = np.unique(labels)

    return (labels[:, None] == unique_labels[None, :]).astype(float)
    pass

# Step 7 - fit_standardizer
def fit_standardizer(X):
    # TODO: Compute per-column mean and std used to standardize features...
    
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)

    return (mean, np.where(std == 0, 1.0, std))
    
    pass

# Step 8 - apply_standardizer
def apply_standardizer(X, mean, std):
    # TODO: Return the scaled matrix (X - mean) / std via broadcasting.
    return (X - mean) / std
    pass

# Step 9 - add_bias_column
def add_bias_column(X):
    # TODO: Prepend a column of ones to a 2-D feature matrix X...
    
    N = X.shape[0]
    ones = np.ones((N, 1)) # np.ones(N)

    return np.hstack([ones, X]) # np.concatenate([ones, X], axis=1)
    
    pass

# Step 10 - make_shuffled_indices
def make_shuffled_indices(n_samples, seed):
    # TODO: Create a reproducibly shuffled permutation of row indices.
    
    rng = np.random.RandomState(seed)
    return rng.permutation(n_samples)
    
    pass

# Step 11 - partition_indices
def partition_indices(indices, train_ratio, val_ratio):
    # TODO: Split a shuffled index array into train, validation, and test index arrays.
    
    n = len(indices)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    

    train_idx = indices[0 : n_train]
    val_idx = indices[n_train: n_train + n_val]
    test_idx = indices[n_train + n_val:]

    return (train_idx, val_idx, test_idx)
    pass

# Step 12 - subset_xy
def subset_xy(X, y, indices):
    # TODO: Select the rows of X and y at the given indices.
    
    X_sub = X[indices]
    y_sub = y[indices]
    return (X_sub, y_sub)
    pass

# Step 13 - ols_fit
def ols_fit(X, y):
    # TODO: return the ordinary-least-squares weight vector for a linear model.
    
    A = X.T @ X 
    b = X.T @ y 

    return np.linalg.solve(A, b)
    pass

# Step 14 - ols_predict
def ols_predict(X, theta):
    # TODO: Predict continuous targets with a fitted linear model.
    
    y_hat = X @ theta

    return y_hat
    
    pass

# Step 15 - mean_absolute_error
def mean_absolute_error(y_true, y_pred):
    # TODO: return the mean absolute error between targets and predictions

    error_res = np.abs(y_pred - y_true)

    return float(np.mean(error_res))    
    pass

# Step 16 - root_mean_squared_error
def root_mean_squared_error(y_true, y_pred):
    """Compute root mean squared error between targets and predictions.

    Args:
        y_true (np.ndarray): Ground-truth targets, shape (N,).
        y_pred (np.ndarray): Predicted targets, shape (N,).

    Returns:
        float: RMSE value.
    """
    # TODO: return the root mean squared error as a Python float
    
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    sqr_error = np.square(y_true - y_pred)
    mean_of_error = np.mean(sqr_error)
    sqrt_error = np.sqrt(mean_of_error)

    return float(sqrt_error)
    
    pass

# Step 17 - r_squared
def r_squared(y_true, y_pred):
    # TODO: Compute R^2 = 1 - SS_res/SS_tot (return 0.0 if SS_tot is 0)...
    
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    
    ss_res = np.sum(np.square(y_true - y_pred))

    ss_tot = np.sum(np.square(y_true - y_true.mean()))

    if ss_tot == 0:
        return 0.0 
    else:
        return 1.0 - ss_res / ss_tot
    
    
    pass

# Step 18 - residual_summary
def residual_summary(y_true, y_pred):
    # TODO: Return a compact dict summarizing prediction residuals...
    
    r = y_true - y_pred
    mean = np.mean(r)
    std = np.std(r)
    median_abs = np.median(np.abs(r))

    return {"mean": float(mean), "std": float(std), "median_abs": float(median_abs)}
    
    
    pass

# Step 19 - prepare_cleaned_features
def prepare_cleaned_features(X, iqr_k=1.5):
    """Impute NaNs then IQR-clip columns to produce a clean numeric matrix.

    Args:
        X: (N, F) array-like of floats, may contain NaN.
        iqr_k: IQR multiplier passed to compute_iqr_bounds (default 1.5).

    Returns:
        (N, F) float ndarray with no NaNs, columns clipped to IQR bounds.
    """
    # TODO: Produce a clean numeric matrix via impute then IQR clip
    
    x_imp = impute_nan_with_mean(X)
    lower, upper = compute_iqr_bounds(x_imp, k=iqr_k)
    return clip_columns(x_imp, lower, upper)
    
    pass

# Step 20 - assemble_feature_matrix
import numpy as np


def assemble_feature_matrix(X_num, ratio_num_idx, ratio_den_idx, cat_labels=None):
    # TODO: build an extended feature matrix by appending a derived ratio...
    
    numerator = X_num[:, ratio_num_idx]
    denominator = X_num[:, ratio_den_idx]

    ratio = make_ratio_feature(numerator, denominator)
    X = append_column(X_num, ratio)

    if cat_labels is not None:
        X =  np.hstack([X, one_hot_encode(cat_labels)] ) 

    return X   
    pass

# Step 21 - make_train_val_test
def make_train_val_test(X, y, train_ratio, val_ratio, seed):
    # TODO: Shuffle and materialize train/validation/test matrices from X and y...
    
    n_samples = X.shape[0]

    # n_train = int(n_samples * train_ratio)
    # n_val = int(n_samples * val_ratio)

    shuffled = make_shuffled_indices(n_samples, seed)
    train_idx, val_idx, test_idx = partition_indices(shuffled, train_ratio, val_ratio)
    X_train, y_train = subset_xy(X, y, train_idx)
    X_val, y_val = subset_xy(X, y, val_idx)
    X_test, y_test = subset_xy(X, y, test_idx)

    return { 'X_train': X_train , 'y_train': y_train , 
            'X_val': X_val, 'y_val': y_val, 
            'X_test':X_test , 'y_test': y_test}
    
    
    pass

# Step 22 - standardize_and_add_bias
def standardize_and_add_bias(splits):
    # TODO: Fit standardizer on train, transform all splits, prepend bias...
    
    X_t = splits["X_train"]
    X_v = splits["X_val"]
    X_te = splits["X_test"]
    
    mean, std = fit_standardizer(X_t)
    
    scaled_mat_t = add_bias_column(apply_standardizer(X_t, mean, std))
    scaled_mat_v = add_bias_column(apply_standardizer(X_v, mean, std))
    scaled_mat_te = add_bias_column(apply_standardizer(X_te, mean, std))

    std_splits = {
        "X_train": scaled_mat_t, "y_train": splits["y_train"],
        "X_val": scaled_mat_v, "y_val": splits["y_val"],
        "X_test": scaled_mat_te, "y_test": splits["y_test"],
    }

    return std_splits, mean, std


    pass

# Step 23 - evaluate_predictions
def evaluate_predictions(y_true, y_pred):
    # TODO: Bundle MAE, RMSE, R^2, and residual summary into one metrics dict.
    
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r_squared(y_true, y_pred)
    res_summary  = residual_summary(y_true, y_pred)

    return {"mae": mae, "rmse": rmse,
    "r2": r2, "residual_summary": res_summary}
    
    
    pass

# Step 24 - house_price_pipeline
def ols_fit(X, y):
    theta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return theta


def house_price_pipeline(X, y, ratio_num_idx, ratio_den_idx, cat_labels=None, train_ratio=0.7, val_ratio=0.15, seed=42, iqr_k=1.5):
    # TODO: Run full clean->featurize->split->standardize->OLS->evaluate pipeline...
    
    X_clean = prepare_cleaned_features(X, iqr_k=iqr_k)
    X_feat = assemble_feature_matrix(X_clean, ratio_num_idx, ratio_den_idx, cat_labels=cat_labels)
    
    splits = make_train_val_test(X_feat, y, train_ratio, val_ratio, seed)

    std_splits, mean, std = standardize_and_add_bias(splits)

    theta = ols_fit(std_splits['X_train'], std_splits['y_train'])

    y_val_pred = ols_predict(std_splits["X_val"], theta)
    y_test_pred = ols_predict(std_splits["X_test"], theta)
    
    val_metrics = evaluate_predictions(std_splits['y_val'], y_val_pred)
    test_metrics = evaluate_predictions(std_splits['y_test'], y_test_pred)


    return {"theta": theta,
             "y_test": std_splits['y_test'], "y_test_pred": y_test_pred,
             "test_metrics": test_metrics, "val_metrics": val_metrics }
    pass

