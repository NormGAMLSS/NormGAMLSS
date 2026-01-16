import rpy2.robjects as robjects
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr
import numpy as np
import pandas as pd
import logging
import sys
import shutil
import os
import pickle
from tqdm import tqdm

gamlss = importr('gamlss')
base = importr('base')
stats = importr('stats')
utils = importr('utils')
grdevices = importr('grDevices')

# Import from other modules (adjust path as needed)
from .gamlss_main import Gamlss

# Set R library path
os.environ["R_LIBS_USER"] = "/usr/local/lib/R/site-library"


# ============================================================================
# Helper Functions
# ============================================================================

def _filter_healthy_subjects(data, affected=None, affected_col_name='affected'):
    """
    Filter data to include only healthy subjects based on various affected status formats.
    
    Supports:
    - None or 'None' values (considered healthy)
    - Binary masking: 0 (healthy), 1 (affected)  
    - String matching: case-insensitive 'healthy' in string (but not 'not healthy')
    
    Parameters:
    - data (pandas.DataFrame): The data to filter
    - affected (array-like, optional): Array indicating affected status. If None, tries to find column in data.
    - affected_col_name (str): Name of the column to look for if affected is None (default is 'affected')
    
    Returns:
    - pandas.DataFrame: Filtered data containing only healthy subjects
    """
    # If no affected array provided, try to find it in the dataframe
    if affected is None:
        if affected_col_name in data.columns:
            print(f"No 'affected' array provided. Using '{affected_col_name}' column from data.")
            affected = data[affected_col_name].values
        else:
            print(f"Warning: No 'affected' array provided and no '{affected_col_name}' column found in data.")
            print("Assuming all subjects are healthy.")
            return data.copy()
    
    if len(affected) != len(data):
        raise ValueError(f"Length mismatch: 'affected' array length ({len(affected)}) must match data length ({len(data)})")
    
    # Convert to pandas Series for easier handling
    affected_series = pd.Series(affected, index=data.index)
    
    # Initialize healthy mask as all False
    healthy_mask = pd.Series(False, index=data.index)
    
    # Case 1: None or 'None' values are considered healthy
    none_mask = affected_series.isna() | (affected_series == 'None')
    
    # Case 2: Binary masking - 0 is healthy, 1 (or any non-zero) is affected
    # Check if the data is numeric and contains only 0s and 1s
    if pd.api.types.is_numeric_dtype(affected_series):
        unique_vals = affected_series.dropna().unique()
        # If binary (0 and 1), treat 0 as healthy
        if set(unique_vals).issubset({0, 1, 0.0, 1.0}):
            binary_mask = (affected_series == 0) | (affected_series == 0.0)
            healthy_mask = healthy_mask | binary_mask
    
    # Case 3: String matching - case-insensitive 'healthy' but not 'not healthy'
    if affected_series.dtype == object or pd.api.types.is_string_dtype(affected_series):
        string_mask = affected_series.notna()
        for idx in affected_series[string_mask].index:
            val = str(affected_series[idx]).lower().strip()
            # Check if 'healthy' is in the string but 'not' is not before 'healthy'
            if 'healthy' in val:
                # Find position of 'healthy'
                healthy_pos = val.find('healthy')
                # Check if 'not' appears before 'healthy'
                not_pos = val.find('not')
                # Only mark as healthy if 'not' doesn't appear before 'healthy'
                if not_pos == -1 or not_pos > healthy_pos:
                    healthy_mask[idx] = True
    
    # Combine all masks
    healthy_mask = healthy_mask | none_mask
    
    filtered_data = data[healthy_mask].copy()
    n_healthy = len(filtered_data)
    n_total = len(data)
    
    print(f"Using {n_healthy} healthy subjects out of {n_total} total subjects")
    
    if n_healthy == 0:
        raise ValueError("No healthy subjects found in the data after filtering")
    
    return filtered_data


def find_link(model_name, param):
    """Get link functions for each parameter."""
    return robjects.r[model_name].rx2(f'{param}.link')[0]


def create_offset_term(param, link, suffix="_pred"):
    """Create offset term based on link function."""
    param = param + suffix
    if link == "identity":
        return f"offset({param})"
    elif link == "log":
        return f"offset(log({param}))"
    elif link == "logit":
        return f"offset(log({param} / (1 - {param})))"
    elif link == "inverse":
        return f"offset(1 / {param})"
    elif link == "sqrt":
        return f"offset(sqrt({param}))"
    else:
        raise ValueError(f"Unsupported link function: {link}")


def apply_inverse_link(value, link):
    """Apply inverse link function."""
    if link == "identity":
        return value
    elif link == "log":
        return np.exp(value)
    elif link == "logit":
        return 1 / (1 + np.exp(-value))
    elif link == "inverse":
        return 1 / value
    elif link == "sqrt":
        return value ** 2
    else:
        raise ValueError(f"Unsupported link function: {link}")

    
def get_coef(model_name, param):
    """Get coefficient from model parameter."""
    return robjects.r[model_name].rx2(f'{param}.coefficients')[0]


def adjust_predictions(predictions, gam_refit_name):
    """
    Adjust predictions using a GAM refit model already loaded in R environment.
    
    Parameters:
    - predictions (pandas.DataFrame): DataFrame with original predictions
    - gam_refit_name (str): Name of the GAM refit model in R environment
    
    Returns:
    - pandas.DataFrame: Adjusted predictions
    
    Note: This function expects the model to already be loaded in R.
    For use with saved models, load them first using Gamlss.load_model()
    """
    adjusted_predictions = predictions.copy()
    available_params = robjects.r(f"{gam_refit_name}$parameters")
    param_names = list(available_params)

    for param in param_names:
        link = find_link(gam_refit_name, param)
        adjusted_predictions[f'{param}_pred'] += apply_inverse_link(
            get_coef(gam_refit_name, param), link
        )

    return adjusted_predictions


def calculate_z_score_transfer(adjusted_predictions, test_data, y_val, func_name):
    """
    Calculate Z-scores for the test data using adjusted predictions.

    Parameters:
    - adjusted_predictions (pandas.DataFrame): DataFrame with adjusted predictions
    - test_data (pandas.DataFrame): DataFrame with test data
    - y_val (str): Name of the target variable
    - func_name (str): Distribution type (e.g., 'SHASH')

    Returns:
    - numpy.ndarray: Z-scores for the test data
    """
    func_name = 'p' + func_name
    param_names = adjusted_predictions.columns
    
    test_data_name = "newdata"
    with localconverter(robjects.default_converter + pandas2ri.converter):
        r_test_data = robjects.conversion.py2rpy(test_data)
        robjects.globalenv[test_data_name] = r_test_data

        # Set parameters in R environment
        for param in param_names:
            param_pred = adjusted_predictions[param].values
            robjects.globalenv[f'{param}'] = robjects.FloatVector(param_pred)
        
        param_names_clean = [name.replace('_pred', '') for name in param_names]
        param_inputs = ", ".join([f"{param} = {param}_pred" for param in param_names_clean])

        r_code = f"""
        m_quantiles <- {func_name}({test_data_name}${y_val}, {param_inputs})
        
        # Bound quantiles to avoid infinite z-scores
        m_quantiles_bounded <- pmax(pmin(m_quantiles, 0.999999), 0.000001)
        
        z_scores <- qnorm(m_quantiles_bounded, mean = 0, sd = 1)
        z_scores
        """
        
        z_scores = robjects.r(r_code)

    # Clean up R environment
    robjects.r(f'rm({test_data_name})')
    for param in param_names:
        robjects.r(f'rm({param})')

    return np.array(z_scores)


# ============================================================================
# Main Site Transfer Function
# ============================================================================

def site_transfer(main_model_path, main_traindata, df2, new_site, selected_site, 
                  fraction, y_val, x_vals, iterations=100, save_folder=None,
                  affected=None, affected_col_name='affected'):
    """
    Perform site transfer for a single new site.
    
    Parameters:
    - main_model_path (str): Path to the main GAMLSS model
    - main_traindata (pandas.DataFrame): Training dataset for the main model
    - df2 (pandas.DataFrame): Test dataset
    - new_site (str): Name of the new site
    - selected_site (str): Name of the selected proxy site
    - fraction (float): Fraction of data to use for adjustment (0.0 to 1.0)
    - y_val (str): Name of the target variable
    - x_vals (list of str): List of predictor variable names
    - iterations (int): Number of iterations for the adjustment model (default=100)
    - save_folder (str, optional): Folder to save the adjustment model
    - affected (array-like, optional): Array indicating affected status. If None, uses affected_col_name column from df2.
    - affected_col_name (str): Name of the column to look for affected status if affected is None (default='affected')
    
    Returns:
    - predictions_df (pandas.DataFrame): Original predictions for the new site
    - adjusted_predictions (pandas.DataFrame): Adjusted predictions for the new site
    - z_scores (numpy.ndarray): Z-scores for adjusted predictions
    - train_set_index (list): Indices used for training adjustment model
    - gam_refit_model_path (str or None): Path to saved adjustment model
    """

    # Load the main model
    main_model = Gamlss.load_model(main_model_path)
    
    # Prepare data for the new site
    columns = x_vals + [y_val]
    site_data = df2[df2['site'] == new_site]
    
    # Filter for healthy subjects using the flexible function
    healthy_samples = _filter_healthy_subjects(site_data, affected=affected, affected_col_name=affected_col_name)
    
    # Sample from healthy subjects
    num_samples = int(len(healthy_samples) * fraction)
    site_sub_data = healthy_samples.sample(n=num_samples, random_state=42)
    train_set_index = list(site_sub_data.index)
    site_sub_data = site_sub_data.reset_index(drop=True)
    
    print(f"Site: {new_site}")
    print(f"  Total samples: {len(site_data)}")
    print(f"  Healthy samples: {len(healthy_samples)}")
    print(f"  Training samples for adjustment: {num_samples}")
    print()
    
    # Prepare data for prediction (using proxy site)
    site_data1 = site_data.copy()
    site_data1 = site_data1.loc[:, columns]
    site_data1['site'] = selected_site
    
    # Get original predictions from main model
    predictions_df = main_model.predict_all(site_data1, train_data=main_traindata)
    
    # Prepare subset data for adjustment model
    site_sub_data1 = site_sub_data.copy()
    site_sub_data1 = site_sub_data1.loc[:, columns]
    site_sub_data1['site'] = selected_site
    
    new_site_subpred = main_model.predict_all(site_sub_data1, train_data=main_traindata)
    
    # Get available parameters from main model
    available_params = robjects.r(f"{main_model.model_name}$parameters")
    param_names = list(available_params)

    # Set predictions as temporary variables in R
    for param in param_names:
        with localconverter(robjects.default_converter + pandas2ri.converter):
            r_data = robjects.conversion.py2rpy(new_site_subpred[f'{param}_pred'])
            robjects.globalenv[f'{param}_pred_temp'] = r_data
    
    # **CREATE UNIQUE MODEL NAME with site and sample count**
    fraction_pct = int(fraction * 100)  # Convert 0.2 → 20
    gam_refit_name = f'gam_refit_{new_site}_{fraction_pct}'
    print(f"Creating adjustment model: {gam_refit_name} (using {num_samples} samples)")

    # Generate R code for adjustment model
    r_code = f"""
    model <- gamlss(y ~ 1 + {create_offset_term('mu', find_link(main_model.model_name, param='mu'), suffix="_pred_temp")},
    """

    for param in param_names[1:]:  # Skip 'mu' as already included
        r_code += f"{param}.formula = ~ 1 + {create_offset_term(param, find_link(main_model.model_name, param=param), suffix='_pred_temp')},\n"

    r_code = r_code.rstrip('\n')

    # Add family and method
    family = robjects.r(f"{main_model.model_name}$family")[0]
    r_code += f"""
    family = {family}(),
    method = RS({iterations})
    )
    """

    # Fit the adjustment model
    gamlss_model_refit = Gamlss(gam_refit_name, x_vals, y_val)
    gamlss_model_refit.fit(r_code=r_code, data=site_sub_data1)
    
    # Clean up temporary variables
    for param in param_names:
        robjects.r(f'rm({param}_pred_temp)')
    
    # Apply adjustments (model is currently in R environment)
    adjusted_predictions = adjust_predictions(predictions_df, gam_refit_name)
    
    # Calculate z-scores
    z_scores = calculate_z_score_transfer(
        adjusted_predictions, site_data1, y_val, func_name=family
    )
    
    # **SAVE MODEL if save_folder provided**
    gam_refit_model_path = None
    if save_folder is not None:
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)
        gam_refit_model_path = os.path.join(save_folder, f'{gam_refit_name}.rds')
        gamlss_model_refit.save_model(gam_refit_model_path)
        print(f"✓ Adjustment model saved: {gam_refit_model_path}")
    
    # **CLEAN UP R object to free memory**
    del gamlss_model_refit  # Triggers __del__ which removes from R environment
    
    return predictions_df, adjusted_predictions, z_scores, train_set_index, gam_refit_model_path


# ============================================================================
# Multi-Site Transfer Function
# ============================================================================

def multisite_transfer(main_model_path, main_traindata, df2, new_sites, selected_sites, 
                       fractions, y_val, x_vals, iterations=100, save_folder=None, 
                       file_name=None, affected=None, affected_col_name='affected'):
    """
    Perform site transfer for multiple new sites and save adjustment models.
    
    Parameters:
    - main_model_path (str): Path to the main GAMLSS model
    - main_traindata (pandas.DataFrame): Training dataset for the main model
    - df2 (pandas.DataFrame): Test dataset
    - new_sites (list of str): List of new sites to transfer to
    - selected_sites (str or list of str): Single proxy site or list of proxy sites
    - fractions (float or list of float): Single fraction or list of fractions
    - y_val (str): Name of the target variable
    - x_vals (list of str): List of predictor variable names
    - iterations (int): Number of iterations for adjustment model (default=100)
    - save_folder (str, optional): Folder to save models and results
    - file_name (str, optional): File name to save results dictionary
    - affected (array-like, optional): Array indicating affected status for all of df2. If None, uses affected_col_name column from df2.
    - affected_col_name (str): Name of the column to look for affected status if affected is None (default='affected')
    
    Returns:
    - dict: Dictionary with results for each new site, including:
        - 'unadjusted_predictions': Original predictions
        - 'adjusted_predictions': Site-adjusted predictions
        - 'z_scores': Z-scores from adjusted predictions
        - 'train_set_index': Indices used for training
        - 'selected_site': Proxy site used
        - 'fraction': Fraction of data used
        - 'gam_refit_model_path': Path to saved adjustment model
    """
    
    # Ensure selected_sites and fractions are lists
    if isinstance(selected_sites, str):
        selected_sites = [selected_sites] * len(new_sites)
    if isinstance(fractions, (int, float)):
        fractions = [fractions] * len(new_sites)
    
    assert len(new_sites) == len(selected_sites) == len(fractions), \
        "Length mismatch: new_sites, selected_sites, and fractions must have same length"
    
    # **CREATE MODELS SUBFOLDER**
    models_folder = None
    if save_folder is not None:
        models_folder = os.path.join(save_folder, 'adjustment_models')
        if not os.path.exists(models_folder):
            os.makedirs(models_folder)
        print(f"=" * 70)
        print(f"Adjustment models will be saved to: {models_folder}")
        print(f"=" * 70)
        print()
    
    results = {}
    
    for new_site, selected_site, fraction in tqdm(
        zip(new_sites, selected_sites, fractions), 
        total=len(new_sites),
        desc="Processing sites"
    ):
        print(f"\n{'='*70}")
        print(f"Processing: {new_site} (proxy: {selected_site}, fraction: {fraction})")
        print(f"{'='*70}")
        
        predictions_df, adjusted_predictions, z_scores, train_set_index, model_path = site_transfer(
            main_model_path, main_traindata, df2, new_site, selected_site, 
            fraction, y_val, x_vals, iterations, save_folder=models_folder,
            affected=affected, affected_col_name=affected_col_name
        )
        
        results[new_site] = {
            "unadjusted_predictions": predictions_df,
            "adjusted_predictions": adjusted_predictions,
            "z_scores": z_scores,
            "train_set_index": train_set_index,
            "selected_site": selected_site,
            "fraction": fraction,
            "gam_refit_model_path": model_path
        }
    
    # Save results dictionary
    if save_folder is not None and file_name is not None:
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)
        
        file_path = os.path.join(save_folder, file_name)
        with open(file_path, 'wb') as f:
            pickle.dump(results, f)
        print(f"\n{'='*70}")
        print(f"✓ Results dictionary saved to: {file_path}")
        print(f"{'='*70}")
    
    return results


# ============================================================================
# Centiles Transfer Function (for plotting)
# ============================================================================

def centiles_transfer(main_model, gam_refit_path, test_data, train_data, 
                     centiles=[3, 10, 25, 50, 75, 90, 97], func_name='SHASH'):
    """
    Calculate centiles with site transfer adjustments by loading a saved model.
    
    This function is designed to work with plot_centiles() for visualization.
    
    Parameters:
    - main_model (Gamlss): The main GAMLSS model object
    - gam_refit_path (str): Path to the saved adjustment model (.rds file)
    - test_data (pandas.DataFrame): DataFrame with test data
    - train_data (pandas.DataFrame): DataFrame with training data
    - centiles (list): List of centiles to calculate (default=[3,10,25,50,75,90,97])
    - func_name (str): Distribution type (default='SHASH')
    
    Returns:
    - numpy.ndarray: Adjusted centile values with shape (n_samples, n_centiles)
    
    Raises:
    - ValueError: If y_val not in train_data
    - FileNotFoundError: If gam_refit_path doesn't exist
    """
    
    if main_model.y_val not in train_data.columns:
        raise ValueError(
            f"The column '{main_model.y_val}' is not present in the training data."
        )
    
    # Validate model path
    if not os.path.exists(gam_refit_path):
        raise FileNotFoundError(f"Adjustment model not found: {gam_refit_path}")
    
    func_name_q = 'q' + func_name
    
    # **LOAD THE ADJUSTMENT MODEL**
    gam_refit_model = Gamlss.load_model(gam_refit_path)
    gam_refit_name = gam_refit_model.model_name
    
    try:
        # Get unadjusted predictions from main model
        predictions = main_model.predict_all(test_data, train_data, transform=True)
        
        # Apply adjustments using loaded model (now in R environment)
        adjusted_predictions = adjust_predictions(predictions, gam_refit_name)
        
        param_names = adjusted_predictions.columns
        
        train_data_name = f"{main_model.model_name}_traindata"
        test_data_name = f"{main_model.model_name}_newdata"
        
        with localconverter(robjects.default_converter + pandas2ri.converter):
            r_train_data = robjects.conversion.py2rpy(train_data)
            r_test_data = robjects.conversion.py2rpy(test_data)
            robjects.globalenv[train_data_name] = r_train_data
            robjects.globalenv[test_data_name] = r_test_data
            
            # Set adjusted parameters in R environment
            for param in param_names:
                param_pred = adjusted_predictions[param].values
                robjects.globalenv[f'{param}'] = robjects.FloatVector(param_pred)
            
            param_names_clean = [name.replace('_pred', '') for name in param_names]
            param_inputs = ", ".join([f"{param} = {param}_pred" for param in param_names_clean])
            
            centiles_r = robjects.FloatVector([c/100 for c in centiles])
            robjects.globalenv['centiles'] = centiles_r
            
            r_code = f"""
            centile_values <- sapply(centiles, function(p) {{
                {func_name_q}(p, {param_inputs})
            }})
            centile_values
            """
            
            centile_values = np.array(robjects.r(r_code))
        
        # Clean up R environment
        robjects.r(f'rm({train_data_name})')
        robjects.r(f'rm({test_data_name})')
        for param in param_names:
            robjects.r(f'rm({param})')
        robjects.r('rm(centiles)')
        
    finally:
        # **CLEAN UP loaded model**
        del gam_refit_model  # Triggers __del__ which removes from R environment
    
    return centile_values


# ============================================================================
# Z-Score Transfer Function (for plotting)
# ============================================================================

def z_score_transfer(main_model, gam_refit_path, test_data, train_data, func_name='SHASH'):
    """
    Calculate z-scores with site transfer adjustments by loading a saved model.
    
    This function is designed to work with plot_z_scores() for visualization.
    
    Parameters:
    - main_model (Gamlss): The main GAMLSS model object
    - gam_refit_path (str): Path to the saved adjustment model (.rds file)
    - test_data (pandas.DataFrame): DataFrame with test data
    - train_data (pandas.DataFrame): DataFrame with training data
    - func_name (str): Distribution type (default='SHASH')
    
    Returns:
    - numpy.ndarray: Z-scores with transfer adjustments
    
    Raises:
    - FileNotFoundError: If gam_refit_path doesn't exist
    """
    
    # Validate model path
    if not os.path.exists(gam_refit_path):
        raise FileNotFoundError(f"Adjustment model not found: {gam_refit_path}")
    
    # **LOAD THE ADJUSTMENT MODEL**
    gam_refit_model = Gamlss.load_model(gam_refit_path)
    gam_refit_name = gam_refit_model.model_name
    
    try:
        # Get unadjusted predictions from main model
        predictions = main_model.predict_all(test_data, train_data, transform=True)
        
        # Apply adjustments using loaded model (now in R environment)
        adjusted_predictions = adjust_predictions(predictions, gam_refit_name)
        
        # Calculate z-scores using adjusted predictions
        z_scores = calculate_z_score_transfer(
            adjusted_predictions, 
            test_data, 
            main_model.y_val, 
            func_name
        )
        
    finally:
        # **CLEAN UP loaded model**
        del gam_refit_model  # Triggers __del__ which removes from R environment
    
    return z_scores


# ============================================================================
# Evaluation Helper Functions
# ============================================================================

def get_transfer_predictions(main_model, gam_refit_path, test_data, train_data, transform=True):
    """
    Get site-adjusted predictions only (for evaluate_ml).
    
    Parameters:
    - main_model (Gamlss): Main GAMLSS model
    - gam_refit_path (str): Path to adjustment model
    - test_data (pandas.DataFrame): Test data
    - train_data (pandas.DataFrame): Training data
    - transform (bool): Whether to apply transformations
    
    Returns:
    - pandas.DataFrame: Adjusted predictions
    """
    if not os.path.exists(gam_refit_path):
        raise FileNotFoundError(f"Adjustment model not found: {gam_refit_path}")
    
    # Load adjustment model
    gam_refit_model = Gamlss.load_model(gam_refit_path)
    gam_refit_name = gam_refit_model.model_name
    
    try:
        # Get base predictions from main model
        predictions = main_model.predict_all(test_data, train_data, transform=transform)
        
        # Apply site-specific adjustments
        adjusted_predictions = adjust_predictions(predictions, gam_refit_name)
        
        return adjusted_predictions
    finally:
        # Clean up
        del gam_refit_model
        
def get_transfer_predictions_and_zscores(main_model, gam_refit_path, test_data, 
                                         train_data, func_name='SHASH', transform=True):
    """
    Get site-adjusted predictions AND z-scores (for evaluate).
    
    Parameters:
    - main_model (Gamlss): Main GAMLSS model
    - gam_refit_path (str): Path to adjustment model
    - test_data (pandas.DataFrame): Test data
    - train_data (pandas.DataFrame): Training data
    - func_name (str): Distribution type (for z-scores)
    - transform (bool): Whether to apply transformations
    
    Returns:
    - tuple: (adjusted_predictions DataFrame, z_scores array)
    """
    if not os.path.exists(gam_refit_path):
        raise FileNotFoundError(f"Adjustment model not found: {gam_refit_path}")
    
    # Load adjustment model
    gam_refit_model = Gamlss.load_model(gam_refit_path)
    gam_refit_name = gam_refit_model.model_name
    
    try:
        # Get base predictions from main model
        predictions = main_model.predict_all(test_data, train_data, transform=transform)
        
        # Apply site-specific adjustments
        adjusted_predictions = adjust_predictions(predictions, gam_refit_name)
        
        # Calculate z-scores from adjusted predictions
        z_scores = calculate_z_score_transfer(
            adjusted_predictions, 
            test_data, 
            main_model.y_val, 
            func_name
        )
        
        return adjusted_predictions, z_scores
    finally:
        # Clean up
        del gam_refit_model








# def plot_z_scores_site(z_scores, test_data, affected=None):
#     """
#     Plot z-scores against age with centile lines.

#     Parameters:
#     - z_scores (numpy.ndarray): Array of z-scores
#     - test_data (pandas.DataFrame): DataFrame with test data
#     - affected (array-like, optional): Array indicating affected status

#     Returns:
#     - None (displays plot)
#     """
#     import matplotlib.pyplot as plt
#     from scipy.stats import norm

#     s = 20
#     edgecolors = 'skyblue'

#     age = test_data.loc[:, 'age'].values

#     plt.figure(figsize=(10, 6))
#     plt.scatter(age, z_scores, color='blue', s=s, facecolors='none', 
#                 edgecolors=edgecolors, label='Z-scores')

#     # Add centile lines
#     centiles = [2.5, 50, 97.5]
#     colors = ['red', 'green', 'red']
#     labels = ['2.5th Percentile', '50th Percentile', '97.5th Percentile']
#     for centile, color, label in zip(centiles, colors, labels):
#         centile_value = norm.ppf(centile / 100)
#         plt.axhline(centile_value, color=color, linestyle='--', label=label)

#     # Identify outliers
#     outlier_indices = np.where((z_scores > 1.96) | (z_scores < -1.96))[0]
#     plt.scatter(age[outlier_indices], z_scores[outlier_indices], 
#                 color='red', marker='x', s=s, label='Outliers')

#     # Plot affected individuals if provided
#     if affected is not None:
#         unique_labels = affected.unique()
#         color_map = plt.cm.get_cmap('tab10', len(unique_labels))
#         for i, label in enumerate(unique_labels):
#             if label != 'None':
#                 label_indices = np.where(affected == label)[0]
#                 color = color_map(i)
#                 plt.scatter(age[label_indices], z_scores[label_indices], 
#                            color=color, marker='o', s=50, label=label, alpha=0.5)

#     plt.xlabel('Age')
#     plt.ylabel('Z-score')
#     plt.title('Z-scores vs. Age (Transfer Adjusted)')
#     plt.legend(bbox_to_anchor=(1, 1))
#     plt.grid(True)
#     plt.tight_layout()
#     plt.show()
