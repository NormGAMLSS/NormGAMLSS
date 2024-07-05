import rpy2.robjects as robjects
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr
import numpy as np
import pandas as pd
import logging
import sys
import logging
import shutil
import os
import numpy as np
import pandas as pd
import pickle
from gamlass_main import compare_models
import multiprocessing as mp

gamlss = importr('gamlss')
base = importr('base')
stats = importr('stats')
utils = importr('utils')
grdevices = importr('grDevices')

def keep_logs(log_folder, file_name, save_log=True):
    # Configure logging to output to both the Jupyter notebook and a log file
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)  # Set to DEBUG to capture all log levels

    # Clear any existing handlers (useful if running this cell multiple times)
    logger.handlers = []

    # Create handlers
    stream_handler = logging.StreamHandler(sys.stdout)

    # Create a formatter and set it for the stream handler
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    stream_handler.setFormatter(formatter)

    # Add the stream handler to the logger
    logger.addHandler(stream_handler)

    if save_log:
        log_file = os.path.join(log_folder, file_name)
        # Check if the path exists
        if os.path.exists(log_file):
            if os.path.isfile(log_file):
                os.remove(log_file)  # Remove the file if it exists
            elif os.path.isdir(log_file):
                shutil.rmtree(log_file)  # Remove the directory and its contents if it exists
            else:
                raise ValueError(f"The path {log_file} exists and is not a file or directory.")

        # Create the necessary directories for the log file
        os.makedirs(os.path.dirname(log_file), exist_ok=True)

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)

        # Add the file handler to the logger
        logger.addHandler(file_handler)

def run_models(create_model_func, y_val, df_train, additional_features, base_formula, target_formula, 
               x_vals=['age', 'sex', 'site'], log_folder=None, save_log=False):
    """
    Run and compare GAMLSS models for a given outcome variable.

    Parameters:
    - y_val (str): The name of the outcome variable.
    - df_train (pandas.DataFrame): The training dataset.
    - additional_features (str or list): Additional feature(s) to include in the target model.
    - base_formula (dict): Formula specifications for the base model.
    - target_formula (dict): Formula specifications for the target model.
    - x_vals (list): List of predictor variables (default is ['age', 'sex', 'site']).
    - log_folder (str): Folder path for saving logs.
    - file_name (str): Name of the log file.
    - save_log (bool): Whether to save logs or not.

    Returns:
    - dict: A dictionary containing the results, including:
        - 'y_val': The outcome variable name.
        - 'results_df': DataFrame with model comparison results.
        - 'summary': Summary of the model comparison.
    """
    
    # Set up logging
    file_name = "model_test_run.log"
    keep_logs(log_folder, file_name, save_log)
    logging.info(f"Running models for y_val: {y_val}")

    # Ensure additional_features is a list
    if isinstance(additional_features, str):
        additional_features = [additional_features]

    # Add additional features to x_vals and create a subset of the training data
    x_vals = x_vals + additional_features
    columns = x_vals.copy()
    columns.extend([y_val])
    df_subset = df_train.loc[:, columns]

    # Add additional features to R global environment
    for i, feature_name in enumerate(additional_features):
        robjects.globalenv[str(feature_name)] = feature_name

    # Create base model function
    model_base_func = create_model_func(
        model_name=f'model_{y_val}_base',
        x_vals=x_vals,
        y_val=y_val,
        mu_formula=base_formula['mu_formula'],
        sigma_formula=base_formula['sigma_formula'],
        nu_formula=base_formula['nu_formula'],
        tau_formula=base_formula['tau_formula']
    )

    # Create target model function
    model_target_func = create_model_func(
        model_name=f'model_{y_val}_target',
        x_vals=x_vals,
        y_val=y_val,
        mu_formula=target_formula['mu_formula'],
        sigma_formula=target_formula['sigma_formula'],
        nu_formula=target_formula['nu_formula'],
        tau_formula=target_formula['tau_formula']
    )

    # Compare the models
    results_df, summary = compare_models(model_base_func, model_target_func, data=df_subset)

    # Clean up: remove additional features from R environment
    for i, feature_name in enumerate(additional_features):
        robjects.r(f"rm({str(feature_name)})")

    logging.info(f"Finished models for y_val: {y_val}")

    # Return results
    return {
        'y_val': y_val,
        'results_df': results_df,
        'summary': summary
    }


def run_models_wrapper(args):
    y_val, df_train, additional_features, base_formula, target_formula, x_vals, log_folder, save_log, create_model_func, cache_dir, force_overwrite = args
    
    cache_file = os.path.join(cache_dir, f"{y_val}_result.pkl")
    
    if os.path.exists(cache_file) and not force_overwrite:
        logging.info(f"Loading cached result for {y_val}")
        with open(cache_file, 'rb') as f:
            return pickle.load(f)
    else:
        result = run_models(create_model_func, y_val, df_train, additional_features, base_formula, target_formula, 
                            x_vals, log_folder, save_log)
        
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache_file, 'wb') as f:
            pickle.dump(result, f)
        
        logging.info(f"Cached result for {y_val}")
        return result



def run_parallel_models(create_model_func, y_val_columns, df_train, additional_features, base_formula, target_formula, 
                        x_vals=['age', 'sex', 'site'], main_folder=None, save_log=True, 
                        num_cores=None, force_overwrite=False):
    """
    Run GAMLSS models in parallel for multiple outcome variables and compile results.

    Parameters:
    - y_val_columns (list): List of outcome variable names to model.
    - df_train (pd.DataFrame): Training dataset.
    - additional_features (str or list): Additional feature(s) for the target model.
    - base_formula (dict): Formula specifications for the base model.
    - target_formula (dict): Formula specifications for the target model.
    - x_vals (list): List of predictor variables (default: ['age', 'sex', 'site']).
    - log_folder (str): Folder path for saving logs.
    - file_name (str): Name of the log file.
    - save_log (bool): Whether to save logs.
    - num_cores (int): Number of CPU cores to use. If None, uses all available cores.
    - cache_dir (str): Directory to store cached results.
    - force_overwrite (bool): If True, overwrite existing cached results.

    Returns:
    - tuple: (comparison_df, summary_df)
        comparison_df (pd.DataFrame): Comparison of base and target models.
        summary_df (pd.DataFrame): Summary of best models and their differences.
    """
    # Creating log and cache directories if does not exist
    cache_dir = os.path.join(main_folder, 'model_cache')
    log_folder = os.path.join(main_folder, 'model_logs')

    if not os.path.exists(main_folder):
        os.makedirs(main_folder)
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
    if not os.path.exists(log_folder):
        os.makedirs(log_folder)

    if num_cores is None:
        num_cores = 4
        
    logging.info(f"Using {num_cores} cores for multiprocessing")

    # Check which y_vals are already processed
    processed_y_vals = [y_val for y_val in y_val_columns 
                        if os.path.exists(os.path.join(cache_dir, f"{y_val}_result.pkl")) and not force_overwrite]
    
    to_process_y_vals = [y_val for y_val in y_val_columns if y_val not in processed_y_vals]

    logging.info(f"Skipping {len(processed_y_vals)} already processed y_vals")
    logging.info(f"Processing {len(to_process_y_vals)} y_vals")

    with mp.Pool(processes=num_cores) as pool:
        args = [(y_val, df_train, additional_features, base_formula, target_formula, x_vals, log_folder, save_log, create_model_func, cache_dir, force_overwrite) for y_val in to_process_y_vals]
        new_results = pool.map(run_models_wrapper, args)

    # Load cached results
    cached_results = []
    for y_val in processed_y_vals:
        with open(os.path.join(cache_dir, f"{y_val}_result.pkl"), 'rb') as f:
            cached_results.append(pickle.load(f))

    results = cached_results + new_results

    comparison_results = []
    summary_results = []

    for result in results:
        y_val = result['y_val']
        results_df = result['results_df']
        summary = result['summary']

        base_model = f'model_{y_val}_base'
        target_model = f'model_{y_val}_target'

        comparison_row = [y_val, results_df.loc[base_model, 'AIC'], results_df.loc[target_model, 'AIC'],
                          results_df.loc[base_model, 'BIC'], results_df.loc[target_model, 'BIC'],
                          results_df.loc[base_model, 'Converged'], results_df.loc[target_model, 'Converged']]
        comparison_results.append(comparison_row)

        summary_row = [y_val, summary['Best_Model_AIC'], summary['AIC_Diff'],
                       summary['Best_Model_BIC'], summary['BIC_Diff']]
        summary_results.append(summary_row)

    comparison_df = pd.DataFrame(comparison_results, columns=['y_val', 'base_AIC', 'target_AIC',
                                                              'base_BIC', 'target_BIC',
                                                              'base_Converged', 'target_Converged'])

    comparison_df['AIC_diff'] = comparison_df['base_AIC'] - comparison_df['target_AIC']
    comparison_df['BIC_diff'] = comparison_df['base_BIC'] - comparison_df['target_BIC']

                                            
    summary_df = pd.DataFrame(summary_results, columns=['y_val', 'Best_Model_AIC', 'AIC_Diff',
                                                        'Best_Model_BIC', 'BIC_Diff'])

    comparison_df.to_csv(os.path.join(main_folder, 'comparison_df.csv'), index=False)
    summary_df.to_csv(os.path.join(main_folder, 'summary_df.csv'), index=False)



    return comparison_df, summary_df









