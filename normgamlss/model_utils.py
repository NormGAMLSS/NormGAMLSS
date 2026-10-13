### model_utils.py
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
import multiprocessing as mp
from tqdm import tqdm
from rpy2.rinterface_lib.callbacks import logger as rpy2_logger

rpy2_logger.setLevel(logging.ERROR)   # suppress noisy R output during loading
gamlss = importr('gamlss')
base = importr('base')
stats = importr('stats')
utils = importr('utils')
grdevices = importr('grDevices')
rpy2_logger.setLevel(logging.WARNING)  # restore to Python's default



def compare_models_and_save(*model_funcs, data, save_models=False, save_dir=None):
    """
    Fit several already-defined model-creation functions on the same data
    and compare them by AIC/BIC.

    Parameters:
    - *model_funcs: One or more callables, each taking `data` and returning
        a fitted Gamlss model (e.g. closures created by a create_model_func
        pattern, where model_name is captured in the closure).
    - data (pandas.DataFrame): Data to fit each model on.
    - save_models (bool): Whether to save each fitted model to save_dir (default is False).
    - save_dir (str, optional): Folder to save models to. Required if save_models=True.

    Returns:
    - results_df (pandas.DataFrame): AIC, BIC, and convergence status per model,
        indexed by model name.
    - summary (dict): Best model by AIC and by BIC, and the gap to the next-best
        model for each criterion.
    """
    import inspect
    
    results = []

    for model_func in model_funcs:
        # Extract model_name from the function closure BEFORE trying to fit
        closure_vars = inspect.getclosurevars(model_func)
        model_name = closure_vars.nonlocals.get('model_name', 'unknown_model')
        
        try:
            model = model_func(data)
            
            # Save models if requested
            if save_models and save_dir:
                model.save_model(os.path.join(save_dir, f"{model_name}.rds"))
                logging.info(f"Model name: {model_name} has been saved at {save_dir}")

            logging.debug(f"Model name: {model_name}")
            logging.debug(f"Available objects in R: {list(robjects.r.ls())}")

            if model_name not in robjects.r.ls():
                logging.error(f"Model '{model_name}' not found in R environment.")
                aic = None
                bic = None
                converged = None
            else:
                try:
                    logging.debug(f"Accessing AIC for model: {model_name}")
                    aic = stats.AIC(robjects.r[model_name])[0]
                    logging.debug(f"Accessing BIC for model: {model_name}")
                    bic = stats.BIC(robjects.r[model_name])[0]
                    logging.debug(f"Accessing converged status for model: {model_name}")
                    converged = robjects.r[model_name].rx2('converged')[0]
                except Exception as e:
                    logging.error(f"Error occurred while accessing model attributes for model: {model_name}")
                    logging.error(str(e))
                    aic = None
                    bic = None
                    converged = None
                    
        except Exception as e:
            logging.warning(f"Model fitting failed for {model_name}: {str(e)}")
            aic = None
            bic = None
            converged = None

        results.append({
            'Model': model_name,
            'AIC': aic,
            'BIC': bic,
            'Converged': converged
        })

    results_df = pd.DataFrame(results)
    results_df.set_index('Model', inplace=True)

    try:
        best_aic_model = results_df['AIC'].idxmin()
        best_bic_model = results_df['BIC'].idxmin()

        aic_diff = results_df['AIC'].nsmallest(2).diff().iloc[1]
        bic_diff = results_df['BIC'].nsmallest(2).diff().iloc[1]
    except (IndexError, KeyError, ValueError) as e:
        logging.error("Error occurred while determining best models and differences.")
        logging.error(str(e))
        best_aic_model = None
        best_bic_model = None
        aic_diff = None
        bic_diff = None

    summary = {
        'Best_Model_AIC': best_aic_model,
        'AIC_Diff': aic_diff,
        'Best_Model_BIC': best_bic_model,
        'BIC_Diff': bic_diff
    }

    return results_df, summary


def keep_logs(log_folder, file_name, save_log=True):
    """
    Configure Python's root logger to stream to stdout and, optionally, to
    a log file. Any existing log file/directory at the target path is
    removed first, so each run starts with a clean log.

    Parameters:
    - log_folder (str): Folder the log file will be created in.
    - file_name (str): Name of the log file.
    - save_log (bool): If True, also write logs to log_folder/file_name in
        addition to stdout. If False, only stream to stdout (default is True).

    Returns:
    - None
    """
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
            # If the file doesn't exist, we don't need to do anything
            pass

        # Create the necessary directories for the log file
        os.makedirs(os.path.dirname(log_file), exist_ok=True)

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)

        # Add the file handler to the logger
        logger.addHandler(file_handler)


def run_combined_evaluation(model, test_data, affected=None, train_data=None, func_name='SHASH', handle_outliers=True, transform=True):
    """
    Helper function to run comprehensive evaluation (GAMLSS + ML + Information Criteria).
    
    Parameters:
    - model: Fitted GAMLSS model object
    - test_data (pandas.DataFrame): DataFrame containing the test data for evaluation
    - affected (array-like, optional): Array indicating affected status. If None, assumes all subjects are healthy (default is None)
    - train_data (pandas.DataFrame, optional): DataFrame containing the training data. If None, uses test_data
    - func_name (str): Distribution family name (default is 'SHASH')
    - handle_outliers (bool): Whether to apply censoring for extreme values in GAMLSS metrics (default is True)
    - transform (bool): Whether to apply transformations for predictions (default is True)
    
    Returns:
    - pandas.DataFrame: DataFrame containing all evaluation metrics organized by category
    """
    try:
        if train_data is None:
            train_data = test_data
            
        # Use evaluate_detailed to get all metrics including AIC/BIC
        combined_results = model.evaluate_detailed(
            test_data=test_data,
            affected=affected,  # Pass affected parameter
            train_data=train_data, 
            func_name=func_name, 
            handle_outliers=handle_outliers, 
            transform=transform, 
            verbose=False
        )
        
        return combined_results
        
    except Exception as e:
        logging.error(f"Error in combined evaluation: {e}")
        # Create dummy results with all expected metrics (now 14 total)
        dummy_metrics = ['Z_Scores_Mean', 'Z_Scores_SD', 'Logarithmic_Score', 'Skewness', 'Kurtosis', 'Normality_Test_Statistic',
                        'MAE', 'MSE', 'RMSE', 'R_Squared', 'MAPE', 'Mean_Error', 'AIC', 'BIC']
        dummy_categories = ['GAMLSS'] * 6 + ['ML'] * 6 + ['Information_Criteria'] * 2
        
        dummy_result = pd.DataFrame({
            'Category': dummy_categories,
            'Metric': dummy_metrics,
            'Value': [np.nan] * len(dummy_metrics)
        })
        return dummy_result

def run_models_with_eval(create_model_func, y_val, df_train, additional_features, base_formula, target_formula, 
                        x_vals=['age', 'sex', 'site'], save_models=False, save_dir=None, eval_data=None, affected=None, func_name=None):
    """
    Run and compare GAMLSS models for a given outcome variable with optional evaluation.
    
    Parameters:
    - create_model_func: Function to create a GAMLSS model
    - y_val (str): Name of the outcome variable column
    - df_train (pandas.DataFrame): Training dataframe
    - additional_features (list or str): Additional features to include in the target model
    - base_formula (dict): Dictionary specifying the base model formula
    - target_formula (dict): Dictionary specifying the target model formula
    - x_vals (list): List of predictor variables (default: ['age', 'sex', 'site'])
    - save_models (bool): Whether to save fitted models (default: False)
    - save_dir (str, optional): Directory to save models (default: None)
    - eval_data (pandas.DataFrame, optional): DataFrame for evaluation (default: None)
    - affected (array-like, optional): Array indicating affected status for evaluation. If None, assumes all subjects are healthy (default is None)
    - func_name (str, optional): Distribution family name for evaluation (default: None)
    
    Returns:
    - dict: Dictionary containing results, summary, and evaluation results
    """
    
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

    # Compare the models and save if requested
    results_df, summary = compare_models_and_save(model_base_func, model_target_func, 
                                                 data=df_subset, 
                                                 save_models=save_models, 
                                                 save_dir=save_dir)

    # Run evaluations immediately if eval_data is provided
    eval_results = {}
    if eval_data is not None and func_name is not None:
        # Helper function to create dummy results
        def create_dummy_eval_result():
            dummy_metrics = ['Z_Scores_Mean', 'Z_Scores_SD', 'Logarithmic_Score', 'Skewness', 'Kurtosis', 'Normality_Test_Statistic',
                            'MAE', 'MSE', 'RMSE', 'R_Squared', 'MAPE', 'Mean_Error', 'AIC', 'BIC']
            dummy_categories = ['GAMLSS'] * 6 + ['ML'] * 6 + ['Information_Criteria'] * 2
            return pd.DataFrame({
                'Category': dummy_categories,
                'Metric': dummy_metrics,
                'Value': [np.nan] * len(dummy_metrics)
            })
        
        # Fit and evaluate base model with error handling
        try:
            base_model = model_base_func(df_subset)
            try:
                base_eval = run_combined_evaluation(base_model, eval_data, affected, df_subset, func_name=func_name)
                eval_results['base'] = base_eval
                logging.info(f"Successfully evaluated base model for {y_val}")
            except Exception as e:
                logging.error(f"Error evaluating base model for {y_val}: {e}")
                eval_results['base'] = create_dummy_eval_result()
        except Exception as e:
            logging.error(f"Error fitting base model for {y_val}: {e}")
            eval_results['base'] = create_dummy_eval_result()
        
        # Fit and evaluate target model with error handling
        try:
            target_model = model_target_func(df_subset)
            try:
                target_eval = run_combined_evaluation(target_model, eval_data, affected, df_subset, func_name=func_name)
                eval_results['target'] = target_eval
                logging.info(f"Successfully evaluated target model for {y_val}")
            except Exception as e:
                logging.error(f"Error evaluating target model for {y_val}: {e}")
                eval_results['target'] = create_dummy_eval_result()
        except Exception as e:
            logging.error(f"Error fitting target model for {y_val}: {e}")
            eval_results['target'] = create_dummy_eval_result()

    # Clean up: remove additional features from R environment. Only remove
    # names that actually exist -- an earlier y_val's cleanup may already have
    # removed them, and an unconditional rm() on a missing object emits an R
    # warning for every one.
    if additional_features:
        feature_vector = ", ".join(f'"{str(f)}"' for f in additional_features)
        robjects.r(f"rm(list = intersect(c({feature_vector}), ls()))")

    logging.info(f"Finished models for y_val: {y_val}")

    # Return results
    return {
        'y_val': y_val,
        'results_df': results_df,
        'summary': summary,
        'eval_results': eval_results if eval_data is not None else None
    }


def model_comparison_wrapper_with_eval(args):
    """
    Wrapper function for model comparison with evaluation support.
    
    Parameters:
    - args (tuple): Arguments tuple containing all necessary parameters
    
    Returns:
    - dict: Dictionary containing model comparison and evaluation results
    """
    y_val, df_train, additional_features, base_formula, target_formula, x_vals, create_model_func, cache_dir, force_overwrite, save_models, eval_data, affected, func_name = args
    
    cache_file = os.path.join(cache_dir, f"{y_val}_result.pkl")
    eval_cache_file = os.path.join(cache_dir, f"{y_val}_eval_result.pkl")
    save_dir = os.path.join(cache_dir, 'saved_models')
    
    # Check if both results and evaluations are cached
    if os.path.exists(cache_file) and not force_overwrite:
        logging.info(f"Loading cached result for {y_val}")
        with open(cache_file, 'rb') as f:
            cached_result = pickle.load(f)
        
        cached_eval = None
        if eval_data is not None and os.path.exists(eval_cache_file):
            with open(eval_cache_file, 'rb') as f:
                cached_eval = pickle.load(f)
            cached_result['eval_results'] = cached_eval
        
        return cached_result
    else:
        if save_models:
            os.makedirs(save_dir, exist_ok=True)        
        
        result = run_models_with_eval(create_model_func, y_val, df_train, additional_features, base_formula, target_formula, 
                                    x_vals, save_models, save_dir, eval_data, affected, func_name)
        
        os.makedirs(cache_dir, exist_ok=True)

        # Cache main results
        main_result = {
            'y_val': result['y_val'],
            'results_df': result['results_df'],
            'summary': result['summary']
        }
        with open(cache_file, 'wb') as f:
            pickle.dump(main_result, f)
        
        # Cache evaluation results separately if any
        if result['eval_results'] is not None:
            with open(eval_cache_file, 'wb') as f:
                pickle.dump(result['eval_results'], f)
        
        logging.info(f"Cached result for {y_val}")
        return result


def process_model_comparison_eval_results(all_results, y_val_columns):
    """
    Process evaluation results from model comparison into the desired format.
    """
    eval_results_dict = {}
    
    for result in all_results:
        y_val = result['y_val']
        eval_data = result.get('eval_results')
        
        if eval_data and 'base' in eval_data and 'target' in eval_data:
            # Create DataFrame with metrics as rows and models as columns
            base_metrics = eval_data['base'].copy()
            target_metrics = eval_data['target'].copy()
            
            # Merge base and target results
            merged_eval = base_metrics[['Metric', 'Category', 'Value']].rename(columns={'Value': 'base'})
            merged_eval['target'] = target_metrics['Value'].values
            
            # Set Metric as index
            merged_eval = merged_eval.set_index('Metric')
            eval_results_dict[y_val] = merged_eval
    
    return eval_results_dict


def model_comparison(create_model_func, y_val_columns, df_train, additional_features, base_formula, target_formula, 
                    x_vals=['age', 'sex', 'site'], main_folder=None, save_log=True, 
                    num_cores=None, force_overwrite=False, save_models=False, use_multiprocessing=True, 
                    eval_data=None, affected=None, func_name=None):
    """
    Run GAMLSS models in parallel or sequentially for multiple outcome variables and compile results.

    Parameters:
    - create_model_func: Function to create a GAMLSS model
    - y_val_columns (list): List of y-value column names to model
    - df_train (pandas.DataFrame): Training dataframe
    - additional_features (list or str): Additional features to include in the target model
    - base_formula (dict): Dictionary specifying the base model formula
    - target_formula (dict): Dictionary specifying the target model formula
    - x_vals (list): List of predictor variables (default: ['age', 'sex', 'site'])
    - main_folder (str, optional): Folder for saving results and logs (default: 'results')
    - save_log (bool): Whether to save logs (default: True)
    - num_cores (int, optional): Number of CPU cores to use for multiprocessing (default: None, uses 4 cores)
    - force_overwrite (bool): Whether to overwrite existing cached results (default: False)
    - save_models (bool): Whether to save fitted models (default: False)
    - use_multiprocessing (bool): Whether to use multiprocessing (default: True)
    - eval_data (pandas.DataFrame, optional): DataFrame for evaluation (default: None, no evaluation performed)
    - affected (array-like, optional): Array indicating affected status for evaluation. If None, assumes all subjects are healthy (default is None)
    - func_name (str, optional): Name of the distribution family to use for evaluation (default: None, auto-detected from model)

    Returns:
    - tuple: (comparison_df, summary_df) or (comparison_df, summary_df, eval_results) if eval_data provided
        comparison_df (pd.DataFrame): Comparison of base and target models.
        summary_df (pd.DataFrame): Summary of best models and their differences.
        eval_results (dict): Evaluation results for each y_val (only if eval_data provided)
    """

    # Set up folders and logging
    if main_folder is None:
        main_folder = 'results'

    # Creating log and cache directories if does not exist
    cache_dir = os.path.join(main_folder, 'model_cache')
    log_folder = os.path.join(main_folder, 'model_logs')

    if not os.path.exists(main_folder):
        os.makedirs(main_folder)
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
    if not os.path.exists(log_folder):
        os.makedirs(log_folder)

    keep_logs(log_folder, 'log_file.log', save_log)

    if num_cores is None:
        num_cores = 4
        
    logging.info(f"Using {'multiprocessing' if use_multiprocessing else 'for loop'} for processing")
    if use_multiprocessing:
        logging.info(f"Using {num_cores} cores for multiprocessing")

    # Extract func_name if evaluation is requested (a func_name passed in is
    # respected, as in run_multiple_formula_models / run_models_with_permutation)
    if eval_data is not None and func_name is None:
        func_name = extract_func_name_from_model(create_model_func)
        logging.info(f"Detected distribution family: {func_name}")

    # Check which y_vals are already processed
    processed_y_vals = [y_val for y_val in y_val_columns 
                        if os.path.exists(os.path.join(cache_dir, f"{y_val}_result.pkl")) and not force_overwrite]
    
    to_process_y_vals = [y_val for y_val in y_val_columns if y_val not in processed_y_vals]

    logging.info(f"Skipping {len(processed_y_vals)} already processed y_vals")
    logging.info(f"Processing {len(to_process_y_vals)} y_vals")

    if use_multiprocessing:
        with mp.Pool(processes=num_cores) as pool:
            args = [(y_val, df_train, additional_features, base_formula, target_formula, x_vals, create_model_func, cache_dir, force_overwrite, save_models, eval_data, affected, func_name) for y_val in to_process_y_vals]
            new_results = pool.map(model_comparison_wrapper_with_eval, args)
    else:
        new_results = []
        for y_val in tqdm(to_process_y_vals, desc="Processing y_vals"):
            result = model_comparison_wrapper_with_eval((y_val, df_train, additional_features, base_formula, target_formula, x_vals, create_model_func, cache_dir, force_overwrite, save_models, eval_data, affected, func_name))
            new_results.append(result)

    # Load cached results
    cached_results = []
    for y_val in processed_y_vals:
        with open(os.path.join(cache_dir, f"{y_val}_result.pkl"), 'rb') as f:
            cached_result = pickle.load(f)
        
        # Load cached evaluation results if they exist
        eval_cache_file = os.path.join(cache_dir, f"{y_val}_eval_result.pkl")
        if eval_data is not None and os.path.exists(eval_cache_file):
            with open(eval_cache_file, 'rb') as f:
                cached_eval = pickle.load(f)
            cached_result['eval_results'] = cached_eval
        
        cached_results.append(cached_result)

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

    # Save main results
    comparison_df.to_csv(os.path.join(main_folder, 'comparison_df.csv'), index=False)
    summary_df.to_csv(os.path.join(main_folder, 'summary_df.csv'), index=False)

    # Process and save evaluation results if available
    eval_results = None
    if eval_data is not None:
        logging.info("Processing evaluation results...")
        
        eval_results = process_model_comparison_eval_results(results, y_val_columns)
        
        if eval_results:
            # Save evaluation results
            eval_results_folder = os.path.join(main_folder, 'evaluation_results')
            os.makedirs(eval_results_folder, exist_ok=True)
            
            for y_val, eval_df in eval_results.items():
                eval_df.to_csv(os.path.join(eval_results_folder, f'{y_val}_evaluation.csv'))
            
            logging.info(f"Evaluation results saved to {eval_results_folder}")

    if eval_results is not None:
        return comparison_df, summary_df, eval_results
    else:
        return comparison_df, summary_df




##################### Code for comparing multiple formulas
import re
import inspect

def extract_func_name_from_model(create_model_func):
    """
    Extract the family/distribution name from the create_model_func by inspecting its source code.
    """
    try:
        # Get the source code of the create_model_func
        source = inspect.getsource(create_model_func)
        
        # Use regex to find family = NAME( ... ). Family names can contain lower
        # case and digits (SHASHo, SHASHo2, BCCGo, exGAUS) and may take arguments,
        # e.g. SHASH(mu.link = "identity"); the old [A-Z]+\(\) pattern missed all
        # of these and silently fell back to SHASH.
        pattern = r'family\s*=\s*([A-Za-z][A-Za-z0-9._]*)\s*\('
        match = re.search(pattern, source)

        if match:
            return match.group(1)
        else:
            logging.warning("Could not detect the distribution family from "
                            "create_model_func; falling back to 'SHASH'. Pass "
                            "func_name explicitly if the model uses another family.")
            return 'SHASH'  # Default fallback
            
    except Exception as e:
        logging.warning(f"Could not extract func_name automatically: {e}")
        return 'SHASH'  # Default fallback


def run_single_y_val_with_eval(args):
    """
    Modified version of run_single_y_val that also runs evaluation immediately after fitting.
    
    Parameters:
    - args (tuple): Arguments tuple containing all necessary parameters
    
    Returns:
    - tuple: (results, eval_results) where results contains model fitting results and eval_results contains evaluation metrics
    """
    y_val, df_train, formulas, x_vals, create_model_func, cache_dir, force_overwrite, save_models, save_dir, formula_names, eval_data, affected, func_name = args
    
    cache_file = os.path.join(cache_dir, f"{y_val}_result.pkl")
    eval_cache_file = os.path.join(cache_dir, f"{y_val}_eval_result.pkl")
    
    # Check if both results and evaluations are cached
    if os.path.exists(cache_file) and not force_overwrite:
        logging.info(f"Loading cached result for {y_val}")
        with open(cache_file, 'rb') as f:
            cached_result = pickle.load(f)
        
        cached_eval = None
        if eval_data is not None and os.path.exists(eval_cache_file):
            with open(eval_cache_file, 'rb') as f:
                cached_eval = pickle.load(f)
        
        return cached_result, cached_eval
    
    logging.info(f"Processing {y_val}")
    results = []
    eval_results = []
    
    for i, (formula, formula_name) in enumerate(zip(formulas, formula_names), 1):
        model_name = f"model_{y_val}_{formula_name}"
        model_func = create_model_func(
            model_name=model_name,
            x_vals=x_vals,
            y_val=y_val,
            mu_formula=formula['mu_formula'],
            sigma_formula=formula['sigma_formula'],
            nu_formula=formula['nu_formula'],
            tau_formula=formula['tau_formula']
        )
        
        try:
            model = model_func(df_train)
            
            # Calculate AIC, BIC, and convergence
            aic = stats.AIC(robjects.r[model.model_name])[0]
            bic = stats.BIC(robjects.r[model.model_name])[0]
            converged = robjects.r[model.model_name].rx2('converged')[0]
            
            # Save model if requested
            if save_models:
                model.save_model(os.path.join(save_dir, f"{model_name}.rds"))
                
        except Exception as e:
            logging.warning(f"Model fitting failed for {formula_name} on {y_val}: {str(e)}")
            
            aic = np.nan
            bic = np.nan
            converged = False
            model = None  # Set to None so evaluation knows to skip
        
        results.append({
            'formula': formula_name,
            'AIC': aic,
            'BIC': bic,
            'converged': converged
        })
        
        # Run evaluation immediately while R object exists
        if eval_data is not None:
            if model is not None:  # Model fitted successfully
                try:
                    eval_result = run_combined_evaluation(model, eval_data, affected, df_train, func_name=func_name)
                    eval_results.append({
                        'formula': formula_name,
                        'eval_metrics': eval_result
                    })
                    logging.info(f"Successfully evaluated {formula_name} for {y_val}")
                except Exception as e:
                    logging.error(f"Error evaluating model {formula_name} for {y_val}: {e}")
                    dummy_metrics = ['Z_Scores_Mean', 'Z_Scores_SD', 'Logarithmic_Score', 'Skewness', 'Kurtosis', 'Normality_Test_Statistic',
                                    'MAE', 'MSE', 'RMSE', 'R_Squared', 'MAPE', 'Mean_Error', 'AIC', 'BIC']
                    dummy_categories = ['GAMLSS'] * 6 + ['ML'] * 6 + ['Information_Criteria'] * 2
                    dummy_result = pd.DataFrame({
                        'Category': dummy_categories,
                        'Metric': dummy_metrics,
                        'Value': [np.nan] * len(dummy_metrics)
                    })
                    eval_results.append({
                        'formula': formula_name,
                        'eval_metrics': dummy_result
                    })
            else:  # Model fitting failed
                # Create dummy results with NaN values for failed model
                dummy_metrics = ['Z_Scores_Mean', 'Z_Scores_SD', 'Logarithmic_Score', 'Skewness', 'Kurtosis', 'Normality_Test_Statistic',
                                'MAE', 'MSE', 'RMSE', 'R_Squared', 'MAPE', 'Mean_Error', 'AIC', 'BIC']
                dummy_categories = ['GAMLSS'] * 6 + ['ML'] * 6 + ['Information_Criteria'] * 2
                dummy_result = pd.DataFrame({
                    'Category': dummy_categories,
                    'Metric': dummy_metrics,
                    'Value': [np.nan] * len(dummy_metrics)
                })
                eval_results.append({
                    'formula': formula_name,
                    'eval_metrics': dummy_result
                })
    
    # Cache results
    with open(cache_file, 'wb') as f:
        pickle.dump(results, f)
    
    # Cache evaluation results if any
    if eval_data is not None and eval_results:
        with open(eval_cache_file, 'wb') as f:
            pickle.dump(eval_results, f)
    
    return results, eval_results if eval_data is not None else None


def process_evaluation_results(all_eval_results, y_val_columns, formula_names):
    """
    Process evaluation results into the desired format.
    """
    eval_results_dict = {}
    
    for i, y_val in enumerate(y_val_columns):
        if i < len(all_eval_results) and all_eval_results[i] is not None:
            eval_data_for_y = all_eval_results[i]
            
            # Create DataFrame with metrics as rows and formulas as columns
            if eval_data_for_y:
                # Start with the first formula's metrics
                merged_eval = eval_data_for_y[0]['eval_metrics'].copy()
                merged_eval = merged_eval.rename(columns={'Value': eval_data_for_y[0]['formula']})
                
                # Add other formulas as columns
                for j in range(1, len(eval_data_for_y)):
                    formula_name = eval_data_for_y[j]['formula']
                    formula_metrics = eval_data_for_y[j]['eval_metrics']
                    merged_eval[formula_name] = formula_metrics['Value'].values
                
                # Set Metric as index
                merged_eval = merged_eval.set_index('Metric')
                eval_results_dict[y_val] = merged_eval
    
    return eval_results_dict


def run_multiple_formula_models(create_model_func, y_val_columns, df_train, formulas, 
                                x_vals=['age', 'sex', 'site'], main_folder=None, save_log=True, 
                                num_cores=None, force_overwrite=False, save_models=False, use_multiprocessing=True,
                                formula_names=None, eval_data=None, affected=None, func_name=None): 
    """
    The `run_multiple_formula_models` function allows you to compare multiple GAMLSS model formulas across different y-values. It supports parallel processing for efficiency.

    Parameters:
    - create_model_func: Function to create a GAMLSS model
    - y_val_columns (list): List of y-value column names to model
    - df_train (pandas.DataFrame): Training dataframe
    - formulas (list): List of formula dictionaries (each containing 'mu_formula', 'sigma_formula', 'nu_formula', 'tau_formula')
    - x_vals (list): List of predictor variables (default: ['age', 'sex', 'site'])
    - main_folder (str, optional): Folder for saving results and logs (default: 'results')
    - save_log (bool): Whether to save logs (default: True)
    - num_cores (int, optional): Number of CPU cores to use for multiprocessing (default: None, uses 4 cores)
    - force_overwrite (bool): Whether to overwrite existing cached results (default: False)
    - save_models (bool): Whether to save fitted models (default: False)
    - use_multiprocessing (bool): Whether to use multiprocessing (default: True)
    - formula_names (list, optional): List of names for the formulas (default: None, uses "formula1", "formula2", etc.)
    - eval_data (pandas.DataFrame, optional): DataFrame for evaluation (default: None, no evaluation performed)
    - affected (array-like, optional): Array indicating affected status for evaluation. If None, assumes all subjects are healthy (default is None)
    - func_name (str, optional): Name of the distribution family to use for evaluation (default: None, auto-detected from model)
    
    Returns:
    - tuple: (comparison_df, convergence_df, summary_df) or (comparison_df, convergence_df, summary_df, eval_results) if eval_data provided
    """

    # Set up folders and logging
    if main_folder is None:
        main_folder = 'results'
    # Creating log and cache directories if does not exist
    cache_dir = os.path.join(main_folder, 'model_cache')
    log_folder = os.path.join(main_folder, 'model_logs')

    if not os.path.exists(main_folder):
        os.makedirs(main_folder)
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
    if not os.path.exists(log_folder):
        os.makedirs(log_folder)

    save_dir = os.path.join(cache_dir, 'saved_models')
    if save_models:
        os.makedirs(save_dir, exist_ok=True)      

    if num_cores is None:
        num_cores = 4
        
    if save_log:
        keep_logs(log_folder, 'log_file.log', save_log)

    if num_cores is None:
        num_cores = mp.cpu_count()

    logging.info(f"Using {'multiprocessing' if use_multiprocessing else 'for loop'} for processing")
    if use_multiprocessing:
        logging.info(f"Using {num_cores} cores for multiprocessing")

    if formula_names is None:
        formula_names = [f"formula{i}" for i in range(1, len(formulas) + 1)]
    
    # Extract func_name if evaluation is requested
    if eval_data is not None:
        if func_name is None:
            func_name = extract_func_name_from_model(create_model_func)
            logging.info(f"Detected distribution family: {func_name}")

    args_list = [(y_val, df_train, formulas, x_vals, create_model_func, cache_dir, force_overwrite, save_models, save_dir, formula_names, eval_data, affected, func_name) 
                 for y_val in y_val_columns]

    if use_multiprocessing:
        with mp.Pool(processes=num_cores) as pool:
            all_results = list(tqdm(pool.imap(run_single_y_val_with_eval, args_list), total=len(y_val_columns)))
    else:
        all_results = [run_single_y_val_with_eval(args) for args in tqdm(args_list)]

    # Separate results and evaluation results
    results_only = [result[0] for result in all_results]
    eval_results_only = [result[1] for result in all_results] if eval_data is not None else None

    # Prepare comparison DataFrame
    comparison_data = []
    convergence_data = []
    summary_data = []

    for y_val, results in zip(y_val_columns, results_only):
        row = {'y_val': y_val}
        conv_row = {'y_val': y_val}
        for result in results:
            formula = result['formula']
            row[f"{formula}_AIC"] = result['AIC']
            row[f"{formula}_BIC"] = result['BIC']
            conv_row[f"{formula}_convergence"] = result['converged']
        
        best_aic = min(results, key=lambda x: x['AIC'])
        best_bic = min(results, key=lambda x: x['BIC'])
        
        row['best_formula_AIC'] = f"{best_aic['formula']} ({best_aic['AIC']:.2f})"
        row['best_formula_BIC'] = f"{best_bic['formula']} ({best_bic['BIC']:.2f})"
        
        comparison_data.append(row)
        convergence_data.append(conv_row)
        summary_data.append({
            'y_val': y_val,
            'best_AIC_formula': best_aic['formula'],
            'best_AIC_value': best_aic['AIC'],
            'best_BIC_formula': best_bic['formula'],
            'best_BIC_value': best_bic['BIC']
        })

    comparison_df = pd.DataFrame(comparison_data)
    convergence_df = pd.DataFrame(convergence_data)
    summary_df = pd.DataFrame(summary_data)

    # Save results
    comparison_df.to_csv(os.path.join(main_folder, 'comparison_df.csv'), index=False)
    convergence_df.to_csv(os.path.join(main_folder, 'convergence_df.csv'), index=False)
    summary_df.to_csv(os.path.join(main_folder, 'summary_df.csv'), index=False)

    # Process and save evaluation results if available
    eval_results = None
    if eval_data is not None and eval_results_only:
        logging.info("Processing evaluation results...")
        
        eval_results = process_evaluation_results(eval_results_only, y_val_columns, formula_names)
        
        # Save evaluation results
        eval_results_folder = os.path.join(main_folder, 'evaluation_results')
        os.makedirs(eval_results_folder, exist_ok=True)
        
        for y_val, eval_df in eval_results.items():
            eval_df.to_csv(os.path.join(eval_results_folder, f'{y_val}_evaluation.csv'))
        
        logging.info(f"Evaluation results saved to {eval_results_folder}")

    if eval_results is not None:
        return comparison_df, convergence_df, summary_df, eval_results
    else:
        return comparison_df, convergence_df, summary_df



############ Permutation Code ####################
import traceback
import time


def run_single_permutation(args):
    """
    Run a single permutation with optional evaluation.
    """
    create_model_func, y_val, permuted_data, x_vals_extended, base_formula, target_formula, seed, save_models, save_dir, eval_data, affected, func_name, eval_permutations = args
    
    start_time = time.time()
    logging.info(f"Starting permutation for {y_val} with seed {seed}")
    
    try:
        # Create and fit base model
        logging.info(f"Creating base model for {y_val} with seed {seed}")
        model_base_func = create_model_func(
            model_name=f'model_{y_val}_base_perm_{seed}',
            x_vals=x_vals_extended,
            y_val=y_val,
            mu_formula=base_formula['mu_formula'],
            sigma_formula=base_formula['sigma_formula'],
            nu_formula=base_formula['nu_formula'],
            tau_formula=base_formula['tau_formula']
        )

        try:
            logging.info(f"Fitting base model for {y_val} with seed {seed}")
            m_base = model_base_func(permuted_data)
            logging.info(f"Base model fitted successfully for {y_val} with seed {seed}")
            aic_base = stats.AIC(robjects.r[m_base.model_name])[0]
            bic_base = stats.BIC(robjects.r[m_base.model_name])[0]
            converged_base = robjects.r[m_base.model_name].rx2('converged')[0]
        except Exception as e:
            logging.warning(f"Base model fitting failed for {y_val} with seed {seed}: {str(e)}")
            aic_base = np.nan
            bic_base = np.nan
            converged_base = False
            m_base = None

        # Create and fit target model
        logging.info(f"Creating target model for {y_val} with seed {seed}")
        model_target_func = create_model_func(
            model_name=f'model_{y_val}_target_perm_{seed}',
            x_vals=x_vals_extended,
            y_val=y_val,
            mu_formula=target_formula['mu_formula'],
            sigma_formula=target_formula['sigma_formula'],
            nu_formula=target_formula['nu_formula'],
            tau_formula=target_formula['tau_formula']
        )

        try:
            logging.info(f"Fitting target model for {y_val} with seed {seed}")
            m_target = model_target_func(permuted_data)
            logging.info(f"Target model fitted successfully for {y_val} with seed {seed}")
            aic_target = stats.AIC(robjects.r[m_target.model_name])[0]
            bic_target = stats.BIC(robjects.r[m_target.model_name])[0]
            converged_target = robjects.r[m_target.model_name].rx2('converged')[0]
        except Exception as e:
            logging.warning(f"Target model fitting failed for {y_val} with seed {seed}: {str(e)}")
            aic_target = np.nan
            bic_target = np.nan
            converged_target = False
            m_target = None

        # Calculate AIC, BIC, and check convergence
        logging.info(f"Calculating metrics for {y_val} with seed {seed}")
        result = {
            'seed': seed,
            'AIC_target': aic_target,
            'AIC_base': aic_base,
            'BIC_target': bic_target,
            'BIC_base': bic_base,
            'Converged_target': converged_target,
            'Converged_base': converged_base
        }
        
        # Helper function for dummy results
        def create_dummy_eval_result():
            dummy_metrics = ['Z_Scores_Mean', 'Z_Scores_SD', 'Logarithmic_Score', 'Skewness', 'Kurtosis', 'Normality_Test_Statistic',
                             'MAE', 'MSE', 'RMSE', 'R_Squared', 'MAPE', 'Mean_Error', 'AIC', 'BIC']
            dummy_categories = ['GAMLSS'] * 6 + ['ML'] * 6 + ['Information_Criteria'] * 2
            return pd.DataFrame({
                'Category': dummy_categories,
                'Metric': dummy_metrics,
                'Value': [np.nan] * len(dummy_metrics)
            })
        
        # Evaluate permuted models if requested
        if eval_permutations and eval_data is not None and func_name is not None:
            logging.info(f"Evaluating permuted models for {y_val} with seed {seed}")
            
            # Evaluate base model - check if it exists first
            if m_base is not None:
                try:
                    base_eval = run_combined_evaluation(m_base, eval_data, affected, permuted_data, func_name=func_name)
                    result['eval_base'] = base_eval
                except Exception as e:
                    logging.error(f"Error evaluating permuted base model for {y_val} seed {seed}: {e}")
                    result['eval_base'] = create_dummy_eval_result()
            else:
                logging.warning(f"Skipping evaluation of failed base model for {y_val} seed {seed}")
                result['eval_base'] = create_dummy_eval_result()
            
            # Evaluate target model - check if it exists first
            if m_target is not None:
                try:
                    target_eval = run_combined_evaluation(m_target, eval_data, affected, permuted_data, func_name=func_name)
                    result['eval_target'] = target_eval
                except Exception as e:
                    logging.error(f"Error evaluating permuted target model for {y_val} seed {seed}: {e}")
                    result['eval_target'] = create_dummy_eval_result()
            else:
                logging.warning(f"Skipping evaluation of failed target model for {y_val} seed {seed}")
                result['eval_target'] = create_dummy_eval_result()
        
        if save_models and save_dir:
            if m_base is not None:
                m_base.save_model(os.path.join(save_dir, f"{m_base.model_name}.rds"))
            if m_target is not None:
                m_target.save_model(os.path.join(save_dir, f"{m_target.model_name}.rds"))

        end_time = time.time()
        logging.info(f"Permutation completed successfully for {y_val} with seed {seed}. Time taken: {end_time - start_time:.2f} seconds")
        return result

    except Exception as e:
        end_time = time.time()
        logging.error(f"Error in permutation for {y_val} with seed {seed}. Time taken: {end_time - start_time:.2f} seconds")
        logging.error(f"Error details: {str(e)}")
        logging.error(f"Traceback: {traceback.format_exc()}")
        return None


def run_permutation_test_with_eval(create_model_func, y_val, df_train, additional_features, base_formula, target_formula, 
                                  x_vals, n_permutations, num_cores, permutation_seeds, use_multiprocessing=True, 
                                  save_models=False, save_dir=None, eval_data=None, affected=None, func_name=None, eval_permutations=False):
    """
    Run permutation test with optional evaluation of unshuffled models and optionally permuted models.
    """
    
    logging.info(f"Starting permutation test for {y_val} with {n_permutations} permutations")
    logging.info(f"Eval permutations: {eval_permutations}")

    # Ensure additional_features is a list
    if isinstance(additional_features, str):
        additional_features = [additional_features]

    x_vals_extended = x_vals + additional_features

    # Create model functions
    model_base_unshuffled = create_model_func(
        model_name=f'model_{y_val}_base_unshuffled',
        x_vals=x_vals_extended,
        y_val=y_val,
        mu_formula=base_formula['mu_formula'],
        sigma_formula=base_formula['sigma_formula'],
        nu_formula=base_formula['nu_formula'],
        tau_formula=base_formula['tau_formula']
    )

    model_target_unshuffled = create_model_func(
        model_name=f'model_{y_val}_target_unshuffled',
        x_vals=x_vals_extended,
        y_val=y_val,
        mu_formula=target_formula['mu_formula'],
        sigma_formula=target_formula['sigma_formula'],
        nu_formula=target_formula['nu_formula'],
        tau_formula=target_formula['tau_formula']
    )

    # Fit unshuffled models with error handling
    try:
        m_base_unshuffled = model_base_unshuffled(df_train)
        aic_base_unshuffled = stats.AIC(robjects.r[m_base_unshuffled.model_name])[0]
        bic_base_unshuffled = stats.BIC(robjects.r[m_base_unshuffled.model_name])[0]
    except Exception as e:
        logging.error(f"Error fitting unshuffled base model for {y_val}: {e}")
        raise  # Re-raise since we need the unshuffled model to work
    
    try:
        m_target_unshuffled = model_target_unshuffled(df_train)
        aic_target_unshuffled = stats.AIC(robjects.r[m_target_unshuffled.model_name])[0]
        bic_target_unshuffled = stats.BIC(robjects.r[m_target_unshuffled.model_name])[0]
    except Exception as e:
        logging.error(f"Error fitting unshuffled target model for {y_val}: {e}")
        raise  # Re-raise since we need the unshuffled model to work
    
    aic_diff_unshuffled = aic_base_unshuffled - aic_target_unshuffled
    bic_diff_unshuffled = bic_base_unshuffled - bic_target_unshuffled

    # Helper function for dummy results
    def create_dummy_eval_result():
        dummy_metrics = ['Z_Scores_Mean', 'Z_Scores_SD', 'Logarithmic_Score', 'Skewness', 'Kurtosis', 'Normality_Test_Statistic',
                         'MAE', 'MSE', 'RMSE', 'R_Squared', 'MAPE', 'Mean_Error', 'AIC', 'BIC']
        dummy_categories = ['GAMLSS'] * 6 + ['ML'] * 6 + ['Information_Criteria'] * 2
        return pd.DataFrame({
            'Category': dummy_categories,
            'Metric': dummy_metrics,
            'Value': [np.nan] * len(dummy_metrics)
        })

    # Run evaluations on unshuffled models if eval_data is provided
    eval_results_unshuffled = {}
    if eval_data is not None and func_name is not None:
        # Evaluate base model
        try:
            base_eval = run_combined_evaluation(m_base_unshuffled, eval_data, affected, df_train, func_name=func_name)
            eval_results_unshuffled['base'] = base_eval
            logging.info(f"Successfully evaluated unshuffled base model for {y_val}")
        except Exception as e:
            logging.error(f"Error evaluating unshuffled base model for {y_val}: {e}")
            eval_results_unshuffled['base'] = create_dummy_eval_result()
        
        # Evaluate target model
        try:
            target_eval = run_combined_evaluation(m_target_unshuffled, eval_data, affected, df_train, func_name=func_name)
            eval_results_unshuffled['target'] = target_eval
            logging.info(f"Successfully evaluated unshuffled target model for {y_val}")
        except Exception as e:
            logging.error(f"Error evaluating unshuffled target model for {y_val}: {e}")
            eval_results_unshuffled['target'] = create_dummy_eval_result()

    # Save unshuffled models if requested
    if save_models and save_dir:
        m_base_unshuffled.save_model(os.path.join(save_dir, f"{m_base_unshuffled.model_name}.rds"))
        m_target_unshuffled.save_model(os.path.join(save_dir, f"{m_target_unshuffled.model_name}.rds"))

    # Prepare permuted datasets
    permuted_datasets = []
    for seed in permutation_seeds[:n_permutations]:
        np.random.seed(seed)
        permuted_data = df_train.copy()
        permuted_data[y_val] = np.random.permutation(df_train[y_val])
        permuted_datasets.append(permuted_data)

    # Run permutations
    if use_multiprocessing:
        with mp.Pool(processes=num_cores) as pool:
            args_list = [(create_model_func, y_val, data, x_vals_extended, base_formula, target_formula, seed, save_models, save_dir, eval_data, affected, func_name, eval_permutations) 
                         for data, seed in zip(permuted_datasets, permutation_seeds[:n_permutations])]
            results = pool.map(run_single_permutation, args_list)
    else:
        results = []
        for data, seed in zip(permuted_datasets, permutation_seeds[:n_permutations]):
            args = (create_model_func, y_val, data, x_vals_extended, base_formula, target_formula, seed, save_models, save_dir, eval_data, affected, func_name, eval_permutations)
            results.append(run_single_permutation(args))

    # Filter out None results (failed permutations)
    valid_results = [result for result in results if result is not None]

    # Process results
    if valid_results:
        # Extract basic permutation results (AIC/BIC)
        basic_results = []
        eval_results_permuted = {'base': [], 'target': []} if eval_permutations else None
        
        for result in valid_results:
            basic_result = {k: v for k, v in result.items() if not k.startswith('eval_')}
            basic_results.append(basic_result)
            
            # Collect evaluation results if eval_permutations is True
            if eval_permutations and 'eval_base' in result and 'eval_target' in result:
                eval_results_permuted['base'].append(result['eval_base'])
                eval_results_permuted['target'].append(result['eval_target'])
        
        permutation_df = pd.DataFrame(basic_results)
        permutation_diff_aic = permutation_df['AIC_base'] - permutation_df['AIC_target']
        permutation_diff_bic = permutation_df['BIC_base'] - permutation_df['BIC_target']
        
        p_value_aic = np.mean(permutation_diff_aic >= aic_diff_unshuffled)
        p_value_bic = np.mean(permutation_diff_bic >= bic_diff_unshuffled)
        
        convergence_rate_target = np.mean(permutation_df['Converged_target'])
        convergence_rate_base = np.mean(permutation_df['Converged_base'])
        
        perm_result = {
            'y_val': y_val,
            'Unshuffled AIC_target': aic_target_unshuffled,
            'Unshuffled AIC_base': aic_base_unshuffled,
            'Unshuffled AIC_diff': aic_diff_unshuffled,
            'Unshuffled BIC_diff': bic_diff_unshuffled,
            'Permuted AIC_diff': list(permutation_diff_aic),
            'Permuted BIC_diff': list(permutation_diff_bic),
            'P-value (AIC)': p_value_aic,
            'P-value (BIC)': p_value_bic,
            'Convergence Rate': [convergence_rate_target, convergence_rate_base],
            'eval_results_unshuffled': eval_results_unshuffled if eval_data is not None else None,
            'eval_results_permuted': eval_results_permuted if eval_permutations else None
        }
    else:
        perm_result = {
            'y_val': y_val,
            'Unshuffled AIC_target': aic_target_unshuffled,
            'Unshuffled AIC_base': aic_base_unshuffled,
            'Unshuffled AIC_diff': aic_diff_unshuffled,
            'Unshuffled BIC_diff': bic_diff_unshuffled,
            'Permuted AIC_diff': [],
            'Permuted BIC_diff': [],
            'P-value (AIC)': np.nan,
            'P-value (BIC)': np.nan,
            'Convergence Rate': [np.nan, np.nan],
            'eval_results_unshuffled': eval_results_unshuffled if eval_data is not None else None,
            'eval_results_permuted': None
        }
        logging.warning(f"No valid permutations for {y_val}")

    # Clean up R environment. Only remove names that actually exist -- an
    # earlier y_val's cleanup may already have removed them, and an
    # unconditional rm() on a missing object emits an R warning for every one.
    if additional_features:
        feature_vector = ", ".join(f'"{str(f)}"' for f in additional_features)
        robjects.r(f"rm(list = intersect(c({feature_vector}), ls()))")

    logging.info(f"Permutation test completed for {y_val}. Successful permutations: {len(valid_results)}/{n_permutations}")

    return perm_result


def process_permutation_eval_results(permutation_results, eval_permutations=False):
    """
    Process evaluation results from permutation testing into the desired format.
    """
    eval_results_dict = {}
    permuted_eval_results_dict = {} if eval_permutations else None
    
    for y_val, result_data in permutation_results.items():
        # Process unshuffled evaluation results
        eval_data_unshuffled = result_data.get('eval_results_unshuffled')
        
        if eval_data_unshuffled and 'base' in eval_data_unshuffled and 'target' in eval_data_unshuffled:
            # Create DataFrame with metrics as rows and models as columns
            base_metrics = eval_data_unshuffled['base'].copy()
            target_metrics = eval_data_unshuffled['target'].copy()
            # Merge base and target results
            merged_eval = base_metrics[['Metric', 'Category', 'Value']].rename(columns={'Value': 'base'})
            merged_eval['target'] = target_metrics['Value'].values

            # Set Metric as index
            merged_eval = merged_eval.set_index('Metric')
            eval_results_dict[y_val] = merged_eval
        
        # Process permuted evaluation results if available
        if eval_permutations:
            eval_data_permuted = result_data.get('eval_results_permuted')
            
            if eval_data_permuted and eval_data_permuted['base'] and eval_data_permuted['target']:
                # Process permuted evaluation results into summary statistics
                base_permuted = eval_data_permuted['base']
                target_permuted = eval_data_permuted['target']
                
                if base_permuted and target_permuted:
                    # Get metric names from first result
                    metrics = base_permuted[0]['Metric'].values
                    
                    # Calculate summary stats for each metric
                    permuted_summary = {}
                    for metric in metrics:
                        base_values = [df[df['Metric'] == metric]['Value'].iloc[0] for df in base_permuted]
                        target_values = [df[df['Metric'] == metric]['Value'].iloc[0] for df in target_permuted]
                        
                        # Filter out NaN values
                        base_values = [v for v in base_values if not pd.isna(v)]
                        target_values = [v for v in target_values if not pd.isna(v)]
                        
                        if base_values and target_values:
                            permuted_summary[metric] = {
                                'base_mean': np.mean(base_values),
                                'base_std': np.std(base_values),
                                'target_mean': np.mean(target_values),
                                'target_std': np.std(target_values),
                                'base_values': base_values,
                                'target_values': target_values
                            }
                    
                    permuted_eval_results_dict[y_val] = permuted_summary
    
    if eval_permutations:
        return eval_results_dict, permuted_eval_results_dict
    else:
        return eval_results_dict


def run_models_with_permutation(create_model_func, y_val_columns, df_train, additional_features, base_formula, target_formula, 
                                x_vals=['age', 'sex', 'site'], main_folder=None, save_log=True, 
                                num_cores=None, force_overwrite=False, n_permutations=None, random_seed=None,
                                use_multiprocessing=True, save_models=False, eval_data=None, affected=None, eval_permutations=False, func_name=None):
    """
    Run GAMLSS models with permutation testing and optional evaluation.

    Parameters:
    - create_model_func: Function to create a GAMLSS model
    - y_val_columns (list): List of y-value column names to model
    - df_train (pandas.DataFrame): Training dataframe
    - additional_features (list or str): Additional features to include in the target model
    - base_formula (dict): Dictionary specifying the base model formula
    - target_formula (dict): Dictionary specifying the target model formula
    - x_vals (list): List of predictor variables (default: ['age', 'sex', 'site'])
    - main_folder (str, optional): Folder for saving results and logs (default: 'results')
    - save_log (bool): Whether to save logs (default: True)
    - num_cores (int, optional): Number of CPU cores to use for multiprocessing (default: None, auto-detected)
    - force_overwrite (bool): Whether to overwrite existing cached results (default: False)
    - n_permutations (int, optional): Number of permutations to perform (default: None, no permutations)
    - random_seed (int, optional): Seed for random number generator (default: None, uses 0)
    - use_multiprocessing (bool): Whether to use multiprocessing for permutations (default: True)
    - save_models (bool): Whether to save fitted models (default: False)
    - eval_data (pandas.DataFrame, optional): DataFrame for evaluation (default: None, no evaluation performed)
    - affected (array-like, optional): Array indicating affected status for evaluation. If None, assumes all subjects are healthy (default is None)
    - eval_permutations (bool): Whether to evaluate each permutation (default: False, only evaluates unshuffled models)
    - func_name (str, optional): Name of the distribution family to use for evaluation (default: None, auto-detected from model)

    Returns:
    - tuple: Variable length tuple depending on what evaluations were performed:
        - permutation_df: DataFrame with permutation test results
        - eval_results: Dictionary with unshuffled evaluation results (only if eval_data provided)
        - permuted_eval_results: Dictionary with permuted evaluation results (only if eval_data and eval_permutations provided)
    """

    # Set up folders and logging
    if main_folder is None:
        main_folder = 'results'
    # Creating log and cache directories if does not exist
    cache_dir = os.path.join(main_folder, 'model_cache')
    log_folder = os.path.join(main_folder, 'model_logs')

    if not os.path.exists(main_folder):
        os.makedirs(main_folder)
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
    if not os.path.exists(log_folder):
        os.makedirs(log_folder)

    save_dir = os.path.join(cache_dir, 'saved_models')
    if save_models:
        os.makedirs(save_dir, exist_ok=True)      

    if save_log:
        keep_logs(log_folder, 'log_file.log', save_log)
    
    logging.info(f"Main folder: {main_folder}")
    logging.info(f"Cache folder: {cache_dir}")
    logging.info(f"Log folder: {log_folder}")
    logging.info(f"Evaluate permutations: {eval_permutations}")
    
    if num_cores is None:
        num_cores = mp.cpu_count()
    logging.info(f"Using {num_cores} CPU cores")
    
    # Generate seeds for permutations
    if random_seed is None:
        random_seed = 0
    np.random.seed(random_seed)
    logging.info(f"Using random seed: {random_seed}")
    
    if n_permutations is not None:
        # One unique seed per permutation. default_rng's replace=False path
        # samples directly from the range, so this stays fast and light even
        # for tens of thousands of permutations -- unlike np.random.choice on
        # an explicit np.arange(0, 100000000), which materializes a
        # 100-million-element array (~800 MB, tens of seconds) just to draw a
        # handful of values. Seeding with random_seed keeps the seed list
        # fully reproducible across runs.
        permutation_seeds = np.random.default_rng(random_seed).choice(
            100000000, size=n_permutations, replace=False)
        logging.info(f"Generated {len(permutation_seeds)} permutation seeds")
    else:
        permutation_seeds = None
        logging.info("No permutations requested")
    
    # Extract func_name if evaluation is requested
    if eval_data is not None:
        if func_name is None:
            func_name = extract_func_name_from_model(create_model_func)
            logging.info(f"Detected distribution family: {func_name}")
    
    permutation_results = {}
    
    for y_val in tqdm(y_val_columns, desc="Processing y_val columns"):
        cache_file = os.path.join(cache_dir, f"{y_val}_perm_result.pkl")
        eval_cache_file = os.path.join(cache_dir, f"{y_val}_perm_eval_result.pkl")
        
        if os.path.exists(cache_file) and not force_overwrite:
            logging.info(f"Loading cached permutation result for {y_val}")
            with open(cache_file, 'rb') as f:
                perm_result = pickle.load(f)
            
            # Load cached evaluation results if they exist
            if eval_data is not None and os.path.exists(eval_cache_file):
                with open(eval_cache_file, 'rb') as f:
                    cached_eval = pickle.load(f)
                perm_result.update(cached_eval)
        else:
            logging.info(f"Processing permutation for {y_val}")
            
            # Run permutation test with evaluation
            if n_permutations is not None:
                perm_result = run_permutation_test_with_eval(create_model_func, y_val, df_train, additional_features, 
                                                           base_formula, target_formula, x_vals, 
                                                           n_permutations, num_cores, permutation_seeds,
                                                           use_multiprocessing=use_multiprocessing,
                                                           save_models=save_models,
                                                           save_dir=save_dir,
                                                           eval_data=eval_data,
                                                           affected=affected,
                                                           func_name=func_name,
                                                           eval_permutations=eval_permutations)
                
                # Cache the main permutation results (without eval_results to avoid duplication)
                main_result = {k: v for k, v in perm_result.items() if not k.startswith('eval_results')}
                with open(cache_file, 'wb') as f:
                    pickle.dump(main_result, f)
                
                # Cache evaluation results separately if any
                eval_results_to_cache = {k: v for k, v in perm_result.items() if k.startswith('eval_results')}
                if eval_results_to_cache:
                    with open(eval_cache_file, 'wb') as f:
                        pickle.dump(eval_results_to_cache, f)
                
                logging.info(f"Cached permutation results for {y_val}")
            else:
                perm_result = None
        
        if perm_result is not None:
            permutation_results[y_val] = perm_result

    # Save main permutation results
    if permutation_results:
        # Create DataFrame without eval_results columns
        permutation_data = {}
        for y_val, result in permutation_results.items():
            permutation_data[y_val] = {k: v for k, v in result.items() if not k.startswith('eval_results')}
        
        permutation_df = pd.DataFrame(permutation_data).T
        # Ensure y_val is the first column
        cols = permutation_df.columns.tolist()
        cols.insert(0, cols.pop(cols.index('y_val')))
        permutation_df = permutation_df[cols]
        permutation_df = permutation_df.reset_index(drop=True)
        permutation_df.to_csv(os.path.join(main_folder, 'permutation_results.csv'), index=False)
        logging.info(f"Saved permutation results to {os.path.join(main_folder, 'permutation_results.csv')}")

        # Process and save evaluation results if available
        eval_results = None
        permuted_eval_results = None
        
        if eval_data is not None:
            logging.info("Processing evaluation results...")
            
            if eval_permutations:
                eval_results, permuted_eval_results = process_permutation_eval_results(permutation_results, eval_permutations=True)
            else:
                eval_results = process_permutation_eval_results(permutation_results, eval_permutations=False)
            
            if eval_results:
                # Save unshuffled evaluation results
                eval_results_folder = os.path.join(main_folder, 'evaluation_results')
                os.makedirs(eval_results_folder, exist_ok=True)
                
                for y_val, eval_df in eval_results.items():
                    eval_df.to_csv(os.path.join(eval_results_folder, f'{y_val}_unshuffled_evaluation.csv'))
                
                logging.info(f"Unshuffled evaluation results saved to {eval_results_folder}")
            
            if permuted_eval_results:
                # Save permuted evaluation results summary
                permuted_eval_folder = os.path.join(main_folder, 'permuted_evaluation_results')
                os.makedirs(permuted_eval_folder, exist_ok=True)
                
                for y_val, permuted_summary in permuted_eval_results.items():
                    # Convert to DataFrame for easier saving
                    summary_rows = []
                    for metric, stats in permuted_summary.items():
                        summary_rows.append({
                            'Metric': metric,
                            'Base_Mean': stats['base_mean'],
                            'Base_Std': stats['base_std'],
                            'Target_Mean': stats['target_mean'],
                            'Target_Std': stats['target_std']
                        })
                    summary_df = pd.DataFrame(summary_rows)
                    summary_df.to_csv(os.path.join(permuted_eval_folder, f'{y_val}_permuted_evaluation_summary.csv'), index=False)
                
                logging.info(f"Permuted evaluation results saved to {permuted_eval_folder}")

        # Return results based on what was computed
        return_values = [permutation_df]
        
        if eval_results is not None:
            return_values.append(eval_results)
            
        if permuted_eval_results is not None:
            return_values.append(permuted_eval_results)
        
        return tuple(return_values) if len(return_values) > 1 else return_values[0]
    else:
        return None