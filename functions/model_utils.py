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
from gamlass_main import compare_models_and_save
import multiprocessing as mp
from tqdm import tqdm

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
            # If the file doesn't exist, we don't need to do anything
            pass

        # Create the necessary directories for the log file
        os.makedirs(os.path.dirname(log_file), exist_ok=True)

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)

        # Add the file handler to the logger
        logger.addHandler(file_handler)

def run_models(create_model_func, y_val, df_train, additional_features, base_formula, target_formula, 
               x_vals=['age', 'sex', 'site'], log_folder=None, save_log=False, save_models=False, save_dir=None):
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

    # Compare the models and save if requested
    results_df, summary = compare_models_and_save(model_base_func, model_target_func, 
                                                                 data=df_subset, 
                                                                 save_models=save_models, 
                                                                 save_dir=save_dir)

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


# Reason to define this function separately is because we are using multiprocessing and we need to make sure that the function is
# pikcleable. The issue comes from our main function "model_func" being nested inside "create_model_func" which make it not pickleable as
# "Nested functions are not picklable by default"
def run_models_wrapper(args):
    y_val, df_train, additional_features, base_formula, target_formula, x_vals, log_folder, save_log, create_model_func, cache_dir, force_overwrite, save_models = args
    
    cache_file = os.path.join(cache_dir, f"{y_val}_result.pkl")
    save_dir = os.path.join(cache_dir, 'saved_models')
    
    if os.path.exists(cache_file) and not force_overwrite:
        logging.info(f"Loading cached result for {y_val}")
        with open(cache_file, 'rb') as f:
            return pickle.load(f)
    else:
        if save_models:
            os.makedirs(save_dir, exist_ok=True)        
        result = run_models(create_model_func, y_val, df_train, additional_features, base_formula, target_formula, 
                            x_vals, log_folder, save_log, save_models, save_dir)
        
        os.makedirs(cache_dir, exist_ok=True)

        with open(cache_file, 'wb') as f:
            pickle.dump(result, f)
        
        logging.info(f"Cached result for {y_val}")
        return result


def run_parallel_models(create_model_func, y_val_columns, df_train, additional_features, base_formula, target_formula, 
                        x_vals=['age', 'sex', 'site'], main_folder=None, save_log=True, 
                        num_cores=None, force_overwrite=False, save_models=False, use_multiprocessing=True):
    """
    Run GAMLSS models in parallel or sequentially for multiple outcome variables and compile results.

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
    - use_multiprocessing (bool): If True, use multiprocessing; if False, use a for loop.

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
        
    logging.info(f"Using {'multiprocessing' if use_multiprocessing else 'for loop'} for processing")
    if use_multiprocessing:
        logging.info(f"Using {num_cores} cores for multiprocessing")

    # Check which y_vals are already processed
    processed_y_vals = [y_val for y_val in y_val_columns 
                        if os.path.exists(os.path.join(cache_dir, f"{y_val}_result.pkl")) and not force_overwrite]
    
    to_process_y_vals = [y_val for y_val in y_val_columns if y_val not in processed_y_vals]

    logging.info(f"Skipping {len(processed_y_vals)} already processed y_vals")
    logging.info(f"Processing {len(to_process_y_vals)} y_vals")

    if use_multiprocessing:
        with mp.Pool(processes=num_cores) as pool:
            args = [(y_val, df_train, additional_features, base_formula, target_formula, x_vals, log_folder, save_log, create_model_func, cache_dir, force_overwrite, save_models) for y_val in to_process_y_vals]
            new_results = pool.map(run_models_wrapper, args)
    else:
        new_results = []
        for y_val in tqdm(to_process_y_vals, desc="Processing y_vals"):
            result = run_models_wrapper((y_val, df_train, additional_features, base_formula, target_formula, x_vals, log_folder, save_log, create_model_func, cache_dir, force_overwrite, save_models))
            new_results.append(result)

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




############ Permutation Code ####################
import traceback
import time
'''
def run_single_permutation(args):
    create_model_func, y_val, permuted_data, x_vals_extended, base_formula, target_formula, seed = args
    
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

        logging.info(f"Fitting base model for {y_val} with seed {seed}")
        m_base = model_base_func(permuted_data)
        logging.info(f"Base model fitted successfully for {y_val} with seed {seed}")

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

        logging.info(f"Fitting target model for {y_val} with seed {seed}")
        m_target = model_target_func(permuted_data)
        logging.info(f"Target model fitted successfully for {y_val} with seed {seed}")

        # Calculate AIC, BIC, and check convergence
        logging.info(f"Calculating metrics for {y_val} with seed {seed}")
        result = {
            'seed': seed,
            'AIC_target': stats.AIC(robjects.r[m_target.model_name])[0],
            'AIC_base': stats.AIC(robjects.r[m_base.model_name])[0],
            'BIC_target': stats.BIC(robjects.r[m_target.model_name])[0],
            'BIC_base': stats.BIC(robjects.r[m_base.model_name])[0],
            'Converged_target': robjects.r[m_target.model_name].rx2('converged')[0],
            'Converged_base': robjects.r[m_base.model_name].rx2('converged')[0]
        }
        
        end_time = time.time()
        logging.info(f"Permutation completed successfully for {y_val} with seed {seed}. Time taken: {end_time - start_time:.2f} seconds")
        return result

    except Exception as e:
        end_time = time.time()
        logging.error(f"Error in permutation for {y_val} with seed {seed}. Time taken: {end_time - start_time:.2f} seconds")
        logging.error(f"Error details: {str(e)}")
        logging.error(f"Traceback: {traceback.format_exc()}")
        return None



def run_permutation_test(create_model_func, y_val, df_train, additional_features, base_formula, target_formula, 
                         x_vals, n_permutations, num_cores, permutation_seeds):
    
    logging.info(f"Starting permutation test for {y_val} with {n_permutations} permutations")

    # Ensure additional_features is a list
    if isinstance(additional_features, str):
        additional_features = [additional_features]

    x_vals_extended = x_vals + additional_features

    # Fit unshuffled models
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

    m_base_unshuffled = model_base_unshuffled(df_train)
    m_target_unshuffled = model_target_unshuffled(df_train)

    aic_target_unshuffled = stats.AIC(robjects.r[m_target_unshuffled.model_name])[0]
    aic_base_unshuffled = stats.AIC(robjects.r[m_base_unshuffled.model_name])[0]
    bic_target_unshuffled = stats.BIC(robjects.r[m_target_unshuffled.model_name])[0]
    bic_base_unshuffled = stats.BIC(robjects.r[m_base_unshuffled.model_name])[0]
    aic_diff_unshuffled = aic_base_unshuffled - aic_target_unshuffled
    bic_diff_unshuffled = bic_base_unshuffled - bic_target_unshuffled

    # Prepare permuted datasets
    permuted_datasets = []
    for seed in permutation_seeds[:n_permutations]:
        np.random.seed(seed)
        permuted_data = df_train.copy()
        permuted_data[y_val] = np.random.permutation(df_train[y_val])
        permuted_datasets.append(permuted_data)

    # Run permutations
    with mp.Pool(processes=num_cores) as pool:
        args_list = [(create_model_func, y_val, data, x_vals_extended, base_formula, target_formula, seed) 
                     for data, seed in zip(permuted_datasets, permutation_seeds[:n_permutations])]
        results = pool.map(run_single_permutation, args_list)

    # Filter out None results (failed permutations)
    valid_results = [result for result in results if result is not None]

    # Process results
    if valid_results:
        permutation_df = pd.DataFrame(valid_results)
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
            'Convergence Rate': [convergence_rate_target, convergence_rate_base]
        }
    else:
        perm_result = None
        logging.warning(f"No valid permutations for {y_val}")

    # Clean up R environment
    for feature_name in additional_features:
        robjects.r(f"rm({str(feature_name)})")

    logging.info(f"Permutation test completed for {y_val}. Successful permutations: {len(valid_results)}/{n_permutations}")

    return perm_result


    
def run_models_with_permutation(create_model_func, y_val_columns, df_train, additional_features, base_formula, target_formula, 
                                x_vals=['age', 'sex', 'site'], main_folder=None, save_log=True, 
                                num_cores=None, force_overwrite=False, n_permutations=None, random_seed=None):
    
    # Set up logging and directories
    if main_folder is None:
        main_folder = 'results'
    main_folder = os.path.abspath(main_folder)
    cache_folder = os.path.join(main_folder, 'cache')
    log_folder = os.path.join(main_folder, 'logs')

    for folder in [main_folder, cache_folder, log_folder]:
        if not os.path.exists(folder):
            os.makedirs(folder)

    if save_log:
        log_file = os.path.join(log_folder, 'model_run.log')
        logging.basicConfig(filename=log_file, level=logging.INFO, 
                            format='%(asctime)s - %(levelname)s - %(message)s')
    
    logging.info(f"Main folder: {main_folder}")
    logging.info(f"Cache folder: {cache_folder}")
    logging.info(f"Log folder: {log_folder}")
    
    if num_cores is None:
        num_cores = mp.cpu_count()
    logging.info(f"Using {num_cores} CPU cores")
    
    # Generate seeds for permutations
    if random_seed is None:
        random_seed = 0
    np.random.seed(random_seed)
    logging.info(f"Using random seed: {random_seed}")
    
    if n_permutations is not None:
        permutation_seeds = np.random.randint(0, 100000, size=n_permutations)
        logging.info(f"Generated {n_permutations} permutation seeds")
    else:
        permutation_seeds = None
        logging.info("No permutations requested")
    
    results = []
    permutation_results = {}
    
    for y_val in tqdm(y_val_columns, desc="Processing y_val columns"):
        cache_file = os.path.join(cache_folder, f"{y_val}_result.pkl")
        
        if os.path.exists(cache_file) and not force_overwrite:
            logging.info(f"Loading cached result for {y_val}")
            with open(cache_file, 'rb') as f:
                result, perm_result = pickle.load(f)
        else:
            logging.info(f"Processing {y_val}")
            
            # Run main models
            result = run_models(create_model_func, y_val, df_train, additional_features, base_formula, target_formula, 
                                x_vals, log_folder, save_log)
            
            # Run permutation test if requested
            if n_permutations is not None:
                perm_result = run_permutation_test(create_model_func, y_val, df_train, additional_features, 
                                                   base_formula, target_formula, x_vals, 
                                                   n_permutations, num_cores, permutation_seeds)
            else:
                perm_result = None
            
            # Cache the results
            with open(cache_file, 'wb') as f:
                pickle.dump((result, perm_result), f)
            
            logging.info(f"Cached results for {y_val}")
        
        results.append(result)
        if perm_result is not None:
            permutation_results[y_val] = perm_result
    
    # Create final DataFrames
    comparison_df = pd.DataFrame([r['results_df'].iloc[0] for r in results])
    comparison_df['y_val'] = [r['y_val'] for r in results]
    comparison_df = comparison_df.set_index('y_val')
    
    # Save results
    comparison_df.to_csv(os.path.join(main_folder, 'comparison_df.csv'))
    logging.info(f"Saved comparison results to {os.path.join(main_folder, 'comparison_df.csv')}")
    
    if permutation_results:
        permutation_df = pd.DataFrame(permutation_results).T
        permutation_df = permutation_df.reset_index().rename(columns={'index': 'y_val'})
        permutation_df.to_csv(os.path.join(main_folder, 'permutation_results.csv'), index=False)
        logging.info(f"Saved permutation results to {os.path.join(main_folder, 'permutation_results.csv')}")
    
    return comparison_df, permutation_df if permutation_results else None
