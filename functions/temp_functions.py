
# def run_single_permutation(args):
#     create_model_func, y_val, df_train, additional_features, base_formula, target_formula, x_vals, seed = args
    
#     logging.info(f"Starting permutation for {y_val} with seed {seed}")
#     np.random.seed(seed)
    
#     # Permute the target variable
#     permuted_data = df_train.copy()
#     permuted_data[y_val] = np.random.permutation(df_train[y_val])
    
#     logging.info(f"Data permuted for {y_val}")

#     # Ensure additional_features is a list
#     if isinstance(additional_features, str):
#         additional_features = [additional_features]

#     x_vals_extended = x_vals + additional_features
    
#     # Create base model
#     logging.info(f"Creating base model for {y_val}")
#     model_base_func = create_model_func(
#         model_name=f'model_{y_val}_base_perm_{seed}',
#         x_vals=x_vals_extended,
#         y_val=y_val,
#         mu_formula=base_formula['mu_formula'],
#         sigma_formula=base_formula['sigma_formula'],
#         nu_formula=base_formula['nu_formula'],
#         tau_formula=base_formula['tau_formula']
#     )

#     # Fit base model
#     logging.info(f"Fitting base model for {y_val}")
#     try:
#         m_base = model_base_func(permuted_data)
#         logging.info(f"Base model fitted successfully for {y_val}")
#     except Exception as e:
#         logging.error(f"Error fitting base model for {y_val}: {str(e)}")
#         return None

#     # Create target model
#     logging.info(f"Creating target model for {y_val}")
#     model_target_func = create_model_func(
#         model_name=f'model_{y_val}_target_perm_{seed}',
#         x_vals=x_vals_extended,
#         y_val=y_val,
#         mu_formula=target_formula['mu_formula'],
#         sigma_formula=target_formula['sigma_formula'],
#         nu_formula=target_formula['nu_formula'],
#         tau_formula=target_formula['tau_formula']
#     )

#     # Fit target model
#     logging.info(f"Fitting target model for {y_val}")
#     try:
#         m_target = model_target_func(permuted_data)
#         logging.info(f"Target model fitted successfully for {y_val}")
#     except Exception as e:
#         logging.error(f"Error fitting target model for {y_val}: {str(e)}")
#         return None

#     # Calculate AIC and BIC
#     logging.info(f"Calculating AIC and BIC for {y_val}")
#     try:
#         aic_base = stats.AIC(robjects.r[m_base.model_name])[0]
#         aic_target = stats.AIC(robjects.r[m_target.model_name])[0]
#         bic_base = stats.BIC(robjects.r[m_base.model_name])[0]
#         bic_target = stats.BIC(robjects.r[m_target.model_name])[0]
#         logging.info(f"AIC and BIC calculated successfully for {y_val}")
#     except Exception as e:
#         logging.error(f"Error calculating AIC or BIC for {y_val}: {str(e)}")
#         return None

#     # Check convergence
#     logging.info(f"Checking convergence for {y_val}")
#     try:
#         converged_base = robjects.r[m_base.model_name].rx2('converged')[0]
#         converged_target = robjects.r[m_target.model_name].rx2('converged')[0]
#         logging.info(f"Convergence checked successfully for {y_val}")
#     except Exception as e:
#         logging.error(f"Error checking convergence for {y_val}: {str(e)}")
#         return None

#     # Prepare and return results
#     result = {
#         'y_val': y_val,
#         'seed': seed,
#         'AIC_target': aic_target,
#         'AIC_base': aic_base,
#         'BIC_target': bic_target,
#         'BIC_base': bic_base,
#         'Converged_target': converged_target,
#         'Converged_base': converged_base
#     }
    
#     logging.info(f"Permutation completed successfully for {y_val} with seed {seed}")
#     return result

# def run_permutation_test(create_model_func, y_val, df_train, additional_features, base_formula, target_formula, 
#                          x_vals, n_permutations, num_cores, permutation_seeds):
    
#     logging.info(f"Starting permutation test for {y_val} with {n_permutations} permutations")
    
#     results = []
#     for i, seed in enumerate(permutation_seeds[:n_permutations]):
#         logging.info(f"Running permutation {i+1}/{n_permutations} for {y_val}")
#         args = (create_model_func, y_val, df_train, additional_features, base_formula, target_formula, x_vals, seed)
#         result = run_single_permutation(args)
#         if result is not None:
#             results.append(result)
#         logging.info(f"Completed permutation {i+1}/{n_permutations} for {y_val}")
    
#     logging.info(f"Permutation test completed for {y_val}. Successful permutations: {len(results)}/{n_permutations}")
#     return pd.DataFrame(results)

# def run_models_with_permutation(create_model_func, y_val_columns, df_train, additional_features, base_formula, target_formula, 
#                                 x_vals=['age', 'sex', 'site'], main_folder=None, save_log=True, 
#                                 num_cores=None, force_overwrite=False, n_permutations=None, random_seed=None):
    
#     # Set up logging and directories
#     if main_folder is None:
#         main_folder = 'results'
#     main_folder = os.path.abspath(main_folder)
#     cache_folder = os.path.join(main_folder, 'cache')
#     log_folder = os.path.join(main_folder, 'logs')

#     for folder in [main_folder, cache_folder, log_folder]:
#         if not os.path.exists(folder):
#             os.makedirs(folder)

#     if save_log:
#         log_file = os.path.join(log_folder, 'model_run.log')
#         logging.basicConfig(filename=log_file, level=logging.INFO, 
#                             format='%(asctime)s - %(levelname)s - %(message)s')
    
#     logging.info(f"Main folder: {main_folder}")
#     logging.info(f"Cache folder: {cache_folder}")
#     logging.info(f"Log folder: {log_folder}")
    
#     if num_cores is None:
#         num_cores = mp.cpu_count()
#     logging.info(f"Using {num_cores} CPU cores")
    
#     # Generate seeds for permutations
#     if random_seed is None:
#         random_seed = 0
#     np.random.seed(random_seed)
#     logging.info(f"Using random seed: {random_seed}")
    
#     if n_permutations is not None:
#         permutation_seeds = np.random.randint(0, 100000, size=n_permutations)
#         logging.info(f"Generated {n_permutations} permutation seeds")
#     else:
#         permutation_seeds = None
#         logging.info("No permutations requested")
    

#     results = []
#     permutation_results = {}
    
#     for y_val in tqdm(y_val_columns, desc="Processing y_val columns"):
#         cache_file = os.path.join(cache_folder, f"{y_val}_result.pkl")
        
#         if os.path.exists(cache_file) and not force_overwrite:
#             logging.info(f"Loading cached result for {y_val}")
#             with open(cache_file, 'rb') as f:
#                 result, perm_result = pickle.load(f)
#         else:
#             logging.info(f"Processing {y_val}")
            
#             # Run main models
#             result = run_models(create_model_func, y_val, df_train, additional_features, base_formula, target_formula, 
#                                 x_vals, log_folder, save_log)
            
#             # Extract AIC and BIC for unshuffled data
#             aic_target = result['results_df'].loc[f'model_{y_val}_target', 'AIC']
#             aic_base = result['results_df'].loc[f'model_{y_val}_base', 'AIC']
#             bic_target = result['results_df'].loc[f'model_{y_val}_target', 'BIC']
#             bic_base = result['results_df'].loc[f'model_{y_val}_base', 'BIC']
#             aic_diff = aic_base - aic_target
#             bic_diff = bic_base - bic_target

#             # Run permutation test if requested
#             if n_permutations is not None:
#                 permutation_results_list = run_permutation_test(create_model_func, y_val, df_train, additional_features, 
#                                                                 base_formula, target_formula, x_vals, 
#                                                                 n_permutations, num_cores, permutation_seeds)
                
#                 permutation_df = pd.DataFrame(permutation_results_list)
#                 if not permutation_df.empty:
#                     permutation_diff_aic = permutation_df['AIC_target'] - permutation_df['AIC_base']
#                     permutation_diff_bic = permutation_df['BIC_target'] - permutation_df['BIC_base']
                    
#                     p_value_aic = np.mean(permutation_diff_aic >= aic_diff)
#                     p_value_bic = np.mean(permutation_diff_bic >= bic_diff)
                    
#                     convergence_rate_target = np.mean(permutation_df['Converged_target'])
#                     convergence_rate_base = np.mean(permutation_df['Converged_base'])
                    
#                     perm_result = {
#                         'y_val': y_val,
#                         'Unshuffled AIC_target': aic_target,
#                         'Unshuffled AIC_base': aic_base,
#                         'Unshuffled AIC_diff': aic_diff,
#                         'Unshuffled BIC_diff': bic_diff,
#                         'Permuted AIC_diff': list(permutation_diff_aic),
#                         'Permuted BIC_diff': list(permutation_diff_bic),
#                         'P-value (AIC)': p_value_aic,
#                         'P-value (BIC)': p_value_bic,
#                         'Convergence Rate': [convergence_rate_target, convergence_rate_base]
#                     }
#                 else:
#                     perm_result = None
#                     logging.warning(f"No valid permutations for {y_val}")
#             else:
#                 perm_result = None
            
#             # Cache the results
#             with open(cache_file, 'wb') as f:
#                 pickle.dump((result, perm_result), f)
            
#             logging.info(f"Cached results for {y_val}")
        
#         results.append(result)
#         if perm_result is not None:  # Changed this line
#             permutation_results[y_val] = perm_result
        
#     # Create final DataFrames
#     comparison_df = pd.DataFrame([r['results_df'].iloc[0] for r in results])
#     comparison_df['y_val'] = [r['y_val'] for r in results]
#     comparison_df = comparison_df.set_index('y_val')
    
#     # Save results
#     comparison_df.to_csv(os.path.join(main_folder, 'comparison_df.csv'))
#     logging.info(f"Saved comparison results to {os.path.join(main_folder, 'comparison_df.csv')}")
    
#     if permutation_results:
#         permutation_results = pd.DataFrame(permutation_results).T
#         permutation_results = permutation_results.reset_index(drop=True)
#         with open(os.path.join(main_folder, 'permutation_results.pkl'), 'wb') as f:
#             pickle.dump(permutation_results, f)
#         logging.info(f"Saved permutation results to {os.path.join(main_folder, 'permutation_results.pkl')}")
    
#     return comparison_df, permutation_results















#     @classmethod
#     def load_model(cls, file_path):
#         """
#         Load a GAMLSS model from a file using R's readRDS function.
        
#         Parameters:
#         - file_path (str): Path to the saved model file.
        
#         Returns:
#         - Gamlss: A new Gamlss instance with the loaded model.
#         """
#         # Ensure the file has .rds extension
#         if not file_path.endswith('.rds'):
#             file_path += '.rds'

#         # Load the model
#         r_code = f"""
#         loaded_model <- readRDS("{file_path}")
#         model_name <- deparse(substitute(loaded_model))
#         assign(model_name, loaded_model)
#         """
#         robjects.r(r_code)

#         model_name = robjects.r('model_name')[0]
        
#         # Extract the formula
#         formula = stats.formula(robjects.r[model_name])
        
#         # Extract y_val and x_vals from the formula
#         all_vars = robjects.r(f"all.vars({formula})")
#         y_val = str(all_vars[0])
#         x_vals = [str(var) for var in all_vars[1:]]

#         # Create a new Gamlss instance
#         model = cls(model_name, x_vals, y_val)
        
#         # Store the loaded R model object in the Gamlss instance
#         model.r_model = robjects.r[model_name]

#         print(f"Model loaded from {file_path}")
#         return model



# """
# import multiprocessing as mp
# from functools import partial
# import numpy as np
# import pandas as pd
# import logging
# import os
# import pickle
# from tqdm import tqdm

# def run_models_wrapper(args):
#     y_val, df_train, create_model_func, additional_features, base_formula, target_formula, x_vals, n_permutations, permutation_seeds, cache_folder, force_overwrite = args
    
#     cache_file = os.path.join(cache_folder, f"{y_val}_result.pkl")
    
#     if os.path.exists(cache_file) and not force_overwrite:
#         logging.info(f"Loading cached result for {y_val}")
#         with open(cache_file, 'rb') as f:
#             return pickle.load(f)
    
#     logging.info(f"Processing {y_val}")
    
#     # Ensure additional_features is a list
#     if isinstance(additional_features, str):
#         additional_features = [additional_features]
    
#     x_vals_extended = x_vals + additional_features
    
#     # Run main models
#     model_base = create_model_func(
#         model_name=f'model_{y_val}_base',
#         x_vals=x_vals_extended,
#         y_val=y_val,
#         mu_formula=base_formula['mu_formula'],
#         sigma_formula=base_formula['sigma_formula'],
#         nu_formula=base_formula['nu_formula'],
#         tau_formula=base_formula['tau_formula']
#     )
    
#     model_target = create_model_func(
#         model_name=f'model_{y_val}_target',
#         x_vals=x_vals_extended,
#         y_val=y_val,
#         mu_formula=target_formula['mu_formula'],
#         sigma_formula=target_formula['sigma_formula'],
#         nu_formula=target_formula['nu_formula'],
#         tau_formula=target_formula['tau_formula']
#     )
    
#     m_base = model_base(df_train)
#     m_target = model_target(df_train)
    
#     aic_base = stats.AIC(robjects.r[m_base.model_name])[0]
#     aic_target = stats.AIC(robjects.r[m_target.model_name])[0]
#     bic_base = stats.BIC(robjects.r[m_base.model_name])[0]
#     bic_target = stats.BIC(robjects.r[m_target.model_name])[0]
#     converged_base = robjects.r[m_base.model_name].rx2('converged')[0]
#     converged_target = robjects.r[m_target.model_name].rx2('converged')[0]
    
#     result = {
#         'y_val': y_val,
#         'results_df': pd.DataFrame({
#             'Model': [f'model_{y_val}_base', f'model_{y_val}_target'],
#             'AIC': [aic_base, aic_target],
#             'BIC': [bic_base, bic_target],
#             'Converged': [converged_base, converged_target]
#         }).set_index('Model')
#     }
    
#     # Run permutation test if requested
#     if n_permutations is not None:
#         perm_result = run_permutation_test(create_model_func, y_val, df_train, additional_features, 
#                                            base_formula, target_formula, x_vals, 
#                                            n_permutations, permutation_seeds)
#     else:
#         perm_result = None
    
#     # Cache the results
#     with open(cache_file, 'wb') as f:
#         pickle.dump((result, perm_result), f)
    
#     logging.info(f"Cached results for {y_val}")
    
#     return result, perm_result

# def run_permutation_test(create_model_func, y_val, df_train, additional_features, base_formula, target_formula, 
#                          x_vals, n_permutations, permutation_seeds):
#     logging.info(f"Starting permutation test for {y_val} with {n_permutations} permutations")
    
#     x_vals_extended = x_vals + additional_features
    
#     # Fit unshuffled models
#     model_base_unshuffled = create_model_func(
#         model_name=f'model_{y_val}_base_unshuffled',
#         x_vals=x_vals_extended,
#         y_val=y_val,
#         mu_formula=base_formula['mu_formula'],
#         sigma_formula=base_formula['sigma_formula'],
#         nu_formula=base_formula['nu_formula'],
#         tau_formula=base_formula['tau_formula']
#     )
    
#     model_target_unshuffled = create_model_func(
#         model_name=f'model_{y_val}_target_unshuffled',
#         x_vals=x_vals_extended,
#         y_val=y_val,
#         mu_formula=target_formula['mu_formula'],
#         sigma_formula=target_formula['sigma_formula'],
#         nu_formula=target_formula['nu_formula'],
#         tau_formula=target_formula['tau_formula']
#     )
    
#     m_base_unshuffled = model_base_unshuffled(df_train)
#     m_target_unshuffled = model_target_unshuffled(df_train)
    
#     aic_target_unshuffled = stats.AIC(robjects.r[m_target_unshuffled.model_name])[0]
#     aic_base_unshuffled = stats.AIC(robjects.r[m_base_unshuffled.model_name])[0]
#     bic_target_unshuffled = stats.BIC(robjects.r[m_target_unshuffled.model_name])[0]
#     bic_base_unshuffled = stats.BIC(robjects.r[m_base_unshuffled.model_name])[0]
#     aic_diff_unshuffled = aic_base_unshuffled - aic_target_unshuffled
#     bic_diff_unshuffled = bic_base_unshuffled - bic_target_unshuffled
    
#     permutation_results = []
#     for seed in permutation_seeds[:n_permutations]:
#         np.random.seed(seed)
#         permuted_data = df_train.copy()
#         permuted_data[y_val] = np.random.permutation(df_train[y_val])
        
#         m_base_perm = model_base_unshuffled(permuted_data)
#         m_target_perm = model_target_unshuffled(permuted_data)
        
#         aic_base_perm = stats.AIC(robjects.r[m_base_perm.model_name])[0]
#         aic_target_perm = stats.AIC(robjects.r[m_target_perm.model_name])[0]
#         bic_base_perm = stats.BIC(robjects.r[m_base_perm.model_name])[0]
#         bic_target_perm = stats.BIC(robjects.r[m_target_perm.model_name])[0]
        
#         permutation_results.append({
#             'seed': seed,
#             'AIC_diff': aic_base_perm - aic_target_perm,
#             'BIC_diff': bic_base_perm - bic_target_perm,
#             'Converged_base': robjects.r[m_base_perm.model_name].rx2('converged')[0],
#             'Converged_target': robjects.r[m_target_perm.model_name].rx2('converged')[0]
#         })
    
#     permutation_df = pd.DataFrame(permutation_results)
    
#     p_value_aic = np.mean(permutation_df['AIC_diff'] >= aic_diff_unshuffled)
#     p_value_bic = np.mean(permutation_df['BIC_diff'] >= bic_diff_unshuffled)
    
#     convergence_rate_target = np.mean(permutation_df['Converged_target'])
#     convergence_rate_base = np.mean(permutation_df['Converged_base'])
    
#     perm_result = {
#         'y_val': y_val,
#         'Unshuffled AIC_target': aic_target_unshuffled,
#         'Unshuffled AIC_base': aic_base_unshuffled,
#         'Unshuffled AIC_diff': aic_diff_unshuffled,
#         'Unshuffled BIC_diff': bic_diff_unshuffled,
#         'Permuted AIC_diff': list(permutation_df['AIC_diff']),
#         'Permuted BIC_diff': list(permutation_df['BIC_diff']),
#         'P-value (AIC)': p_value_aic,
#         'P-value (BIC)': p_value_bic,
#         'Convergence Rate': [convergence_rate_target, convergence_rate_base]
#     }
    
#     logging.info(f"Permutation test completed for {y_val}")
    
#     return perm_result


# def run_models_with_permutation(create_model_func, y_val_columns, df_train, additional_features, base_formula, target_formula, 
#                                 x_vals=['age', 'sex', 'site'], main_folder=None, save_log=True, 
#                                 num_cores=None, force_overwrite=False, n_permutations=None, random_seed=None):
    
#     # Set up logging and directories
#     if main_folder is None:
#         main_folder = 'results'
#     main_folder = os.path.abspath(main_folder)
#     cache_folder = os.path.join(main_folder, 'cache')
#     log_folder = os.path.join(main_folder, 'logs')
    
#     for folder in [main_folder, cache_folder, log_folder]:
#         if not os.path.exists(folder):
#             os.makedirs(folder)
    
#     if save_log:
#         log_file = os.path.join(log_folder, 'model_run.log')
#         logging.basicConfig(filename=log_file, level=logging.INFO, 
#                             format='%(asctime)s - %(levelname)s - %(message)s')
    
#     logging.info(f"Main folder: {main_folder}")
#     logging.info(f"Cache folder: {cache_folder}")
#     logging.info(f"Log folder: {log_folder}")
    
#     if num_cores is None:
#         num_cores = mp.cpu_count()
#     logging.info(f"Using {num_cores} CPU cores")
    
#     # Generate seeds for permutations
#     if random_seed is None:
#         random_seed = 0
#     np.random.seed(random_seed)
#     logging.info(f"Using random seed: {random_seed}")
    
#     if n_permutations is not None:
#         permutation_seeds = np.random.randint(0, 100000, size=n_permutations)
#         logging.info(f"Generated {n_permutations} permutation seeds")
#     else:
#         permutation_seeds = None
#         logging.info("No permutations requested")
    
#     # Prepare arguments for multiprocessing
#     args_list = [(y_val, df_train, create_model_func, additional_features, base_formula, target_formula, 
#                   x_vals, n_permutations, permutation_seeds, cache_folder, force_overwrite) 
#                  for y_val in y_val_columns]
    
#     # Run models in parallel
#     with mp.Pool(processes=num_cores) as pool:
#         results = list(tqdm(pool.imap(run_models_wrapper, args_list), 
#                             total=len(y_val_columns), desc="Processing y_val columns"))
    
#     # Separate results and permutation results
#     model_results, perm_results = zip(*results)
    
#     # Create comparison DataFrame
#     comparison_df = pd.DataFrame([r['results_df'].iloc[0] for r in model_results])
#     comparison_df['y_val'] = [r['y_val'] for r in model_results]
#     comparison_df = comparison_df.set_index('y_val')
    
#     # Save comparison results
#     comparison_df.to_csv(os.path.join(main_folder, 'comparison_df.csv'))
#     logging.info(f"Saved comparison results to {os.path.join(main_folder, 'comparison_df.csv')}")
    
#     # Process permutation results if available
#     if any(perm_results):
#         permutation_df = pd.DataFrame([r for r in perm_results if r is not None])
#         permutation_df.to_csv(os.path.join(main_folder, 'permutation_results.csv'), index=False)
#         logging.info(f"Saved permutation results to {os.path.join(main_folder, 'permutation_results.csv')}")
#     else:
#         permutation_df = None
    
#     return comparison_df, permutation_df
# """




#     def evaluate1(self, test_data, train_data, func_name='SHASH'):
#         """
#         Calculate the six GAMLSS evaluation metrics for model assessment using Python libraries.
        
#         Parameters:
#         - test_data (pandas.DataFrame): DataFrame containing the test data.
#         - train_data (pandas.DataFrame): DataFrame containing the training data.
#         - func_name (str): Distribution type (default is SHASH)
        
#         Returns:
#         - pandas.DataFrame: DataFrame containing the six evaluation metrics
#         """
#         import numpy as np
#         import pandas as pd
#         from scipy import stats
#         from scipy.special import logsumexp
#         import warnings
        
#         # Get predictions and z-scores
#         predictions = self.predict_all(test_data, train_data, transform=True)
#         param_names = predictions.columns
#         z_scores = self.z_score(test_data, train_data, func_name)
        
#         # Remove any NaN or infinite values
#         valid_mask = np.isfinite(z_scores)
#         if not np.all(valid_mask):
#             warnings.warn(f"Removing {np.sum(~valid_mask)} non-finite z-scores")
#             z_scores = z_scores[valid_mask]
#             if len(z_scores) < 10:
#                 raise ValueError("Too few valid z-scores remaining for evaluation")
        
#         n = len(z_scores)
        
#         # 1. Z-scores statistics
#         z_mean = np.mean(z_scores)
#         z_sd = np.std(z_scores, ddof=1)  # Sample standard deviation
        
#         # 2. Calculate logarithmic score using scipy distributions where possible
#         logscore = self._calculate_log_score(test_data, predictions, func_name, z_scores)
        
#         # 3. Calculate skewness and kurtosis using scipy
#         # scipy.stats.skew uses bias-corrected formula by default
#         skewness = stats.skew(z_scores, bias=False, nan_policy='raise')
        
#         # scipy.stats.kurtosis returns excess kurtosis by default (subtract 3 from normal kurtosis)
#         kurtosis = stats.kurtosis(z_scores, bias=False, fisher=True, nan_policy='raise')
        
#         # 4. Normality test using the most appropriate method
#         normality_stat = self._calculate_normality_test(z_scores)
        
#         # Create results DataFrame
#         results = pd.DataFrame({
#             'Metric': ['Z_Scores_Mean', 'Z_Scores_SD', 'Logarithmic_Score', 
#                     'Skewness', 'Kurtosis', 'Normality_Test_Statistic'],
#             'Value': [z_mean, z_sd, logscore, skewness, kurtosis, normality_stat]
#         })
        
#         return results

#     def _calculate_log_score(self, test_data, predictions, func_name, z_scores):
#         """
#         Calculate logarithmic score using scipy distributions where possible,
#         fallback to R for specialized GAMLSS distributions.
#         """
#         import numpy as np
#         import warnings
#         from scipy import stats
        
#         y_values = test_data[self.y_val].values
        
#         # Map common GAMLSS distributions to scipy equivalents
#         scipy_map = {
#             'NO': 'norm',
#             'GA': 'gamma', 
#             'EXP': 'expon',
#             'WEI': 'weibull_min',
#             'LO': 'logistic',
#             'TF': 't',
#             'BE': 'beta',
#             'LOGNO': 'lognorm',
#             'NBI': 'nbinom'
#         }
        
#         if func_name in scipy_map:
#             try:
#                 log_densities = self._scipy_log_density(y_values, predictions, scipy_map[func_name])
#             except Exception as e:
#                 warnings.warn(f"Scipy calculation failed: {e}. Using R fallback.")
#                 log_densities = self._r_log_density(test_data, predictions, func_name)
#         else:
#             # Use R for specialized GAMLSS distributions
#             log_densities = self._r_log_density(test_data, predictions, func_name)
        
#         # Apply censoring for extreme values (more conservative approach)
#         log_densities_censored = log_densities.copy()
#         extreme_mask = np.abs(z_scores) > 2.326348  # 99th percentile
        
#         if np.any(extreme_mask):
#             # Use a less harsh penalty: 1st percentile instead of fixed log(0.02)
#             penalty = np.percentile(log_densities[~extreme_mask], 1)
#             log_densities_censored[extreme_mask] = penalty
            
#         return np.mean(log_densities_censored)

#     def _scipy_log_density(self, y_values, predictions, dist_name):
#         """Calculate log densities using scipy distributions."""
#         import numpy as np
#         from scipy import stats
        
#         param_names = predictions.columns
        
#         # Extract parameters (remove '_pred' suffix)
#         params = {}
#         for col in param_names:
#             param_key = col.replace('_pred', '')
#             params[param_key] = predictions[col].values
        
#         # Map parameters to scipy distribution parameters
#         if dist_name == 'norm':
#             # Normal: loc=mu, scale=sigma
#             dist = stats.norm(loc=params.get('mu', 0), 
#                             scale=params.get('sigma', 1))
#         elif dist_name == 'gamma':
#             # Gamma: a=shape, scale=scale (gamlss uses mu, sigma parameterization)
#             # Convert from GAMLSS parameterization if needed
#             mu = params.get('mu', 1)
#             sigma = params.get('sigma', 1)
#             scale = mu * sigma**2
#             a = mu / scale
#             dist = stats.gamma(a=a, scale=scale)
#         elif dist_name == 'logistic':
#             # Logistic: loc=mu, scale=sigma
#             dist = stats.logistic(loc=params.get('mu', 0), 
#                                 scale=params.get('sigma', 1))
#         elif dist_name == 'expon':
#             # Exponential: scale=1/rate
#             mu = params.get('mu', 1)
#             dist = stats.expon(scale=mu)
#         elif dist_name == 'lognorm':
#             # Log-normal: s=sigma, scale=exp(mu)
#             mu = params.get('mu', 0)
#             sigma = params.get('sigma', 1)
#             dist = stats.lognorm(s=sigma, scale=np.exp(mu))
#         elif dist_name == 'beta':
#             # Beta: a=alpha, b=beta
#             mu = params.get('mu', 0.5)
#             sigma = params.get('sigma', 1)
#             # Convert from mean-precision to alpha-beta parameterization
#             alpha = mu * sigma
#             beta = (1 - mu) * sigma
#             dist = stats.beta(a=alpha, b=beta)
#         else:
#             raise ValueError(f"Scipy mapping not implemented for {dist_name}")
        
#         return dist.logpdf(y_values)

#     def _r_log_density(self, test_data, predictions, func_name):
#         """Fallback to R for calculating log densities of specialized distributions."""
#         import io
#         from contextlib import redirect_stdout, redirect_stderr
        
#         param_names = predictions.columns
#         train_data_name = f"{self.model_name}_traindata_eval"
#         test_data_name = f"{self.model_name}_newdata_eval"
        
#         with localconverter(robjects.default_converter + pandas2ri.converter):
#             # Only pass necessary data to R
#             test_data_subset = test_data[[self.y_val]].copy()
#             r_test_data = robjects.conversion.py2rpy(test_data_subset)
#             robjects.globalenv[test_data_name] = r_test_data
            
#             # Set parameters for R calculations
#             for param in param_names:
#                 param_pred = predictions[param].values
#                 robjects.globalenv[f'{param}'] = robjects.FloatVector(param_pred)
            
#             param_names_clean = [name.replace('_pred', '') for name in param_names]
#             param_inputs = ", ".join([f"{param} = {param}_pred" for param in param_names_clean])
            
#             # Suppress R output
#             captured_output = io.StringIO()
#             with redirect_stdout(captured_output), redirect_stderr(captured_output):
#                 r_code = f"""
#                 if (!require(gamlss.dist, quietly = TRUE)) {{
#                     stop("Package 'gamlss.dist' is required")
#                 }}
                
#                 log_densities <- d{func_name}({test_data_name}${self.y_val}, {param_inputs}, log=TRUE)
#                 log_densities
#                 """
                
#                 r_code = re.sub(r'\by\b', self.y_val, r_code)
#                 log_densities_r = robjects.r(r_code)
        
#         # Clean up R environment
#         robjects.r(f'rm({test_data_name})')
#         for param in param_names:
#             robjects.r(f'rm({param})')
        
#         return np.array(log_densities_r)

#     def _calculate_normality_test(self, z_scores):
#         """Calculate the most appropriate normality test statistic."""
#         import numpy as np
#         from scipy import stats
        
#         n = len(z_scores)
        
#         if n <= 5000:
#             # Use Shapiro-Wilk for smaller samples
#             try:
#                 stat, _ = stats.shapiro(z_scores)
#                 return stat
#             except:
#                 # Fallback to Anderson-Darling
#                 stat, _, _ = stats.anderson(z_scores, dist='norm')
#                 return stat
#         else:
#             # For large samples, use Anderson-Darling test
#             try:
#                 stat, critical_values, significance_level = stats.anderson(z_scores, dist='norm')
#                 return stat
#             except:
#                 # Final fallback: use a subsample for Shapiro-Wilk
#                 np.random.seed(123)  # For reproducibility
#                 subsample = np.random.choice(z_scores, size=5000, replace=False)
#                 stat, _ = stats.shapiro(subsample)
#                 return stat

