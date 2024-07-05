import rpy2.robjects as robjects
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr
from rpy2.rinterface_lib.callbacks import logger as rpy2_logger
from rpy2.rinterface_lib import callbacks
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt
from IPython.display import display, Image
import logging
import traceback
import sys

gamlss = importr('gamlss')
base = importr('base')
stats = importr('stats')
utils = importr('utils')
grdevices = importr('grDevices')


class Gamlss:
    def __init__(self, model_name, x_vals, y_val):
        self.model_name = model_name
        self.x_vals = x_vals
        self.y_val = y_val

    def fit(self, r_code, data):
        """
        Fit a GAMLSS model using the provided R code.

        Parameters:
        - r_code (str): R code as a string, defining the model formula and other arguments.
        - data (pandas.DataFrame): DataFrame containing the data for fitting the model.

        Returns:
        - None
        """
        with localconverter(robjects.default_converter + pandas2ri.converter):
            r_data = robjects.conversion.py2rpy(data)
            robjects.globalenv['r_data'] = r_data
            robjects.r(r_code.format(model_name=self.model_name, y_val=self.y_val, x_vals=self.x_vals))
        
        # robjects.r('rm(r_data)')




    def predict_all(self, test_data, transform=True, verbose=False):
        """
        Predict from the fitted GAMLSS model.

        Parameters:
        - test_data (pandas.DataFrame): DataFrame containing the test data.
        - transform (bool): Whether to apply transformations. Default is True.
        - verbose (bool): Whether to print the model summary, link functions and transformations applied. Default is False.

        Returns:
        - numpy.ndarray: Predicted values for the available parameters (mu, sigma, nu, and tau).
        """

        import io
        from contextlib import redirect_stdout, redirect_stderr
        # Response apply the transformation internally and link does not
        type_val = "response" if transform else "link"

        with localconverter(robjects.default_converter + pandas2ri.converter):
            r_test_data = robjects.conversion.py2rpy(test_data)
            robjects.globalenv['r_test_data'] = r_test_data

            # Suppress R output
            captured_output = io.StringIO()
            with redirect_stdout(captured_output), redirect_stderr(captured_output):
                # Get the available parameters from the fitted model
                available_params = robjects.r(f"""
                    model <- {self.model_name}
                    model$parameters
                """)

                param_names = list(available_params)
                link_funcs = []

                r_code = f"""
                    m_predicted <- predictAll({self.model_name}, newdata = r_test_data, type = "{type_val}", se.fit = FALSE)
                """

                for param in param_names:
                    link_func = robjects.r(f"""
                        model <- {self.model_name}
                        model${param}.link
                    """)[0]
                    link_funcs.append(link_func)

                    r_code += f"""
                        {param}_pred <- m_predicted${param}
                    """

                r_code += f"""
                    data.frame({', '.join(f'{param}_pred' for param in param_names)})
                """

                predictions = robjects.r(r_code)

            # Print verbose information if requested
            if verbose:
                print("Model summary:")
                summary = robjects.r(f"capture.output(summary({self.model_name}))")
                for line in summary:
                    print(line)
                
                print("\nLink functions:")
                for param, link_func in zip(param_names, link_funcs):
                    print(f"{param}_link: {link_func}")

                print("\nTransformations applied:" if transform else "\nNo transformations applied.")

            # Remove the assigned variables
            robjects.r('rm(r_test_data)')

            return predictions

    def z_score(self, test_data, func_name='SHASH'):
        """
        Calculate Z-scores for the test data.

        Parameters:
        - test_data (pandas.DataFrame): DataFrame containing the test data.
        - func_name (str): Distribution type (default is SHASH)

        Returns:
        - numpy.ndarray: Z-scores for the test data.
        """

        func_name = 'p' + func_name
        predictions = self.predict_all(test_data, transform=True)
        param_names = predictions.columns
        
        with localconverter(robjects.default_converter + pandas2ri.converter):
            r_test_data = robjects.conversion.py2rpy(test_data)
            robjects.globalenv['r_test_data'] = r_test_data

            for param in param_names:
                param_pred = predictions[param].values
                robjects.globalenv[f'{param}'] = robjects.FloatVector(param_pred)
            
            param_names_clean = [name.replace('_pred', '') for name in param_names]
            param_inputs = ", ".join([f"{param} = {param}_pred" for param in param_names_clean])

            r_code = f"""
            m_quantiles <- {func_name}(r_test_data[["{self.y_val}"]], {param_inputs})

            z_scores <- qnorm(m_quantiles, mean = 0, sd = 1)
            z_scores
            """
            # Capture and suppress the R output
            z_scores = robjects.r(r_code)


        # Remove the assigned variables
        robjects.r('rm(r_test_data)')
        for param in param_names:
            robjects.r(f'rm({param})')

        return np.array(z_scores)

    def plot_z_scores(self, data, affected=None , func_name='SHASH'):
        """
        Plot z-scores against age with centile lines and outlier identification.

        Parameters:
        - data (pandas.DataFrame): DataFrame containing the test data.
        - affected (numpy.ndarray, optional): Array of binary values indicating affected status.
        - func_name (str): Distribution type (default is SHASH)

        Returns:
        - None
        """

        s = 20
        edgecolors = 'skyblue'

        z_scores = self.z_score(data, func_name=func_name)
        age = data.loc[:, 'age'].values

        # Create a scatter plot of z-scores against age
        plt.figure(figsize=(10, 6))
        plt.scatter(age, z_scores, color='blue', s=s, facecolors='none', edgecolors=edgecolors, label='Z-scores')

        # Add centile lines
        centiles = [2.5, 50, 97.5]
        colors = ['red', 'green', 'red']
        labels = ['2.5th Percentile', '50th Percentile', '97.5th Percentile']
        for centile, color, label in zip(centiles, colors, labels):
            centile_value = norm.ppf(centile / 100)
            plt.axhline(centile_value, color=color, linestyle='--', label=label)

        # Identify and highlight outliers
        outlier_indices = np.where((z_scores > 1.96) | (z_scores < -1.96))[0]
        plt.scatter(age[outlier_indices], z_scores[outlier_indices], color='red', marker='x', s=s, label='Outliers')

        # If affected status is provided, highlight affected individuals with different colors
        if affected is not None:
            unique_labels = affected.unique()
            color_map = plt.cm.get_cmap('tab10', len(unique_labels))
            for i, label in enumerate(unique_labels):
                if label != 'None':
                    label_indices = np.where(affected == label)[0]
                    color = color_map(i)
                    plt.scatter(age[label_indices], z_scores[label_indices], color=color, marker='o', s=50,
                                label=label, alpha=0.5)

        plt.xlabel('Age')
        plt.ylabel('Z-score')
        plt.title('Z-scores vs. Age')
        plt.legend(bbox_to_anchor=(1,1))
        plt.grid(True)
        plt.show()


    def centiles(self, test_data, centile_list=[2.5, 50, 97.5], func_name='SHASH'):
        """
        Calculate centiles for the test data.

        Parameters:
        - test_data (pandas.DataFrame): DataFrame containing the test data.
        - centile_list (list): List of centiles to calculate (default is [2.5, 50, 97.5]).
        - func_name (str): Distribution type (default is SHASH)

        Returns:
        - numpy.ndarray: Centile values for the test data.
        """

        func_name = 'q' + func_name
        predictions = self.predict_all(test_data, transform=True)
        param_names = predictions.columns
        
        with localconverter(robjects.default_converter + pandas2ri.converter):
            r_test_data = robjects.conversion.py2rpy(test_data)
            robjects.globalenv['r_test_data'] = r_test_data

            for param in param_names:
                param_pred = predictions[param].values
                robjects.globalenv[f'{param}'] = robjects.FloatVector(param_pred)
            
            param_names_clean = [name.replace('_pred', '') for name in param_names]
            param_inputs = ", ".join([f"{param} = {param}_pred" for param in param_names_clean])

            r_code = f"""
            centiles <- sapply(c({','.join(map(str, [c/100 for c in centile_list]))}), function(p) {{
                {func_name}(p, {param_inputs})
            }})
            centiles
            """
            centiles = robjects.r(r_code)

        # Remove the assigned variables
        robjects.r('rm(r_test_data)')
        for param in param_names:
            robjects.r(f'rm({param})')

        return np.array(centiles)

    def plot_centiles(self, data, affected=None, centile_list=[2.5, 50, 97.5], func_name='SHASH'):
        """
        Plot centiles against age with Z-score lines and outlier identification.

        Parameters:
        - data (pandas.DataFrame): DataFrame containing the test data.
        - affected (numpy.ndarray, optional): Array of binary values indicating affected status.
        - centile_list (list): List of centiles to plot (default is [2.5, 50, 97.5]).
        - func_name (str): Distribution type (default is SHASH)

        Returns:
        - None
        """

        s = 20
        edgecolors = 'skyblue'

        centile_values = self.centiles(data, centile_list=centile_list, func_name=func_name)
        age = data.loc[:, 'age'].values

        
        # Create a scatter plot of centiles against age
        plt.figure(figsize=(10, 6))
        plt.scatter(age, data[self.y_val].values, color='blue', s=s, facecolors='none', edgecolors=edgecolors, label='Data')

        print(f"centile values: {centile_values.shape}" )
        print(f"Centile list: {centile_list}")

        '''
        # Plot centile lines
        for i in range(len(centile_list)):
            plt.plot(age, centile_values[:,i], color='orange', linestyle='-', label=f'{centile_list[i]}th Centile')

        # Identify and highlight outliers
        z_scores = self.z_score(data, func_name='pSHASH')
        outlier_indices = np.where((z_scores > 1.96) | (z_scores < -1.96))[0]
        plt.scatter(age[outlier_indices], data[self.y_val].values[outlier_indices], color='red', marker='x', s=s, label='Outliers')

        # If affected status is provided, highlight affected individuals
        if affected is not None:
            affected_indices = np.where(affected == 1)[0]
            plt.scatter(age[affected_indices], data[self.y_val].values[affected_indices], color='magenta', marker='o', s=50, label='Affected', alpha=0.5)

        plt.xlabel('Age')
        plt.ylabel(self.y_val)
        plt.title('Centiles vs. Age')
        plt.legend(bbox_to_anchor=(1,1))
        plt.grid(True)
        plt.show()
        '''
        return age, data[self.y_val].values, centile_values, centile_list
        
    ########## Used for plotting

    def get_fitted_values(self):
        model = robjects.r[self.model_name]
        fitted_values = model.rx2('mu.fv')
        return pandas2ri.rpy2py(fitted_values)

    def get_residuals(self):
        model = robjects.r[self.model_name]
        residuals = model.rx2('residuals')
        return pandas2ri.rpy2py(residuals)
    
    def get_qq_data(self):
        model = robjects.r[self.model_name]
        residuals = model.rx2('residuals')
        residuals_py = pandas2ri.rpy2py(residuals)
        n = len(residuals_py)
        theoretical_quantiles = norm.ppf(np.arange(1, n + 1) / (n + 1))
        sample_quantiles = np.sort(residuals_py)
        qq_data = pd.DataFrame({
            'theoretical_quantiles': theoretical_quantiles,
            'sample_quantiles': sample_quantiles
        })
        return qq_data
    
    def get_density_data(self):
        model = robjects.r[self.model_name]
        residuals = model.rx2('residuals')
        residuals_py = pandas2ri.rpy2py(residuals)
        kde = gaussian_kde(residuals_py, bw_method='silverman')
        quantile_residuals = np.linspace(min(residuals_py), max(residuals_py), 100)
        density = kde(quantile_residuals)
        density_data = pd.DataFrame({
            'quantile_residuals': quantile_residuals,
            'density': density
        })
        return density_data, residuals_py
    
    # Diagnostic plot
    def gamlss_diagnostic_plot(self):

        # Initialize an R graphics device
        grdevices.png(file="plot.png", width=600, height=400)
        # Plot the diagnostic plots
        base.plot(robjects.r[self.model_name])

        # Close the graphics device
        grdevices.dev_off()

        # Display the generated plot in the notebook
        display(Image(filename='plot.png'))

    def plot_diagnostics(self):
        fitted_values = self.get_fitted_values()
        residuals = self.get_residuals()
        qq_data = self.get_qq_data()
        density_data, residuals_py = self.get_density_data()
        plt.ion()
        fig, axs = plt.subplots(2, 2, figsize=(10, 6))
        s = 20
        edgecolors = 'skyblue'

        # Plot against fitted values
        ax = axs[0, 0]
        ax.scatter(fitted_values, residuals, s=s, facecolors='none', edgecolors=edgecolors)
        ax.set_xlabel("Fitted Values")
        ax.set_ylabel("Residuals")
        ax.set_title("Against Fitted Values")

        # Plot Against Index
        ax = axs[0, 1]
        ax.scatter(range(len(residuals)), residuals, s=s, facecolors='none', edgecolors=edgecolors)
        ax.set_xlabel("Index")
        ax.set_ylabel("Residuals")
        ax.set_title("Against Index")

        # Plot density estimate
        ax = axs[1, 0]
        ax.plot(density_data["quantile_residuals"], density_data["density"])
        ax.scatter(residuals_py, np.zeros_like(residuals_py), s=s, facecolors='none', edgecolors=edgecolors)
        ax.set_xlabel("Quantile Residuals")
        ax.set_ylabel("Density")
        ax.set_title("Density Estimate")

        # Plot Q-Q plot
        ax = axs[1, 1]
        ax.scatter(qq_data["theoretical_quantiles"], qq_data["sample_quantiles"], s=s, facecolors='none', edgecolors=edgecolors)
        ax.plot(qq_data["theoretical_quantiles"], qq_data["theoretical_quantiles"], color='red', linestyle='--')
        ax.set_xlabel("Theoretical Quantiles")
        ax.set_ylabel("Sample Quantiles")
        ax.set_title("Normal Q-Q Plot")

        fig.suptitle("Diagnostic Plots")
        fig.tight_layout()

        plt.show()
        print(base.plot(robjects.r[self.model_name])[0][0])




######### Permutation testing

def permutation_test(m_target_func, m_base_func, data, target_var, n_permutations=1000):
    # Create a DataFrame to store the permutation results
    permutation_results = pd.DataFrame(columns=['AIC_target', 'AIC_base', 'BIC_target', 'BIC_base',
                                                'Converged_target', 'Converged_base'])
    
    # Fit the original target model
    m_target = m_target_func(data)
    
    # Fit the original base model
    m_base = m_base_func(data)
    
    # Perform permutations
    for i in range(n_permutations):
        # Permute the target variable
        permuted_target = np.random.permutation(data[target_var])
        permuted_data = data.copy()
        permuted_data[target_var] = permuted_target
        
        # Fit the target model with permuted data
        m_target_permuted = m_target_func(permuted_data)
        
        # Fit the base model with permuted data
        m_base_permuted = m_base_func(permuted_data)
        
        # Store the permutation results
        permutation_results.loc[i] = [
            stats.AIC(robjects.r[m_target_permuted.model_name])[0],
            stats.AIC(robjects.r[m_base_permuted.model_name])[0],
            stats.BIC(robjects.r[m_target_permuted.model_name])[0],
            stats.BIC(robjects.r[m_base_permuted.model_name])[0],
            robjects.r[m_target_permuted.model_name].rx2('converged')[0],
            robjects.r[m_base_permuted.model_name].rx2('converged')[0]
        ]
    
    # Calculate the real differences in AIC and BIC
    real_diff_aic = stats.AIC(robjects.r[m_target.model_name])[0] - stats.AIC(robjects.r[m_base.model_name])[0]
    real_diff_bic = stats.BIC(robjects.r[m_target.model_name])[0] - stats.BIC(robjects.r[m_base.model_name])[0]
    
    # Calculate the permutation differences in AIC and BIC
    permutation_diff_aic = permutation_results['AIC_target'] - permutation_results['AIC_base']
    permutation_diff_bic = permutation_results['BIC_target'] - permutation_results['BIC_base']
    
    # Calculate the p-values: In a non-parametric fashion
    p_value_aic = np.mean(permutation_diff_aic >= real_diff_aic)
    p_value_bic = np.mean(permutation_diff_bic >= real_diff_bic)
    
    # Calculate the convergence rates
    convergence_rate_target = np.mean(permutation_results['Converged_target'])
    convergence_rate_base = np.mean(permutation_results['Converged_base'])
    
    # Create a summary DataFrame
    summary_df = pd.DataFrame({
        'Model': ['Target', 'Base'],
        'AIC': [stats.AIC(robjects.r[m_target.model_name])[0], stats.AIC(robjects.r[m_base.model_name])[0]],
        'BIC': [stats.BIC(robjects.r[m_target.model_name])[0], stats.BIC(robjects.r[m_base.model_name])[0]],
        'P-value (AIC)': [p_value_aic, np.nan],
        'P-value (BIC)': [p_value_bic, np.nan],
        'Convergence Rate': [convergence_rate_target, convergence_rate_base]
    })
    
    return summary_df, permutation_results

def compare_models(*model_funcs, data):
    results = []

    for model_func in model_funcs:
        model = model_func(data)
        model_name = model.model_name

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




def permutation_test(m_target_func, m_base_func, data, target_var, n_permutations=1000):
    # Create a DataFrame to store the permutation results
    permutation_results = pd.DataFrame(columns=['AIC_target', 'AIC_base', 'BIC_target', 'BIC_base',
                                                'Converged_target', 'Converged_base'])
    
    # Fit the original target model
    m_target = m_target_func(data)
    
    # Fit the original base model
    m_base = m_base_func(data)
    
    # Perform permutations
    for i in range(n_permutations):
        # Permute the target variable
        permuted_target = np.random.permutation(data[target_var])
        permuted_data = data.copy()
        permuted_data[target_var] = permuted_target
        
        # Fit the target model with permuted data
        m_target_permuted = m_target_func(permuted_data)
        
        # Fit the base model with permuted data
        m_base_permuted = m_base_func(permuted_data)
        
        # Store the permutation results
        permutation_results.loc[i] = [
            stats.AIC(robjects.r[m_target_permuted.model_name])[0],
            stats.AIC(robjects.r[m_base_permuted.model_name])[0],
            stats.BIC(robjects.r[m_target_permuted.model_name])[0],
            stats.BIC(robjects.r[m_base_permuted.model_name])[0],
            robjects.r[m_target_permuted.model_name].rx2('converged')[0],
            robjects.r[m_base_permuted.model_name].rx2('converged')[0]
        ]
    
    # Calculate the real differences in AIC and BIC
    real_diff_aic = stats.AIC(robjects.r[m_target.model_name])[0] - stats.AIC(robjects.r[m_base.model_name])[0]
    real_diff_bic = stats.BIC(robjects.r[m_target.model_name])[0] - stats.BIC(robjects.r[m_base.model_name])[0]
    
    # Calculate the permutation differences in AIC and BIC
    permutation_diff_aic = permutation_results['AIC_target'] - permutation_results['AIC_base']
    permutation_diff_bic = permutation_results['BIC_target'] - permutation_results['BIC_base']
    
    # Calculate the p-values: In a non-parametric fashion
    p_value_aic = np.mean(permutation_diff_aic >= real_diff_aic)
    p_value_bic = np.mean(permutation_diff_bic >= real_diff_bic)
    
    # Calculate the convergence rates
    convergence_rate_target = np.mean(permutation_results['Converged_target'])
    convergence_rate_base = np.mean(permutation_results['Converged_base'])
    
    # Create a summary DataFrame
    summary_df = pd.DataFrame({
        'Model': ['Target', 'Base'],
        'Unshuffled AIC_target': Here it should be robjects.r[m_target.model_name])[0]
        'Unshuffled AIC_base': Here it should be robjects.r[m_base.model_name])[0]
        'Unshuffled AIC_diff': Here it should be real_diff_aic
        'Unshuffed BIC_diff':Here it should be real_diff_bic
        'Permuted AIC_diff: list of all permuted results we stored in permutation_results
        'Permuted BIC_diff': list of all permuted results we stored in permutation_results
        'P-value (AIC)': p_value_aic
        'P-value (BIC)': p_value_bic
        'Convergence Rate':a single list or tuple [convergence_rate_target, convergence_rate_base]
    })
    
    return summary_df, permutation_results