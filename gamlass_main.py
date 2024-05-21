import rpy2.robjects as robjects
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt
from IPython.display import display, Image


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


    def predict_all(self, test_data, verbose=False):
        """
        Predict from the fitted GAMLSS model.

        Parameters:
        - test_data (pandas.DataFrame): DataFrame containing the test data.
        - verbose (bool): Whether to print the link functions and transformations applied. Default is False.

        Returns:
        - numpy.ndarray: Predicted values for mu, sigma, nu, and tau.
        """
        with localconverter(robjects.default_converter + pandas2ri.converter):
            r_test_data = robjects.conversion.py2rpy(test_data)
            robjects.globalenv['r_test_data'] = r_test_data

            # Get the link functions for each parameter
            link_functions = robjects.r(f"""
            model <- {self.model_name}
            list(
                mu_link = model$mu.link,
                sigma_link = model$sigma.link,
                nu_link = model$nu.link,
                tau_link = model$tau.link
            )
            """)

            mu_link = link_functions['mu_link'][0]
            sigma_link = link_functions['sigma_link'][0]
            nu_link = link_functions['nu_link'][0]
            tau_link = link_functions['tau_link'][0]

            param_names = ['mu', 'sigma', 'nu', 'tau']
            link_funcs = [mu_link, sigma_link, nu_link, tau_link]

            r_code = f"""
            m_predicted <- predictAll({self.model_name},
                newdata = r_test_data,
                type = "link",
                se.fit = FALSE
            )
            
            mu_pred <- m_predicted$mu
            sigma_pred <- m_predicted$sigma
            nu_pred <- m_predicted$nu
            tau_pred <- m_predicted$tau
            
            if ("{mu_link}" != "identity") {{
                mu_pred <- switch("{mu_link}",
                    "log" = exp(mu_pred),
                    "inverse" = 1 / mu_pred,
                    "sqrt" = mu_pred^2
                )
            }}
            if ("{sigma_link}" != "identity") {{
                sigma_pred <- switch("{sigma_link}",
                    "log" = exp(sigma_pred),
                    "inverse" = 1 / sigma_pred,
                    "sqrt" = sigma_pred^2
                )
            }}
            if ("{nu_link}" != "identity") {{
                nu_pred <- switch("{nu_link}",
                    "log" = exp(nu_pred),
                    "inverse" = 1 / nu_pred,
                    "sqrt" = nu_pred^2
                )
            }}
            if ("{tau_link}" != "identity") {{
                tau_pred <- switch("{tau_link}",
                    "log" = exp(tau_pred),
                    "inverse" = 1 / tau_pred,
                    "sqrt" = tau_pred^2
                )
            }}
            
            data.frame(mu_pred, sigma_pred, nu_pred, tau_pred)
            """
            
            predictions = robjects.r(r_code)

            if verbose:
                print("Link functions:")
                for param, link_func in zip(param_names, link_funcs):
                    print(f"{param}_link: {link_func}")
                print("\nTransformations applied:")
                for param, link_func in zip(param_names, link_funcs):
                    print(f"{param}: {link_func}")

        return predictions



    def z_score(self, test_data, type='gamma'):
        """
        Calculate Z-scores for the test data.

        Parameters:
        - test_data (pandas.DataFrame): DataFrame containing the test data.
        - type (str): Distribution type, either 'gamma' or 'shash' (default: 'gamma').

        Returns:
        - numpy.ndarray: Z-scores for the test data.
        """
        predictions = self.predict_all(test_data)
        mu_pred = predictions.iloc[:, 0]
        sigma_pred = predictions.iloc[:, 1]
        nu_pred = predictions.iloc[:, 2]
        tau_pred = predictions.iloc[:, 3]

        with localconverter(robjects.default_converter + pandas2ri.converter):
            r_test_data = robjects.conversion.py2rpy(test_data)
            robjects.globalenv['r_test_data'] = r_test_data
            robjects.globalenv['mu_pred'] = robjects.FloatVector(mu_pred)
            robjects.globalenv['sigma_pred'] = robjects.FloatVector(sigma_pred)
            robjects.globalenv['nu_pred'] = robjects.FloatVector(nu_pred)
            robjects.globalenv['tau_pred'] = robjects.FloatVector(tau_pred)
        
    
            if type.lower() == 'gamma':
                r_code = f"""
                m_quantiles <- pGG(r_test_data[["{self.y_val}"]],
                    mu = mu_pred,
                    sigma = sigma_pred,
                    nu = nu_pred
                )
                z_scores <- qnorm(m_quantiles, mean = 0, sd = 1)
                z_scores
                """
            elif type.lower() == 'shash':
                robjects.globalenv['tau_pred'] = robjects.FloatVector(tau_pred)
                r_code = f"""
                m_quantiles <- pSHASHo2(r_test_data[["{self.y_val}"]],
                    mu = mu_pred,
                    sigma = sigma_pred,
                    nu = nu_pred,
                    tau = tau_pred
                )
                z_scores <- qnorm(m_quantiles, mean = 0, sd = 1)
                z_scores
                """
            else:
                raise ValueError("Invalid distribution type. Choose either 'gamma' or 'shash'.")
            
            z_scores = robjects.r(r_code)

        return np.array(z_scores)
        
    def plot_z_scores(self, data, affected=None, type='gamma'):
        """
        Plot z-scores against age with centile lines and outlier identification.

        Parameters:
        - z_scores (numpy.ndarray): Array of z-scores.
        - age (numpy.ndarray): Array of ages corresponding to the z-scores.
        - affected (numpy.ndarray, optional): Array of binary values indicating affected status.

        Returns:
        - None
        """
        s = 20
        edgecolors = 'skyblue'

        z_scores = self.z_score(data, type = type)
        age = data.loc[:,'age'].values

        # Create a scatter plot of z-scores against age
        plt.figure(figsize=(10, 6))
        plt.scatter(age, z_scores, color='blue',s=s, facecolors='none', edgecolors=edgecolors, label='Z-scores')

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

        # If affected status is provided, highlight affected individuals
        if affected is not None:
            affected_indices = np.where(affected == 1)[0]
            plt.scatter(age[affected_indices], z_scores[affected_indices], color='magenta', marker='o', s=s, label='Affected')

        plt.xlabel('Age')
        plt.ylabel('Z-score')
        plt.title('Z-scores vs. Age')
        plt.legend()
        plt.grid(True)
        plt.show()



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
    """
    Compare multiple models based on their AIC and BIC values.

    Parameters:
    - model_funcs: Variable number of model functions, each representing a different model.
    - data: The dataset used for fitting the models.

    Returns:
    - A DataFrame containing the model names, AIC, BIC, and convergence status for each model.
    - A summary of the best models based on AIC and BIC.
    """
    results = []

    for model_func in model_funcs:
        model = model_func(data)
        model_name = model.model_name
        aic = stats.AIC(robjects.r[model_name])[0]
        bic = stats.BIC(robjects.r[model_name])[0]
        converged = robjects.r[model_name].rx2('converged')[0]

        results.append({
            'Model': model_name,
            'AIC': aic,
            'BIC': bic,
            'Converged': converged
        })

    results_df = pd.DataFrame(results)
    results_df.set_index('Model', inplace=True)

    # Find the best models based on AIC and BIC
    best_aic_model = results_df['AIC'].idxmin()
    best_bic_model = results_df['BIC'].idxmin()

    # Calculate the differences in AIC and BIC from the second-best models
    aic_diff = results_df['AIC'].nsmallest(2).diff().iloc[1]
    bic_diff = results_df['BIC'].nsmallest(2).diff().iloc[1]

    # Create a summary of the best models
    summary = f"""
    Best Model based on AIC: {best_aic_model}
    Difference in AIC from the second-best model-{results_df['AIC'].nsmallest(2).index[1]} : {aic_diff:.2f}
    Difference in BIC from the second-best model-{results_df['BIC'].nsmallest(2).index[1]} : {results_df.loc[best_aic_model, 'BIC'] - results_df['BIC'].nsmallest(2).iloc[1]:.2f}
    
    Best Model based on BIC: {best_bic_model}
    Difference in BIC from the second-best model-{results_df['BIC'].nsmallest(2).index[1]}: {bic_diff:.2f}
    Difference in AIC from the second-best model-{results_df['AIC'].nsmallest(2).index[1]}: {results_df.loc[best_bic_model, 'AIC'] - results_df['AIC'].nsmallest(2).iloc[1]:.2f}
    """

    return results_df, summary