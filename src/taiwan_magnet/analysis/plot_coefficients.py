import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['font.family'] = 'Times New Roman'
import seaborn as sns



def plot_coefficients(outputs:dict, scoeffs:pd.DataFrame, title:str=None):
    """
    Plots fully standardized regression coefficients and their 95%
    confidence intervals across multiple fitted regression models.

    Coefficients are colored according to their statistical significance
    at the 5% significance level. Each model is displayed in a separate
    subplot with shared axes to facilitate comparison.

    Parameters
    ----------
    outputs : dict
        Dictionary mapping model names to fitted regression results objects.
    scoeffs : pd.DataFrame
        DataFrame containing fully standardized regression coefficients,
        with coefficient names as the index and columns named
        '{name}_fully_standardized' for each model.
    title : str, optional
        Overall figure title. Defaults to None.

    Returns
    -------
    None
        Displays the coefficient plots without returning an object.
    """

    # --- Save 'outputs' keys ---
    names = list(outputs.keys())

    # --- Extract standardized params, pvalues and confidence intervals ---
    params, pvalues = {}, {}
    lower_ci, upper_ci = {}, {}

    for name in names:
        params[name] = scoeffs[f'{name}_fully_standardized'].dropna()
        pvalues[name] = outputs[name].pvalues.loc[params[name].index]

        x = outputs[name].model.data.orig_exog[params[name].index]
        y = outputs[name].model.endog

        scale = x.std() / y.std(ddof=1)

        ci = outputs[name].conf_int().loc[params[name].index]
        lower_ci[name] = ci[0] * scale
        upper_ci[name] = ci[1] * scale

    fig, ax = plt.subplots(1, len(names), figsize=(12,6),
                           dpi=200, sharex=True, sharey=True)
    ax = np.atleast_1d(ax)

    for i, name in enumerate(names):
        ax[i].scatter(x=params[name].values,
                      y=params[name].index,
                      c=np.where(pvalues[name]<=0.05, 'green', 'red'),
                      zorder=2)

        ax[i].hlines(y=list(params[name].index),
                     xmin=list(lower_ci[name].values),
                     xmax=list(upper_ci[name].values),
                     color=np.where(pvalues[name]<=0.05, 'green', 'red'))

        ax[i].axvline(0, ls='--', color='k', zorder=0)
        ax[i].grid(ls='--', alpha=.7, zorder=0)
        ax[i].set_title(name, size=16)
        ax[i].set_xlabel('Fully Standardized Coefficients')

        # --- create legend ---
        ax[i].scatter([], [], color='green', label='Significant')
        ax[i].scatter([], [], color='red', label='Not Significant')
        ax[i].legend(edgecolor='k')

    if title:
        fig.suptitle(title, size=20)

    sns.despine()
    plt.tight_layout()
    plt.show()