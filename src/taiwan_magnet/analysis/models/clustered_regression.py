import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

def two_way_clustered_regression(dataframes:list[pd.DataFrame], formula:str, names:list[str]):
    """
    Estimates OLS regressions using two-way cluster-robust standard
    errors, clustered by stock and trading date.

    Parameters
    ----------
    dataframes : list of pd.DataFrame
        DataFrames containing the variables specified in the regression
        formula, as well as 'stock' and 'datetime' columns, with no
        missing values in the required columns.
    formula : str
        Regression formula specified using Patsy syntax.
    names : list of str
        Names corresponding to each DataFrame, in the same order.

    Returns
    -------
    outputs : dict
        Dictionary mapping each name to its fitted regression results
        object, including estimated coefficients, two-way clustered
        standard errors, t-statistics, p-values, confidence intervals,
        and other regression statistics.
    """

    outputs = {}
    for df, name in zip(dataframes, names):
        # --- create clusters ---
        days = pd.factorize(df['datetime'].dt.date)[0]
        stocks = pd.factorize(df['stock'])[0]
        clusters = np.column_stack(
            [days, stocks]
        )

        print(f'Estimating {name}')
        model = smf.ols(
            formula = formula,
            data = df
        )

        # --- fit model ---
        results = model.fit(
            cov_type='cluster',
            cov_kwds = {'groups': clusters},
            use_t = True
        )
        outputs[name] = results

    return outputs
