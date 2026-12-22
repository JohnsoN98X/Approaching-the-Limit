import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

def returns_squared_distance_regression(dataframes:list, names:list):
    """
    Estimates quadratic OLS regressions of returns on lagged distance
    from the previous trading day's closing price and its squared term,
    using stock-level cluster-robust standard errors.

    Parameters
    ----------
    dataframes : list of pd.DataFrame
        DataFrames containing 'returns', 'distance_t1',
        'sq_distance_t1', and 'stock' columns, with no missing
        values in these columns.
    names : list of str
        Names corresponding to each DataFrame.

    Returns
    -------
    outputs : dict
        Dictionary mapping each name to its fitted regression
        results object, including coefficients, clustered standard
        errors, p-values, and other regression statistics.
    """
    outputs = {}

    for df, name in zip(dataframes, names):
        stock_clusters = pd.factorize(
            df['stock']
        )[0]

        date_clusters = pd.factorize(
            df['datetime'].dt.normalize()
        )[0]

        clusters = np.column_stack([
            stock_clusters,
            date_clusters
        ])

        print(f'Estimating {name}')
        model_04 = smf.ols(
            formula = 'returns ~ distance_t1 + sq_distance_t1',
            data = df
        )

        results = model_04.fit(
            cov_type='cluster',
            cov_kwds = {'groups': clusters},
            use_t = True
        )
        outputs[name] = results

    return outputs