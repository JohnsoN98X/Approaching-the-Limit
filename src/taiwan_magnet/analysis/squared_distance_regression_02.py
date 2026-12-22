import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

def run_squared_distance_regression(dataframes:list, names:list):
    """
    Estimates quadratic OLS regressions of squared return deviations
    on distance from the previous trading day's closing price and
    its squared term, using stock-level cluster-robust standard errors.

    Parameters
    ----------
    dataframes : list of pd.DataFrame
        DataFrames containing 'sq_dev', 'distance', 'sq_distance',
        and 'stock' columns.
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
        model2 = smf.ols(
                formula = 'sq_dev ~ distance + sq_distance',
                data = df
            )

        results = model2.fit(
                cov_type='cluster',
                cov_kwds={'groups': clusters},
                use_t=True
            )
        outputs[name] = results

    return outputs