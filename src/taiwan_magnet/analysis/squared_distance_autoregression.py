import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

# Model 6.1.2
def squared_distance_autoregression(dataframes:list, names:list):
    """
    Estimates first-order quadratic autoregressive models of distance from
    the previous trading day's closing price using pooled OLS
    and two-way cluster-robust standard errors.

    Clustering is performed by stock and trading day, allowing
    dependence within stocks across time and across stocks
    within the same trading day.

    The model assumes common regression coefficients across
    stocks and does not include fixed effects.

    Parameters
    ----------
    dataframes : list of pd.DataFrame
        Panel DataFrames containing 'distance', 'distance_t1', 'sq_distance_t1',
        'stock', and 'datetime' columns, with no missing values
        in these columns.

        Lagged distances must correspond to the preceding
        five-minute observation of the same stock within
        the same trading day.

    names : list of str
        Names corresponding to each DataFrame.

    Returns
    -------
    outputs : dict
        Dictionary mapping each name to its fitted regression
        results object, including coefficients, two-way
        clustered standard errors, t-statistics, p-values,
        and other regression statistics.
    """
    
    outputs = {}

    for df, name in zip(dataframes, names):
        
        stock_clusters = pd.factorize(df['stock'])[0]

        date_clusters = pd.factorize(
            df['datetime'].dt.normalize()
        )[0]

        clusters = np.column_stack([
            stock_clusters,
            date_clusters
        ])

        print(f'Estimating {name}')
        model = smf.ols(
            formula = 'distance ~ distance_t1 + sq_distance_t1',
            data = df
        )

        results = model.fit(
            cov_type='cluster',
            cov_kwds = {'groups': clusters},
            use_t = True
        )
        outputs[name] = results

    return outputs