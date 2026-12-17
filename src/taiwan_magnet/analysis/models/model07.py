import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

def model07_multivariable(dataframes:list[pd.DataFrame], names:list[str]):
    """
    Estimates multiple linear regression models using OLS with two-way
    clustered standard errors by stock and trading date.

    Parameters
    ----------
    dataframes : list[pd.DataFrame]
        DataFrames containing the dependent variable (returns),
        lagged distance, lagged returns, control variables,
        stock identifiers, and trading timestamps.
        Variables used for estimation and clustering must not
        contain missing values.

    names : list[str]
        Names corresponding to the DataFrames, used to identify
        the regression results.

    Returns
    -------
    outputs : dict
        Dictionary containing fitted regression results, where keys
        are model names and values are statsmodels regression
        results objects.
    """
    
    outputs = {}

    for df, name in zip(dataframes, names):

        days = pd.factorize(df['datetime'].dt.date)[0]
        stocks = pd.factorize(df['stock'])[0]
        clusters = np.column_stack(
            [days, stocks]
        )

        print(f'Estimating {name}')
        model = smf.ols(
            formula = 'returns ~ distance_t1 + returns_t1 + range + ln_rvol + vrr + I + rstd_12',
            data = df
        )

        results = model.fit(
            cov_type='cluster',
            cov_kwds = {'groups': clusters},
            use_t = True
        )
        outputs[name] = results

    return outputs