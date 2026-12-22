import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

def test_clustered_stocks(dataframes:list, names:list):
    """
    Tests equality of variances across groups using OLS with
    stock-level cluster-robust standard errors.

    Parameters
    ----------
    dataframes : list of pd.DataFrame
        DataFrames containing 'sq_dev', 'group', and 'stock' columns.
    names : list of str
        Names corresponding to each DataFrame.

    Returns
    -------
    None
        Prints the F-statistic, p-value, and hypothesis test
        decision at the 5% significance level.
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

        print(f'Estimating {name}\n', '='*50)
        model = smf.ols(
            formula = 'sq_dev ~ C(group)', # compare the squared deviations
            data = df
        )

        results = model.fit(
            cov_type='cluster', # use clustered standard errors
            cov_kwds={'groups': clusters}, # set the clusters
            use_t = True
        )
        outputs[name] = results
        f_pval = results.f_pvalue
        if f_pval<=0.05:
            print('Significant Results - Reject H0')
        else:
            print('Not Signifincant Results - Not Rejecting H0')
        print(results.fvalue)
        print(results.f_pvalue)
        print()
    return outputs