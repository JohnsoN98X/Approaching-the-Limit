import pandas as pd
import statsmodels.formula.api as smf

def run_clustered_stocks(dataframes:list, names:list):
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
        print(f'Estimating {name}\n', '='*50)
        model = smf.ols(
            formula = 'sq_dev ~ C(group)', # compare the squared deviations
            data = df
        )

        results = model.fit(
            cov_type='cluster', # use clustered standard errors
            cov_kwds={'groups': df['stock']}, # set the clusters
            use_t = True
        )
        outputs[name] = results.summary()
        f_pval = results.f_pvalue
        if f_pval<=0.05:
            print('Significant Results - Reject H0')
        else:
            print('Not Signifincant Results - Not Rejecting H0')
        print(results.fvalue)
        print(results.f_pvalue)
        print()
        return outputs