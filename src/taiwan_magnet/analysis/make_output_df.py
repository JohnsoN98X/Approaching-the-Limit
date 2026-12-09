import pandas as pd

def summarize_outputs(output:dict)->pd.DataFrame:
    summary = {}

    for name, results in output.items():
        row = {}

        for param in results.params.index:
            row[param] = results.params[param]
            row[f'{param} SE'] = results.bse[param]
            row[f'{param} t-stat'] = results.tvalues[param]
            row[f'{param} p-value'] = results.pvalues[param]

        row['R-squared'] = results.rsquared
        row['Observations'] = results.nobs

        summary[name] = row

    return pd.DataFrame(summary).T