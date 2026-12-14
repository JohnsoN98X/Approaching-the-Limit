from statsmodels.tsa.stattools import acf, pacf, adfuller, kpss
from joblib import Parallel, delayed
import warnings
from statsmodels.tools.sm_exceptions import InterpolationWarning
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=InterpolationWarning)



def test_stationarity(groups, columns, n_jobs=2):

    adf_results = {col: [] for col in columns}
    kpss_results = {col: [] for col in columns}

    def process_group(group):
        results = []
        for col in columns:
            series = group[col].dropna()
            if len(series) < 20 or series.nunique() == 1:
                continue
            _, adf_pval, *_ = adfuller(
                series, maxlag=3, autolag=None
            )
            _, kpss_pval, *_ = kpss(
                series, nlags=3
            )
            results.append((
                col,
                int(adf_pval < 0.05),
                int(kpss_pval >= 0.05)
            ))
        return results

    parallel_results = Parallel(
        n_jobs=n_jobs,
        return_as="generator"
    )(
        delayed(process_group)(group)
        for _, group in groups
    )

    for results in parallel_results:
        for col, adf_result, kpss_result in results:
            adf_results[col].append(adf_result)
            kpss_results[col].append(kpss_result)

    return adf_results, kpss_results