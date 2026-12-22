import pandas as pd
from statsmodels.regression.linear_model import RegressionResultsWrapper

def standard_coefficients(x:pd.DataFrame, y:pd.Series,
                          output:RegressionResultsWrapper, name:str='')->pd.DataFrame:
    """
    Calculates semi-standardized and fully standardized regression
    coefficients from fitted regression results.

    Parameters
    ----------
    x : pd.DataFrame
        Explanatory variables to be standardized. Column names must
        match the corresponding coefficient names in the regression
        results.

    y : pd.Series
        Dependent variable. Must have a non-zero standard deviation.

    output : RegressionResultsWrapper
        Fitted statsmodels regression results containing the
        original estimated coefficients.

    name : str, default ''
        Model name used as a prefix for the output column names.

    Returns
    -------
    result : pd.DataFrame
        DataFrame indexed by explanatory variable names, containing
        two columns:

        - Semi-standardized coefficients: change in the dependent
        variable in its original units associated with a one
        standard deviation increase in the explanatory variable.

        - Fully standardized coefficients: change in the dependent
        variable in standard deviation units associated with a
        one standard deviation increase in the explanatory variable.

    Notes
    -----
    Both x and y must contain the same observations used to estimate
    the regression model.

    The coefficients are transformed without re-estimating the model.
    All effects are interpreted holding other explanatory variables
    constant.
    """

    if isinstance(y, pd.DataFrame):
        y = y.squeeze()

    x_std = x.std()
    y_std = y.std()

    params = output.params
    semi_standardized = params[x_std.index] * x_std
    fully_standardized = params[x_std.index] * x_std / y_std

    result = pd.DataFrame({
        f'{name}_semi_standardized': semi_standardized,
        f'{name}_fully_standardized': fully_standardized
    })

    return result