
# Approaching the Limit

**Intraday market dynamics near the daily price limit on the Taiwan Stock Exchange**  
*Independent research | Working paper | December 2026*

Do daily price limits attract prices? Under the "magnet effect" hypothesis, traders rush to trade as the price approaches the limit and push it further towards it. This project tests the hypothesis on 5-minute data for 344 Taiwanese stocks (May 2023 – November 2026), under the 10% limit.

**[Read the paper (PDF)](Approaching_the_Limit_Part_1.pdf)**

## Main findings

- **No evidence of a magnet effect near the limits.** As the price approaches the limit, the expected 5-minute return tends to shift away from it, also after controlling for the previous return, volume, volatility and liquidity.
- **The estimated effect is small.** The return models explain less than 2% of the variation in returns. Part of the rejection pattern may be mechanical.
- **Volatility and volume are non-linear in the distance.** Both rise as the price moves away from the previous close, peak before the limit, and then decline.
- **The previous return is the strongest explanatory variable**, reflecting short-term reversal.

![Predicted RMS deviation of returns by distance](figures/nb04_model_v3_rms_deviation.png)

## Method

- Mean and standard deviation of the next 5-minute return by distance from the previous close.
- OLS regressions, separately above and below the previous close.
- Standard errors clustered by stock and trading day.
- All explanatory variables use only information available before the return.

## Repository structure

| Path | Content |
|---|---|
| `src/taiwan_magnet/` | Data pipeline and analysis functions |
| `notebooks/01`–`03` | Data cleaning, missing values, price limit violations |
| `notebooks/04` | Returns and volatility by distance |
| `notebooks/05` | Multivariable models of returns and volume |
| `figures/` | Figures of the paper, and the scripts that create them |
| `Approaching_the_Limit_Part_1.pdf` | The working paper |
| `sample_stocks.csv` | Original stock universe and final sample membership |

## Running the project

Requires Python 3.12 and a [Fugle](https://developer.fugle.tw/) API key. The market data is not included in the repository.

```powershell
pip install -e ".[dev]"
$env:FUGLE_API_KEY = "your-key"
python run_pipeline.py
```

Then run the notebooks in order. To redraw the figures of the paper:

```powershell
python figures/scripts/nb04_figures.py
python figures/scripts/nb05_figures.py
```

The original sample covers May 23, 2023 to November 16, 2026. The original stock universe and final sample membership are documented in `sample_stocks.csv`. Rerunning the pipeline may produce a different sample because the download date and available stocks may change. The notebooks require a machine with a large amount of memory.

## Limitations

- The stock list includes only stocks listed when the data were downloaded (survivorship bias).
- The previous close is used as a proxy for the official reference price.
- The results are statistical associations, not causal effects, and do not account for trading costs.

## Feedback and discussion

Critical feedback on the methodology, statistical inference,
interpretation of the results, and reproducibility is welcome.

Particularly relevant is the distinction between mechanical
price-limit effects and changes in market behavior.

## License

- **Source code and notebook code:** MIT License.
  See [LICENSE](LICENSE).
- **Research paper, figures and notebook narrative:**
  [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
- **Market data:** Not included in the repository.
  Third-party data remains subject to the provider's terms of use.
