# Portfolio demo validation

Use this checklist before demonstrating the dashboard. These are manual acceptance checks, not recorded test results.

| Scenario | Expected behavior |
| --- | --- |
| Four allocations totaling 100% | Portfolio metrics and charts render |
| Allocations not totaling 100% | Validation prevents misleading portfolio results |
| Equal allocation across four assets | Concentration index is 0.25; effective asset count is 4 |
| All capital in one asset | Concentration index and effective asset count are both 1 |
| All stress shocks are zero | Scenario return is zero |
| All stress shocks are -10% | Any valid allocation produces a -10% scenario return |

Run `pytest -q` before the demo. Confirm that the wealth chart includes starting capital and that the first 11 rolling-risk observations are blank. Check that the sum of asset-level risk contributions matches total annualized volatility within floating-point tolerance.

Explain that the returns are synthetic and that none of these checks establishes investment suitability or predictive accuracy.
