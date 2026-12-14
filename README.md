# Clairvo Vehicle Acquisition Simulator

A logistic regression model that predicts which vehicle listings will be acquired, plus a Streamlit app for exploring how offer levels might change expected acquisitions.

**58,272 vehicles · 0.704 holdout ROC-AUC (recorded) · built in a four-hour assessment**

Built in April 2026 as a technical assessment for Clairvo (formerly Carweiser) using company-supplied marketplace data. **The data is confidential and not included.**

![Clairvo vehicle acquisition simulator](docs/simulator.png)

*Offer aggressiveness set to +10%. Vehicle IDs and prices are blurred.*

## What it does

- **Data pipeline:** joins three source files (vehicles, offers, acquisitions) into one row per vehicle. About 2.8% of vehicles were acquired.
- **Features:** offer statistics (count, mean, min, max, spread, number of bidders, timing) plus vehicle attributes (make, model, year, mileage, price, seller and lead details).
- **Model:** scikit-learn pipeline with imputation, scaling, one-hot encoding and class-balanced logistic regression, evaluated on a stratified 25% holdout.
- **Simulator:** a slider scales every offer from −20% to +20%, re-scores each vehicle, and compares expected acquisitions with the baseline. It also flags unusual bids, meaning offers above 120% or below 60% of asking price.

## Catching target leakage

Early features built from accepted or selected offers leaked the outcome, since that information only exists after a sale. Training now uses an explicit allow-list of features available before a decision (`infer_feature_columns` in `train_model.py`).

The submitted app recorded a **0.704 holdout ROC-AUC** on April 9, 2026, the day this code was committed. It can't be re-run without the confidential data.

## Limitations

This is a four-hour prototype for exploring scenarios, not a forecasting system.

- **Not causal.** The model learns associations, and the simulator adds a fixed adjustment so higher offers raise probability. Scenario differences reflect that adjustment as well as the model.
- **Uncalibrated probabilities.** Balanced class weights inflate probabilities, so acquisition totals aren't real-world forecasts.
- **Feature timing.** The simulator builds its base offer from the selected offer when one exists, and offer features have no prediction-time cutoff.
- **Validation and missing data.** The split is random, not time-based, and vehicles with no price get an offer of 0, which distorts their scores.

A production version would remove the adjustment, calibrate probabilities, build features from a prediction-time snapshot shared by training and the app, and validate on later listings.

## Run it

Requires Python 3.10+ and the original data files.

```bash
pip install -r requirements.txt
# place extra.csv, offers.csv and commissions.csv in ./data/
python train_model.py    # trains the model and prints holdout ROC-AUC
streamlit run app.py     # launches the simulator
```

**Stack:** Python · pandas · NumPy · scikit-learn · Streamlit
