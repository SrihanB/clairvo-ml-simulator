# Clairvo Vehicle Acquisition Simulator

A machine-learning model that estimates how likely each vehicle listing is to be acquired, plus a Streamlit app for exploring how different offer levels might change expected acquisitions.

Built in April 2026 as a four-hour technical assessment for Clairvo (formerly Carweiser), using automotive marketplace data supplied by the company. It is an assessment prototype, not a production forecasting system. **The data is confidential and is not included in this repository.**

![Clairvo vehicle acquisition simulator](docs/simulator.png)

*The simulator with the offer-aggressiveness slider set to +10%. Vehicle identifiers are blurred.*

---

## Problem

Dealers make offers on vehicles listed for sale, and only a small share of listings end in an acquisition. The goals were to:

1. Predict, for each vehicle, the probability that it is acquired.
2. Give a simple tool for exploring how making offers more or less aggressive might shift expected acquisitions and produce unusual bids.

## Data

Three source files (not included):

| File | Contents | Join key |
| --- | --- | --- |
| `extra.csv` | One row per vehicle: listing attributes such as make, model, year, mileage, asking price, seller and lead information | `id` |
| `offers.csv` | One row per offer made on a vehicle | `boostxchangeId` |
| `commissions.csv` | Acquisition records | `boostxchangeId` |

- **Unit of analysis:** one row per vehicle, 58,272 vehicles.
- **Target (`vehicle_sold`):** 1 if the vehicle appears in `commissions.csv` with a non-null `acquiredAt`, otherwise 0.
- **Class balance:** about 2.81% of vehicles were acquired.

## How it works

```
data/extra.csv ─┐
data/offers.csv ─┼─► train_model.py ─► models/vehicle_acquisition_model.joblib
data/commissions.csv ┘                  outputs/vehicle_level_data.csv
                                                   │
                                                   ▼
                                               app.py (Streamlit)
```

### Feature engineering (`train_model.py`)

Offers are aggregated to the vehicle level and joined to the vehicle table:

- **Offer aggregates:** number of offers; mean, median, min, max and standard deviation of offer amounts; number of unique bidding clients and locations; days between first and last offer; days from listing to first offer.
- **Vehicle and listing attributes:** lead scores, model year, mileage, listed and asking price, location coordinates, and categorical fields (make, model, trim, seller type and state, title status, source, contact method).

Numeric features are median-imputed and standardized; categorical features are mode-imputed and one-hot encoded.

### Model

- Scikit-learn pipeline with **logistic regression** (`class_weight="balanced"`, `solver="saga"`).
- Stratified 75/25 train/test split (`random_state=42`).
- Evaluated with ROC-AUC on the held-out 25%.

### Target leakage

Some offer-level information, such as which offer was accepted or selected, is only known after the outcome the model is trying to predict. Features built from it make a model look far more accurate than it could be in practice.

The training code guards against this with an explicit allow-list of features (`infer_feature_columns`). Outcome-linked fields such as the selected offer value are excluded from training. The simulator does not fully follow the same rule; see Limitations.

**Holdout ROC-AUC: 0.704**, as recorded by the submitted app on April 9, 2026 (the app displays the score saved with the trained model). It cannot be re-run here without the confidential data.

## Simulator (`app.py`)

The app loads the trained model and the processed vehicle table, then lets you adjust an **offer aggressiveness** slider from −20% to +20%.

For each setting it:

1. **Scales offers.** Each vehicle's generated offer is its base offer multiplied by `1 + aggressiveness / 100`. The offer aggregates fed to the model are updated to match.
2. **Re-scores vehicles.** The model predicts a new acquisition probability for every vehicle. A small fixed adjustment proportional to the change in offer amount is then added, so that higher offers move probability upward (see Limitations).
3. **Estimates acquisitions.** Expected acquisitions are the sum of per-vehicle probabilities, shown for the baseline and the adjusted scenario.
4. **Flags unusual bids.** An offer is flagged as an outlier if it is above 120% or below 60% of the vehicle's asking price. The app reports baseline outliers, outliers at the current setting, and outliers newly created by the change.
5. **Shows vehicle-level detail.** A table lists each vehicle's base and adjusted offer, baseline and adjusted probability, and the change.

## Limitations

This was built under a four-hour time limit, and it is a predictive scenario tool, not a measurement of what would happen if offers actually changed.

- **Not causal.** The model learns associations between offers and acquisitions in historical data. It cannot show that raising an offer would cause an acquisition.
- **Part of the offer effect is set by hand.** The upward adjustment in step 2 is a fixed heuristic, not something the model learned. Differences between scenarios therefore reflect that constant as well as the model, and shouldn't be read as evidence of how acquisitions respond to offers.
- **Probabilities are not calibrated.** The model uses balanced class weights, which inflate predicted probabilities, so expected-acquisition totals are not forecasts of real counts.
- **The simulator reuses an outcome-linked field.** The base offer is taken from the selected offer value when one exists, which training deliberately excludes. Because the scenario also rebuilds offer features this way while the baseline uses training-time probabilities, the difference is not zero at 0% aggressiveness.
- **Random, not time-based, split.** A split by date would better reflect how the model would perform on future listings.
- **Missing prices distort scenarios.** When a vehicle has no base offer or asking price, its generated offer is set to 0, which can produce large, meaningless probability swings for those vehicles. Totals in the app should be read with that in mind.
- **No prediction-time cutoff.** Offer aggregates use all offers on a vehicle, so it isn't confirmed that every remaining feature would have been available at the point a prediction would be made.

## Setup

Requires Python 3.10+ and the original data files, which are not distributed.

```bash
pip install -r requirements.txt

# place extra.csv, offers.csv and commissions.csv in ./data/
python train_model.py      # trains the model, prints holdout ROC-AUC, writes models/ and outputs/
streamlit run app.py       # launches the simulator
```

## Repository structure

```
app.py              Streamlit simulator
train_model.py      Data processing, feature engineering, training, evaluation
requirements.txt    Python dependencies
data/               Source CSVs (not included)
models/             Saved model (generated, not included)
outputs/            Processed vehicle table (generated, not included)
```

## Tech stack

Python · pandas · NumPy · scikit-learn · Streamlit · joblib
