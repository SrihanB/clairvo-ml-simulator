# Clairvo Vehicle Acquisition Simulator

A logistic regression model that predicts which vehicle listings will be acquired, plus a Streamlit app for exploring how offer levels might change expected acquisitions.

**58,272 vehicles · 0.704 holdout ROC-AUC (recorded) · built in a four-hour assessment**

I built this in April 2026 as a technical assessment for Clairvo (formerly Carweiser), using marketplace data the company supplied. The data is confidential, so it isn't included here.

![Clairvo vehicle acquisition simulator](docs/simulator.png)

*Offer aggressiveness set to +10%. Vehicle IDs and prices are blurred.*

## How it works

`train_model.py` joins three source files (vehicles, offers and acquisitions) into one row per vehicle. Only about 2.8% of vehicles were acquired, so the model uses **class-balanced logistic regression** in a scikit-learn pipeline with imputation, scaling and one-hot encoding. It's trained on offer statistics, like how many offers came in, how high they were and how many dealers bid, along with vehicle details such as make, model, year, mileage and price. It's evaluated on a stratified 25% holdout.

`app.py` loads the trained model and adds a slider that scales every offer from −20% to +20%. It re-scores each vehicle and compares expected acquisitions against the baseline. It also flags unusual bids, meaning offers above 120% or below 60% of the asking price.

## Target leakage

My first features included which offers were accepted or selected. That made the model look far better than it should have, because that information only exists after a sale happens. I replaced them with an explicit allow-list that excludes outcome-linked features (`infer_feature_columns`).

The app I submitted recorded a **0.704 holdout ROC-AUC** on April 9, 2026, the same day this code was committed. I can't re-run it without the original data, so I can't confirm it came from exactly the script in this repo.

## Limitations

This is a four-hour prototype for exploring scenarios, not a forecasting tool, and a few shortcuts show it.

The model learns associations, not cause and effect. The simulator also adds a fixed nudge so higher offers raise probability, which means scenario differences reflect that nudge as well as the model. The balanced class weights inflate probabilities, so the acquisition totals shouldn't be read as real forecasts.

Feature timing also isn't fully clean. The simulator still builds its base offer from the selected offer when one exists, offer features have no prediction-time cutoff, and vehicles with no price get an offer of 0, which distorts their scores. The train/test split is random rather than time-based.

With more time, I'd remove the nudge, calibrate the probabilities, build features from a snapshot at prediction time, and validate on later listings.

## Running it

You'll need Python 3.10+ and the original data files.

```bash
pip install -r requirements.txt
# put extra.csv, offers.csv and commissions.csv in ./data/
python train_model.py    # trains the model and prints holdout ROC-AUC
streamlit run app.py     # launches the simulator
```

Built with Python, pandas, NumPy, scikit-learn and Streamlit.
