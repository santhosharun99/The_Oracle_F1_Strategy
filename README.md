# The Oracle: F1 Race Strategy Engine

Live pit-stop strategy engine for Formula 1. It estimates tyre degradation lap by lap, simulates thousands of race finishes, and recommends when to box and which compound to fit.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189AB4?style=flat)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

## How it works

1. **Digital twin (XGBoost).** Predicts lap time from tyre compound, tyre age, fuel load, track and weather, trained on historical race laps.
2. **Physics layer.** Fuel burn (~1.7 kg/lap at ~0.035 s/kg) and pit-lane time loss on top of the model's pace.
3. **Kalman filter.** Tracks two hidden values live during a race: how fast this car's tyres are degrading compared with normal, and its pace offset. Uncertainty shrinks as laps come in.
4. **Monte Carlo solver.** Simulates the rest of the race many times for "stay out" against "box now" on each compound, and recommends the fastest expected finish.
5. **Validation.** `src/validation/backtest.py` replays past races lap by lap, and `season_benchmark.py` scores the calls against what teams actually did.

## Dashboard

`streamlit run src/ui/dashboard.py` opens the command centre:
- Track map and strategy engine.
- Live telemetry and full-grid status.
- 2023 season review.
- A "What if?" mode for replaying alternative strategies.

## Results

On a 2023 season backtest (16 races), the engine's call agreed with the race outcome in 14/16 races. See `data/season_report_2023.md`. This is a coarse benchmark: most calls were "no stop" at the sampled lap, so it shows the engine is consistent with real strategy, not that it beats it.

## Run

```bash
pip install -r requirements.txt
python -m src.data.ingest_race        # pull race data
python -m src.models.train_digital_twin
streamlit run src/ui/dashboard.py
```

## Data

Lap, stint and pit data from the [OpenF1 API](https://openf1.org) and [FastF1](https://github.com/theOehrly/Fast-F1); weather from [Open-Meteo](https://open-meteo.com). `data/digital_twin.json` is the trained model. Not affiliated with Formula 1 or the FIA.
