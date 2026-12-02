# StockIQ: Forecasting and Inventory Planning for Retail

An end-to-end pipeline that forecasts weekly demand, turns the forecast into order quantities, and tests which ordering policy costs least. It also has a small assistant that explains why each order quantity was chosen.

Built on the M5 Walmart dataset (3 categories: Foods, Hobbies, Household, across stores in CA, TX and WI). MSc Data Science dissertation project. [CHECK: add university and year]

## The problem

Planners order stock on Monday and it has to last until the next delivery. Order too little and you lose sales. Order too much and you tie up cash or write stock off. The question here is: **how much should we order, and how do we prove that one policy is better than another?**

## What I built

| Step | What it does | Code |
|---|---|---|
| 1. Clean and features | Builds a clean sales panel and leak-safe features | `src/clean_data.py`, `src/build_features.py` |
| 2. Forecast | Baselines and a model, scored with MASE and WRMSSE | `src/forecast.py`, `src/wrmsse.py` |
| 3. Ablations | Tests which features really help | `src/ablations.py` |
| 4. Order policy | Quantile ordering vs "cover N weeks of stock" | `src/order_plan.py`, `src/cost.py` |
| 5. Stock replay | Replays real demand against each policy | `src/simulate_stock.py` |
| 6. Validation | Confidence intervals and rolling-origin checks | `src/validate.py`, `src/rolling_cv.py`, `src/dm_test.py` |
| 7. Replenishment and transfers | Splits limited warehouse stock, moves stock between stores | `src/replenish.py`, `src/transfer_lp.py` |
| 8. Explanations (RAG) | A local assistant explains each order in plain English | `src/rag.py`, `src/rag_eval.py` |
| 9. Dashboard | Browse plans and explanations | `src/dashboard.py` |

`run.py` runs the whole pipeline in order and tells you which input file is missing if a step can't run.

## Key results

[CHECK each number against your thesis before publishing]

- **Forecast accuracy:** MASE of about 0.90 on the 28-day M5 test window, so it can be compared with the published M5 scores.
- **What helps the forecast:** only removing the generic seasonality features moved MASE beyond the noise level. Other features (price, SNAP and events, last-year lag) were within noise.
- **Ordering policy:** ordering at the 75th percentile of demand beat "cover 1 week of stock" with a saving of 4.2 (95% CI 3.3 to 5.1) and a higher fill rate (89.3% vs 81.5%). [CHECK: unit of "saving"]
- **Cost vs service:** the cost/service sweep shows that moving from the median to the 95th percentile raises fill rate from 77% to 97% but costs about 2.9x more.
- **Warehouse rationing (Hobbies):** when warehouse stock is scarce (50%), a profit-and-velocity rule cost 8% less than proportional sharing and had a fill rate of 95.6% vs 90.5%.
- **Transfers between stores:** a negative result. Charging per van instead of per product made the plan cost about 4% more, so consolidated transfers did not pay off.
- **Assistant:** answers are grounded in the plan data and checked on route, retrieval, answer and refusal tests (`reports/rag_eval_ALL_s8.csv`). [CHECK: add the pass rates]

## Method notes

- Margin, goodwill, capital rate and excess-stock assumptions are **assumed**, not given in M5, so every cost result is reported as a range across a sweep (see `src/config.py`).
- Features use a lag of at least 8 days for the 7-day decision window, so no future data leaks into the forecast.

## How to run

1. Download the M5 files from Kaggle (M5 Forecasting - Accuracy) into `data/raw/`:
   `sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`
2. Install the requirements: `pip install -r requirements.txt` [TODO: add this file]
3. Run the pipeline:
   ```
   python run.py --list      # see what will run
   python run.py             # run everything
   python run.py --pass1     # accuracy stages only
   python run.py --pass2     # cost stages only
   ```

## Tech

Python, pandas, scikit-learn, LightGBM [CHECK], linear programming, Ollama (llama3.2:3b) for the assistant, Streamlit [CHECK] for the dashboard.

## Folder structure

```
run.py        run the pipeline
src/          all stages
reports/      result tables (CSV)
```
