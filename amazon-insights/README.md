**Live app:** https://amazon-insights-roopa.streamlit.app

# Amazon India Product Insights

Streamlit app on ~1,350 Amazon India product listings: pricing/discount analytics, a rating predictor, and a similar-product recommender.

## Problem
Sellers and marketplace analysts want to know how price, discount and category relate to customer ratings, and which products compete with each other.

## Approach
- `clean.py`: converts ₹/% strings to numbers, drops duplicates and bad rows, splits category hierarchy.
- `train.py`: compares Baseline, Ridge, Random Forest, Gradient Boosting on an 80/20 split (features: log price, discount %, log rating count, category).
- Recommender: TF-IDF on product name, category and description + cosine similarity.

## Results
| Model | MAE | RMSE | R2 |
|---|---|---|---|
| Baseline (mean) | 0.207 | 0.284 | 0.000 |
| Ridge | 0.187 | 0.259 | 0.167 |
| Random Forest | 0.190 | 0.272 | 0.085 |
| Gradient Boosting | 0.189 | 0.259 | 0.167 |

Price and category explain only a small part of rating (R2 ~0.17); review text and product quality matter more. Next step: add review-text sentiment features.

## Run
```
pip install -r requirements.txt
python train.py
streamlit run app.py
```
Deploy: push to GitHub, then share.streamlit.io.
