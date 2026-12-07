import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from clean import load_clean

df = load_clean()
df["log_count"] = np.log1p(df["rating_count"])
df["log_price"] = np.log1p(df["discounted_price"])
num = ["log_price", "discount_pct", "log_count"]
cat = ["main_category", "sub_category"]
X, y = df[num + cat], df["rating"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

pre = ColumnTransformer([("n", StandardScaler(), num),
                         ("c", OneHotEncoder(handle_unknown="ignore"), cat)])
models = {
    "Baseline (mean)": None,
    "Ridge": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}
rows, best, best_mae = [], None, 9
for name, m in models.items():
    if m is None:
        p = np.full(len(yte), ytr.mean())
    else:
        pipe = Pipeline([("pre", pre), ("m", m)]).fit(Xtr, ytr)
        p = pipe.predict(Xte)
        if mean_absolute_error(yte, p) < best_mae:
            best, best_mae, best_name = pipe, mean_absolute_error(yte, p), name
    rows.append({"model": name, "MAE": mean_absolute_error(yte, p),
                 "RMSE": mean_squared_error(yte, p) ** 0.5, "R2": r2_score(yte, p)})
res = pd.DataFrame(rows).round(3)
print(res.to_string(index=False)); print("Best:", best_name)
best.fit(X, y)  # refit on all data for the app
joblib.dump(best, "rating_model.pkl"); res.to_csv("data/model_results.csv", index=False)

# content-based recommender
txt = (df["product_name"] + " " + df["category"].str.replace("|", " ") + " " + df["about_product"]).str.lower()
tfidf = TfidfVectorizer(stop_words="english", max_features=20000, ngram_range=(1, 2), min_df=2)
mat = tfidf.fit_transform(txt)
joblib.dump((tfidf, mat), "recommender.pkl")
df.to_pickle("data/clean.pkl")
