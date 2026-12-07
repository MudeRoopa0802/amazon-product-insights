import joblib, numpy as np, pandas as pd, plotly.express as px, streamlit as st
from sklearn.metrics.pairwise import linear_kernel
from pathlib import Path

BASE = Path(__file__).parent

st.set_page_config(page_title="Amazon India Product Insights", layout="wide")

@st.cache_data
def load():
     return pd.read_pickle(BASE / "data/clean.pkl"), pd.read_csv(BASE / "data/model_results.csv")

@st.cache_resource
def models():
     return joblib.load(BASE / "rating_model.pkl"), joblib.load(BASE / "recommender.pkl")

df, results = load()
rating_model, (tfidf, mat) = models()

st.title("Amazon India Product Insights")
st.caption("Pricing, discount and rating analytics, a rating predictor, and a similar-product recommender.")
tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Pricing & discounts", "Rating predictor", "Similar products"])

with tab1:
    cats = st.multiselect("Category", sorted(df.main_category.unique()), default=sorted(df.main_category.unique()))
    d = df[df.main_category.isin(cats)]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Products", f"{len(d):,}")
    c2.metric("Avg rating", f"{d.rating.mean():.2f}")
    c3.metric("Avg discount", f"{d.discount_pct.mean():.0f}%")
    c4.metric("Median price (₹)", f"{d.discounted_price.median():,.0f}")
    g = d.groupby("main_category").agg(products=("product_id", "count"), avg_rating=("rating", "mean")).reset_index()
    st.plotly_chart(px.bar(g, x="main_category", y="products", color="avg_rating", title="Products per category (colour = avg rating)"), width="stretch")
    st.plotly_chart(px.histogram(d, x="rating", nbins=20, title="Rating distribution"), width="stretch")
    top = d[d.rating_count >= d.rating_count.quantile(0.5)].nlargest(10, "rating")[["short_name", "rating", "rating_count", "discounted_price"]]
    st.subheader("Top-rated products (among well-reviewed)"); st.dataframe(top, hide_index=True)

with tab2:
    st.plotly_chart(px.scatter(df, x="discounted_price", y="rating", color="main_category", size="rating_count", hover_name="short_name",
                               log_x=True, title="Price vs rating (bubble = number of ratings)"), width="stretch")
    sub = df.groupby("sub_category").agg(n=("product_id", "count"), disc=("discount_pct", "mean")).query("n>=10").nlargest(15, "disc").reset_index()
    st.plotly_chart(px.bar(sub, x="disc", y="sub_category", orientation="h", title="Highest average discount by sub-category (10+ products)"), width="stretch")

with tab3:
    st.write("Estimate the rating a new product is likely to get from its price, discount and category.")
    a, b = st.columns(2)
    mc = a.selectbox("Main category", sorted(df.main_category.unique()))
    sc = a.selectbox("Sub-category", sorted(df[df.main_category == mc].sub_category.unique()))
    price = b.number_input("Selling price (₹)", 1, 200000, 499)
    disc = b.slider("Discount %", 0, 95, 40)
    cnt = b.number_input("Expected number of ratings", 1, 500000, 1000)
    X = pd.DataFrame([{"log_price": np.log1p(price), "discount_pct": disc, "log_count": np.log1p(cnt),
                       "main_category": mc, "sub_category": sc}])
    st.metric("Predicted rating", f"{float(np.clip(rating_model.predict(X)[0], 1, 5)):.2f} / 5")
    st.caption("Honest note: price and category explain only part of rating (R² ≈ 0.17). Quality and reviews matter more.")
    st.dataframe(results, hide_index=True)

with tab4:
    name = st.selectbox("Pick a product", df.short_name)
    i = df.index[df.short_name == name][0]
    sim = linear_kernel(mat[i], mat).ravel(); sim[i] = -1
    idx = sim.argsort()[::-1][:5]
    out = df.loc[idx, ["short_name", "main_category", "discounted_price", "rating"]].assign(similarity=sim[idx].round(2))
    st.dataframe(out, hide_index=True)
