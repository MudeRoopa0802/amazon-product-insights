import pandas as pd

def load_clean(path="data/amazon.csv"):
    df = pd.read_csv(path)
    for c in ["discounted_price", "actual_price"]:
        df[c] = pd.to_numeric(df[c].str.replace("[₹,]", "", regex=True), errors="coerce")
    df["discount_pct"] = pd.to_numeric(df["discount_percentage"].str.replace("%", ""), errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")  # one row has a '|' value
    df["rating_count"] = pd.to_numeric(df["rating_count"].str.replace(",", ""), errors="coerce")
    df = df.drop_duplicates("product_id")
    df = df.dropna(subset=["rating", "discounted_price", "actual_price", "discount_pct"])
    df["rating_count"] = df["rating_count"].fillna(df["rating_count"].median())
    parts = df["category"].str.split("|")
    df["main_category"] = parts.str[0]
    df["sub_category"] = parts.str[-1]
    df["short_name"] = df["product_name"].str.slice(0, 70)
    return df.reset_index(drop=True)
