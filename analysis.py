import json
import math
import pandas as pd
import numpy as np

def _clean_number(value):
    if pd.isna(value):
        return None
    value = float(value)
    return value if math.isfinite(value) else None

def inspect_dataset(csv_text):
    from io import StringIO
    df = pd.read_csv(StringIO(csv_text))
    if df.empty:
        raise ValueError("The CSV contains no data rows.")
    numeric = df.select_dtypes(include=[np.number])
    preview = []
    for _, row in df.head(8).iterrows():
        preview.append([None if pd.isna(v) else str(v) for v in row.tolist()])
    columns = []
    for col in df.columns:
        columns.append({
            "name": str(col),
            "dtype": str(df[col].dtype),
            "numeric": bool(pd.api.types.is_numeric_dtype(df[col])),
            "missing": int(df[col].isna().sum())
        })
    stats = []
    if len(numeric.columns):
        desc = numeric.describe().T
        for name, row in desc.iterrows():
            stats.append({
                "name": str(name),
                "count": _clean_number(row.get("count")),
                "mean": _clean_number(row.get("mean")),
                "std": _clean_number(row.get("std")),
                "min": _clean_number(row.get("min")),
                "median": _clean_number(numeric[name].median()),
                "max": _clean_number(row.get("max"))
            })
    corr = numeric.corr(method="pearson").replace({np.nan: None})
    corr_payload = {"labels": [str(c) for c in corr.columns],
                    "matrix": [[None if pd.isna(v) else float(v) for v in row] for row in corr.values.tolist()]}
    return {
        "rows": int(df.shape[0]), "columns_count": int(df.shape[1]),
        "missing": int(df.isna().sum().sum()), "numeric_count": int(len(numeric.columns)),
        "columns": columns, "preview_headers": [str(c) for c in df.columns],
        "preview": preview, "stats": stats, "correlation": corr_payload
    }

def evaluate_models(csv_text, target):
    from io import StringIO
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    df = pd.read_csv(StringIO(csv_text))
    if target not in df.columns:
        raise ValueError("Selected target column was not found.")
    numeric = df.select_dtypes(include=[np.number]).copy()
    if target not in numeric.columns:
        raise ValueError("The target must be numeric.")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    numeric = numeric.dropna(subset=[target])
    feature_names = [c for c in numeric.columns if c != target]
    if not feature_names:
        raise ValueError("At least one other numeric feature column is required.")
    X = numeric[feature_names].fillna(numeric[feature_names].median()).fillna(0)
    y = numeric[target]
    if len(numeric) < 12:
        raise ValueError("At least 12 usable rows are recommended for a meaningful holdout evaluation.")
    # Keep the original row order for a chronological holdout when possible.
    split = int(len(numeric) * 0.8)
    if split < 5 or len(numeric) - split < 2:
        raise ValueError("Not enough rows for train/test evaluation.")
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    models = [
        ("Linear Regression", LinearRegression()),
        ("Random Forest", RandomForestRegressor(n_estimators=120, random_state=42, min_samples_leaf=2, n_jobs=1))
    ]
    results = []
    for name, model in models:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rmse = math.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred) if len(y_test) > 1 else float("nan")
        results.append({
            "name": name,
            "mae": float(mean_absolute_error(y_test, pred)),
            "rmse": float(rmse),
            "r2": None if not math.isfinite(float(r2)) else float(r2)
        })
    return {
        "target": str(target), "features": [str(x) for x in feature_names],
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        "results": results,
        "note": "The split preserves CSV row order (first 80% train, final 20% test). This is only chronological if your rows are already sorted by time. Missing feature values were filled with training-independent full-dataset medians; review this preprocessing for rigorous research."
    }
