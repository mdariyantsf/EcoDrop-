import json
import math
import pandas as pd
import numpy as np


def _clean_number(value):
    if pd.isna(value):
        return None

    value = float(value)
    return value if math.isfinite(value) else None


def _detect_time_column(df):
    """
    Detect a usable date/time column.
    Supports:
    1. DATE / DATETIME / TIMESTAMP columns
    2. NASA POWER YEAR, MO, DY and optional HR columns
    """

    normalized = {
        str(col).strip().upper(): col
        for col in df.columns
    }

    # First, look for a dedicated date/time column.
    candidates = [
        col for name, col in normalized.items()
        if (
            name in ("DATE", "DATETIME", "TIMESTAMP")
            or "DATE" in name
            or "TIMESTAMP" in name
        )
    ]

    for col in candidates:
        parsed = pd.to_datetime(
            df[col],
            errors="coerce",
            utc=True
        )

        valid_count = int(parsed.notna().sum())

        if (
            valid_count >= max(2, int(len(df) * 0.8))
            and parsed.nunique() > 1
        ):
            return pd.Series(parsed, index=df.index)

    # NASA POWER date components.
    required = ["YEAR", "MO", "DY"]

    if all(name in normalized for name in required):
        try:
            date_parts = {
                "year": pd.to_numeric(
                    df[normalized["YEAR"]], errors="coerce"
                ),
                "month": pd.to_numeric(
                    df[normalized["MO"]], errors="coerce"
                ),
                "day": pd.to_numeric(
                    df[normalized["DY"]], errors="coerce"
                )
            }

            if "HR" in normalized:
                date_parts["hour"] = pd.to_numeric(
                    df[normalized["HR"]], errors="coerce"
                )

            parsed = pd.to_datetime(
                date_parts,
                errors="coerce",
                utc=True
            )

            parsed = pd.Series(parsed, index=df.index)

            valid_count = int(parsed.notna().sum())

            if (
                valid_count >= max(2, int(len(df) * 0.8))
                and parsed.nunique() > 1
            ):
                return parsed

        except (ValueError, TypeError, OverflowError):
            pass

    return None


def inspect_dataset(csv_text):
    from io import StringIO

    df = pd.read_csv(StringIO(csv_text))

    if df.empty:
        raise ValueError("The CSV contains no data rows.")

    numeric = df.select_dtypes(include=[np.number])

    preview = []

    for _, row in df.head(8).iterrows():
        preview.append([
            None if pd.isna(v) else str(v)
            for v in row.tolist()
        ])

    columns = []

    for col in df.columns:
        columns.append({
            "name": str(col),
            "dtype": str(df[col].dtype),
            "numeric": bool(
                pd.api.types.is_numeric_dtype(df[col])
            ),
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
                "median": _clean_number(
                    numeric[name].median()
                ),
                "max": _clean_number(row.get("max"))
            })

    corr = numeric.corr(method="pearson")

    corr_payload = {
        "labels": [str(c) for c in corr.columns],
        "matrix": [
            [
                None if pd.isna(v) else float(v)
                for v in row
            ]
            for row in corr.values.tolist()
        ]
    }

    return {
        "rows": int(df.shape[0]),
        "columns_count": int(df.shape[1]),
        "missing": int(df.isna().sum().sum()),
        "numeric_count": int(len(numeric.columns)),
        "columns": columns,
        "preview_headers": [
            str(c) for c in df.columns
        ],
        "preview": preview,
        "stats": stats,
        "correlation": corr_payload
    }


def evaluate_models(csv_text, target):
    from io import StringIO

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score
    )

    df = pd.read_csv(StringIO(csv_text))

    if df.empty:
        raise ValueError("The CSV contains no data rows.")

    if target not in df.columns:
        raise ValueError(
            "Selected target column was not found."
        )

    # Detect time before selecting numeric columns.
    time_values = _detect_time_column(df)

    numeric = df.select_dtypes(
        include=[np.number]
    ).copy()

    if target not in numeric.columns:
        raise ValueError(
            "The target must be numeric."
        )

    # Replace infinite values with missing values.
    numeric = numeric.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove rows without a valid target.
    numeric = numeric.dropna(
        subset=[target]
    )

    if time_values is not None:
        time_values = time_values.loc[numeric.index]

        # A chronological evaluation requires valid timestamps.
        valid_dates = time_values.notna()

        numeric = numeric.loc[valid_dates].copy()
        time_values = time_values.loc[valid_dates]

        # Sort observations chronologically.
        order = np.argsort(
            time_values.astype("int64").to_numpy(),
            kind="stable"
        )

        numeric = numeric.iloc[order].reset_index(drop=True)

        split_method = "chronological"

    else:
        numeric = numeric.reset_index(drop=True)
        split_method = "row_order"

    feature_names = [
        col for col in numeric.columns
        if col != target
    ]

    if not feature_names:
        raise ValueError(
            "At least one other numeric feature column is required."
        )

    if len(numeric) < 12:
        raise ValueError(
            "At least 12 usable rows are recommended "
            "for a meaningful holdout evaluation."
        )

    # Prevent misleading evaluation of a constant target.
    if numeric[target].nunique() < 2:
        raise ValueError(
            "The selected target contains only one unique value. "
            "Choose a variable with meaningful variation."
        )

    X = numeric[feature_names].copy()
    y = numeric[target].copy()

    split = int(len(numeric) * 0.8)

    if split < 5 or len(numeric) - split < 2:
        raise ValueError(
            "Not enough rows for train/test evaluation."
        )

    # Split before fitting any preprocessing.
    X_train = X.iloc[:split].copy()
    X_test = X.iloc[split:].copy()

    y_train = y.iloc[:split].copy()
    y_test = y.iloc[split:].copy()

    # Calculate imputation values ONLY from training data.
    train_medians = X_train.median()

    # Remove features that have no usable training values.
    usable_features = [
        col for col in X_train.columns
        if pd.notna(train_medians[col])
    ]

    if not usable_features:
        raise ValueError(
            "No numeric feature has usable training values."
        )

    X_train = X_train[usable_features].copy()
    X_test = X_test[usable_features].copy()

    train_medians = train_medians[usable_features]

    # Apply training medians to both training and test sets.
    X_train = X_train.fillna(train_medians)
    X_test = X_test.fillna(train_medians)

    # Final safety check.
    X_train = X_train.fillna(0)
    X_test = X_test.fillna(0)

    models = [
        (
            "Linear Regression",
            LinearRegression()
        ),
        (
            "Random Forest",
            RandomForestRegressor(
                n_estimators=120,
                random_state=42,
                min_samples_leaf=2,
                n_jobs=1
            )
        )
    ]

    results = []

    for name, model in models:
        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        mae = mean_absolute_error(
            y_test,
            pred
        )

        rmse = math.sqrt(
            mean_squared_error(y_test, pred)
        )

        # R² is undefined when test targets are constant.
        if y_test.nunique() > 1:
            r2 = r2_score(y_test, pred)

            if not math.isfinite(float(r2)):
                r2 = None
        else:
            r2 = None

        results.append({
            "name": name,
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": (
                None if r2 is None
                else float(r2)
            )
        })

    if split_method == "chronological":
        split_note = (
            "Rows were sorted by detected timestamps "
            "before the chronological 80/20 split."
        )
    else:
        split_note = (
            "No reliable date/time column was detected. "
            "The original CSV row order was preserved "
            "for the 80/20 split."
        )

    return {
        "target": str(target),
        "features": [
            str(x) for x in usable_features
        ],
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "results": results,
        "note": (
            split_note
            + " Missing feature values were filled "
            "using training-set medians only. "
            "Features with no usable training values "
            "were excluded. This is an exploratory "
            "regression evaluation, not a validated "
            "forecasting service. Check feature leakage "
            "and use sufficient observations before "
            "drawing research conclusions."
        )
    }
