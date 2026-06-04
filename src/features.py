import pandas as pd

TARGET_COL = "defaulted"
CATEGORICAL_COLS = ["home_ownership", "loan_purpose"]
NUMERIC_COLS = [
    "credit_score", "annual_income", "loan_amount", "loan_term",
    "employment_years", "debt_to_income", "num_open_accounts", "num_derogatory_marks",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["credit_score"] = df["credit_score"].clip(300, 850)
    df["debt_to_income"] = df["debt_to_income"].clip(0, 1)
    df["employment_years"] = df["employment_years"].clip(0, 50)
    df["loan_to_income"] = (df["loan_amount"] / df["annual_income"].replace(0, 1)).clip(0, 5)
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=False)
    num_cols = [c for c in df.columns if c != TARGET_COL]
    df[num_cols] = df[num_cols].fillna(0)
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {TARGET_COL}
    return [c for c in df.columns if c not in exclude]
