import pandas as pd

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans raw product data and returns a processed DataFrame.
    """

    # 1️⃣ Always work on a copy (protect raw data)
    df = df.copy()

    # 2️⃣ Remove duplicate rows
    df = df.drop_duplicates()

    # 3️⃣ Identify column types dynamically (NO guessing)
    numeric_cols = df.select_dtypes(include="number").columns
    categorical_cols = df.select_dtypes(include="object").columns

    # 4️⃣ Clean numeric columns
    for col in numeric_cols:
        # Force numeric type (invalid values → NaN)
        df[col] = pd.to_numeric(df[col], errors="coerce")

        # Fill missing numeric values with median (industry standard)
        df[col] = df[col].fillna(df[col].median())

    # 5️⃣ Clean categorical columns
    for col in categorical_cols:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        # Replace missing or broken values
        df[col] = df[col].replace("nan", pd.NA)
        df[col] = df[col].fillna("unknown")

    return df
