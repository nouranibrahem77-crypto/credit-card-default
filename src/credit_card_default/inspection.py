import pandas as pd


def build_data_quality_report(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:

    if dataframe.empty:
        raise ValueError("Cannot inspect an empty dataset.")

    report = pd.DataFrame(
        {
            "data_type": dataframe.dtypes.astype(str),
            "non_null_count": dataframe.notna().sum(),
            "missing_count": dataframe.isna().sum(),
            "missing_percentage": (dataframe.isna().mean() * 100).round(2),
            "unique_values": dataframe.nunique(dropna=False),
        }
    )

    report.index.name = "column"

    return report


def get_duplicate_count(
    dataframe: pd.DataFrame,
) -> int:

    return int(dataframe.duplicated().sum())


def get_target_distribution(
    dataframe: pd.DataFrame,
    target_column: str,
) -> pd.DataFrame:

    if target_column not in dataframe.columns:
        raise KeyError(f"Target column not found: {target_column}")

    if dataframe.empty:
        raise ValueError("Cannot analyze an empty dataset.")

    counts = (
        dataframe[target_column]
        .value_counts(dropna=False)
        .rename_axis("target")
        .reset_index(name="count")
    )

    counts["percentage"] = (counts["count"] / len(dataframe) * 100).round(2)

    return counts


def get_column_value_counts(
    dataframe: pd.DataFrame,
    column: str,
) -> pd.DataFrame:

    if dataframe.empty:
        raise ValueError("Cannot inspect an empty dataset.")

    if column not in dataframe.columns:
        raise KeyError(f"Column not found: {column}")

    counts = dataframe[column].value_counts(dropna=False)

    result = counts.rename_axis("value").reset_index(name="count")

    result["percentage"] = (result["count"] / len(dataframe) * 100).round(2)

    return result


def get_numerical_summary(
    dataframe: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:

    if dataframe.empty:
        raise ValueError("Cannot inspect an empty dataset.")

    missing_columns = [column for column in columns if column not in dataframe.columns]

    if missing_columns:
        raise KeyError(f"Columns not found: {missing_columns}")

    return dataframe[columns].describe().T


def get_numerical_diagnostics(
    dataframe: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:

    if dataframe.empty:
        raise ValueError("Cannot inspect an empty dataset.")

    missing_columns = [column for column in columns if column not in dataframe.columns]

    if missing_columns:
        raise KeyError(f"Columns not found: {missing_columns}")

    non_numeric_columns = [
        column
        for column in columns
        if not pd.api.types.is_numeric_dtype(dataframe[column])
    ]

    if non_numeric_columns:
        raise TypeError(f"Non-numerical columns: {non_numeric_columns}")

    numerical_data = dataframe[columns]

    q1 = numerical_data.quantile(0.25)
    q3 = numerical_data.quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - (1.5 * iqr)
    upper_bound = q3 + (1.5 * iqr)

    lower_outlier_mask = numerical_data.lt(lower_bound)

    upper_outlier_mask = numerical_data.gt(upper_bound)

    outlier_mask = lower_outlier_mask | upper_outlier_mask

    diagnostics = pd.DataFrame(
        {
            "skewness": numerical_data.skew(),
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "lower_outlier_count": lower_outlier_mask.sum(),
            "upper_outlier_count": upper_outlier_mask.sum(),
            "outlier_count": outlier_mask.sum(),
            "outlier_percentage": (outlier_mask.mean() * 100).round(2),
        }
    )

    return diagnostics


def build_data_validation_report(
    dataframe: pd.DataFrame,
    target_column: str,
) -> pd.DataFrame:

    if dataframe.empty:
        raise ValueError("Cannot validate an empty dataset.")

    if target_column not in dataframe.columns:
        raise KeyError(f"Target column not found: {target_column}")

    repayment_columns = [
        "PAY_0",
        "PAY_2",
        "PAY_3",
        "PAY_4",
        "PAY_5",
        "PAY_6",
    ]

    bill_columns = [f"BILL_AMT{i}" for i in range(1, 7)]

    payment_columns = [f"PAY_AMT{i}" for i in range(1, 7)]

    numerical_columns = [
        "AGE",
        "LIMIT_BAL",
        *bill_columns,
        *payment_columns,
    ]

    required_columns = {
        "ID",
        "SEX",
        "EDUCATION",
        "MARRIAGE",
        *repayment_columns,
        *numerical_columns,
        target_column,
    }

    missing_columns = sorted(required_columns.difference(dataframe.columns))

    if missing_columns:
        raise KeyError(f"Required columns not found: {missing_columns}")

    non_numeric_columns = [
        column
        for column in numerical_columns
        if not pd.api.types.is_numeric_dtype(dataframe[column])
    ]

    if non_numeric_columns:
        raise TypeError(f"Non-numerical columns: {non_numeric_columns}")

    validation_results = []

    def add_validation_result(
        column: str,
        rule: str,
        invalid_mask: pd.Series,
    ) -> None:
        invalid_count = int(invalid_mask.sum())

        validation_results.append(
            {
                "column": column,
                "validation_rule": rule,
                "invalid_count": invalid_count,
                "invalid_percentage": round(
                    invalid_count / len(dataframe) * 100,
                    2,
                ),
                "status": ("PASS" if invalid_count == 0 else "REVIEW"),
            }
        )

    add_validation_result(
        "ID",
        "Unique identifiers",
        dataframe["ID"].duplicated(keep=False),
    )

    categorical_rules = {
        "SEX": {1, 2},
        "EDUCATION": {0, 1, 2, 3, 4, 5, 6},
        "MARRIAGE": {0, 1, 2, 3},
        target_column: {0, 1},
    }

    for column in repayment_columns:
        categorical_rules[column] = set(range(-2, 9))

    for column, allowed_values in categorical_rules.items():
        invalid_mask = dataframe[column].notna() & ~dataframe[column].isin(
            allowed_values
        )

        add_validation_result(
            column,
            "Allowed categorical values",
            invalid_mask,
        )

    for column in ["AGE", "LIMIT_BAL"]:
        invalid_mask = dataframe[column].notna() & dataframe[column].le(0)

        add_validation_result(
            column,
            "Values must be greater than zero",
            invalid_mask,
        )

    for column in payment_columns:
        invalid_mask = dataframe[column].notna() & dataframe[column].lt(0)

        add_validation_result(
            column,
            "Values must be non-negative",
            invalid_mask,
        )

    return pd.DataFrame(validation_results)
