import pandas as pd
import pytest

from credit_card_default.inspection import (
    build_data_quality_report,
    build_data_validation_report,
    get_column_value_counts,
    get_duplicate_count,
    get_numerical_diagnostics,
    get_target_distribution,
)


def build_valid_validation_dataframe() -> pd.DataFrame:

    return pd.DataFrame(
        {
            "ID": [1, 2],
            "LIMIT_BAL": [50000, 100000],
            "SEX": [1, 2],
            "EDUCATION": [1, 2],
            "MARRIAGE": [1, 2],
            "AGE": [25, 40],
            "PAY_0": [0, -1],
            "PAY_2": [-2, 0],
            "PAY_3": [1, 2],
            "PAY_4": [0, -1],
            "PAY_5": [-1, 0],
            "PAY_6": [-2, 1],
            "BILL_AMT1": [-500, 1000],
            "BILL_AMT2": [1000, 2000],
            "BILL_AMT3": [1500, 2500],
            "BILL_AMT4": [2000, 3000],
            "BILL_AMT5": [2500, 3500],
            "BILL_AMT6": [3000, 4000],
            "PAY_AMT1": [0, 500],
            "PAY_AMT2": [100, 600],
            "PAY_AMT3": [200, 700],
            "PAY_AMT4": [300, 800],
            "PAY_AMT5": [400, 900],
            "PAY_AMT6": [500, 1000],
            "default.payment.next.month": [0, 1],
        }
    )


def test_build_data_quality_report():
    dataframe = pd.DataFrame(
        {
            "age": [20, None, 30],
            "gender": [1, 1, 2],
        }
    )

    report = build_data_quality_report(dataframe)

    assert report.loc["age", "missing_count"] == 1
    assert report.loc["age", "non_null_count"] == 2
    assert report.loc["age", "missing_percentage"] == pytest.approx(33.33)


def test_get_duplicate_count():
    dataframe = pd.DataFrame(
        {
            "id": [1, 2, 2],
            "value": [10, 20, 20],
        }
    )

    assert get_duplicate_count(dataframe) == 1


def test_get_target_distribution():
    dataframe = pd.DataFrame({"target": [0, 0, 1, 1, 1]})

    distribution = get_target_distribution(
        dataframe,
        "target",
    )

    assert distribution["count"].tolist() == [3, 2]
    assert distribution["percentage"].tolist() == [60.0, 40.0]


def test_get_target_distribution_invalid_column():
    dataframe = pd.DataFrame({"age": [20, 30]})

    with pytest.raises(KeyError):
        get_target_distribution(dataframe, "target")


def test_empty_dataframe():
    dataframe = pd.DataFrame()

    with pytest.raises(ValueError):
        build_data_quality_report(dataframe)


def test_get_column_value_counts():
    dataframe = pd.DataFrame({"education": [1, 2, 2, None]})

    result = get_column_value_counts(
        dataframe,
        "education",
    )

    assert result["count"].sum() == 4
    assert result["percentage"].sum() == 100

    count_for_two = result.loc[result["value"].eq(2), "count"].item()

    assert count_for_two == 2


def test_get_numerical_diagnostics():
    dataframe = pd.DataFrame({"amount": [1, 2, 3, 4, 100]})

    result = get_numerical_diagnostics(
        dataframe,
        ["amount"],
    )

    assert result.at["amount", "outlier_count"] == 1
    assert float(result.at["amount", "skewness"]) > 0.0
    assert float(result.at["amount", "iqr"]) == 2.0
    assert result.at["amount", "lower_outlier_count"] == 0
    assert result.at["amount", "upper_outlier_count"] == 1


def test_build_data_validation_report_valid_data():
    dataframe = build_valid_validation_dataframe()

    result = build_data_validation_report(
        dataframe,
        "default.payment.next.month",
    )

    assert result["status"].eq("PASS").all()
    assert result["invalid_count"].sum() == 0


def test_build_data_validation_report_invalid_values():
    dataframe = build_valid_validation_dataframe()

    dataframe.loc[1, "ID"] = 1
    dataframe.loc[0, "SEX"] = 3
    dataframe.loc[0, "EDUCATION"] = 7
    dataframe.loc[0, "MARRIAGE"] = 4
    dataframe.loc[0, "PAY_0"] = 9
    dataframe.loc[0, "AGE"] = 0
    dataframe.loc[0, "LIMIT_BAL"] = -100
    dataframe.loc[0, "PAY_AMT1"] = -50
    dataframe.loc[0, "default.payment.next.month"] = 2

    result = build_data_validation_report(
        dataframe,
        "default.payment.next.month",
    ).set_index("column")

    assert result.at["ID", "invalid_count"] == 2
    assert result.at["SEX", "invalid_count"] == 1
    assert result.at["EDUCATION", "invalid_count"] == 1
    assert result.at["MARRIAGE", "invalid_count"] == 1
    assert result.at["PAY_0", "invalid_count"] == 1
    assert result.at["AGE", "invalid_count"] == 1
    assert result.at["LIMIT_BAL", "invalid_count"] == 1
    assert result.at["PAY_AMT1", "invalid_count"] == 1
    assert result.at["default.payment.next.month", "invalid_count"] == 1


def test_build_data_validation_report_empty_dataframe():
    with pytest.raises(ValueError):
        build_data_validation_report(
            pd.DataFrame(),
            "default.payment.next.month",
        )


def test_build_data_validation_report_missing_column():
    dataframe = build_valid_validation_dataframe()

    dataframe = dataframe.drop(columns=["PAY_6"])

    with pytest.raises(KeyError):
        build_data_validation_report(
            dataframe,
            "default.payment.next.month",
        )


def test_build_data_validation_report_non_numeric_column():
    dataframe = build_valid_validation_dataframe()

    dataframe["AGE"] = ["twenty", "forty"]

    with pytest.raises(TypeError):
        build_data_validation_report(
            dataframe,
            "default.payment.next.month",
        )


def test_build_data_validation_report_invalid_target():
    dataframe = build_valid_validation_dataframe()

    with pytest.raises(KeyError):
        build_data_validation_report(
            dataframe,
            "invalid_target",
        )
