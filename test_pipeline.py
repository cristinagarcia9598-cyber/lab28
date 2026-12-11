import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "Close": [100.0, 102.0, 104.0, 106.0, 108.0]
    })


def test_daily_returns(sample_data):
    returns = sample_data["Close"].pct_change()

    assert np.isnan(returns.iloc[0])
    assert returns.iloc[1] == pytest.approx(0.02, rel=1e-3)


def test_moving_average(sample_data):
    sma = sample_data["Close"].rolling(3).mean()

    assert sma.iloc[2] == pytest.approx(102.0, rel=1e-3)
