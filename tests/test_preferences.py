from joveo_scout.preferences import load_preferred_currency, save_preferred_currency


def test_preferred_currency_is_remembered_between_runs():
    save_preferred_currency("  usd ")

    assert load_preferred_currency() == "USD"
