"""Configuration tests."""

from __future__ import annotations

from pathlib import Path

from silkroad_lens.config import Config


def test_base_config_loads_expected_operating_point() -> None:
    root = Path(__file__).resolve().parents[1]
    config = Config.load(root / "configs" / "base.yaml", root=root)
    assert config.root == root
    assert config.data.top_n_skus == 40
    assert config.forecast.horizon == 12
    assert config.inventory.service_level == 0.99
    assert isinstance(config.inventory.sensitivity_levels, tuple)
    assert 0.95 in config.inventory.sensitivity_levels
    assert config.raw_data_path == root / "data/raw/online_retail_II.xlsx"


def test_from_dict_converts_sequences() -> None:
    config = Config.from_dict(
        {
            "forecast": {"quantiles": [0.05, 0.5, 0.95]},
            "model": {"lags": [1, 4], "rolls": [4]},
            "inventory": {"sensitivity_levels": [0.9, 0.99]},
        },
        root=".",
    )
    assert config.forecast.quantiles == (0.05, 0.5, 0.95)
    assert config.model.lags == (1, 4)
    assert config.model.rolls == (4,)
    assert config.inventory.sensitivity_levels == (0.9, 0.99)
