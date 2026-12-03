"""Configuration loading for SilkRoad Lens."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PathsConfig:
    raw_data: Path = Path("data/raw/online_retail_II.xlsx")
    processed_data: Path = Path("data/processed/weekly_demand.parquet")
    reports_dir: Path = Path("reports")


@dataclass
class DataConfig:
    top_n_skus: int = 40
    min_history_weeks: int = 80
    min_total_demand: int = 1000
    synthetic: bool = False
    synthetic_skus: int = 36
    synthetic_weeks: int = 130
    season_length: int = 52


@dataclass
class ForecastConfig:
    horizon: int = 12
    folds: int = 3
    season_length: int = 52
    calibration_weeks: int = 12
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)


@dataclass
class ModelConfig:
    max_iter: int = 250
    learning_rate: float = 0.05
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 20
    random_state: int = 42
    lags: tuple[int, ...] = (1, 2, 4, 8, 13, 26, 52)
    rolls: tuple[int, ...] = (4, 8, 13)


@dataclass
class InventoryConfig:
    lead_time_weeks: int = 4
    review_period_weeks: int = 1
    gross_margin: float = 0.4
    holding_cost_rate: float = 0.20
    order_cost: float = 50.0
    service_level: float = 0.99
    simulation_weeks: int = 12
    sensitivity_levels: tuple[float, ...] = (0.90, 0.95, 0.975, 0.99, 0.995)


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    inventory: InventoryConfig = field(default_factory=InventoryConfig)
    root: Path = Path(".")

    @classmethod
    def load(cls, path: str | Path = "configs/base.yaml", root: str | Path | None = None) -> Config:
        config_path = Path(path).resolve()
        raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if root is None:
            # configs/base.yaml -> repository root
            root = config_path.parent.parent
        return cls.from_dict(raw, root=Path(root))

    @classmethod
    def from_dict(cls, raw: dict[str, Any], root: str | Path = ".") -> Config:
        paths = PathsConfig(**raw.get("paths", {}))
        data = DataConfig(**raw.get("data", {}))
        forecast_raw = raw.get("forecast", {})
        model_raw = raw.get("model", {})
        inventory_raw = raw.get("inventory", {})

        if "quantiles" in forecast_raw:
            forecast_raw = {**forecast_raw, "quantiles": tuple(forecast_raw["quantiles"])}
        if "lags" in model_raw:
            model_raw = {**model_raw, "lags": tuple(model_raw["lags"])}
        if "rolls" in model_raw:
            model_raw = {**model_raw, "rolls": tuple(model_raw["rolls"])}
        if "sensitivity_levels" in inventory_raw:
            inventory_raw = {
                **inventory_raw,
                "sensitivity_levels": tuple(inventory_raw["sensitivity_levels"]),
            }

        inventory = InventoryConfig(**inventory_raw)

        forecast = ForecastConfig(**forecast_raw)
        model = ModelConfig(**model_raw)
        return cls(
            paths=paths,
            data=data,
            forecast=forecast,
            model=model,
            inventory=inventory,
            root=Path(root),
        )

    @property
    def raw_data_path(self) -> Path:
        return self.root / self.paths.raw_data

    @property
    def processed_data_path(self) -> Path:
        return self.root / self.paths.processed_data

    @property
    def reports_dir(self) -> Path:
        return self.root / self.paths.reports_dir

    def ensure_directories(self) -> None:
        self.processed_data_path.parent.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
