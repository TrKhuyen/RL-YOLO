"""Typed TPE search-space configuration."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
import yaml

@dataclass(frozen=True)
class ParameterConfig:
    initial: float
    minimum: float
    maximum: float
    multipliers: tuple[float, ...] = (0.8, 1.0, 1.2)
    additive: bool = False

    def validate(self, name: str) -> None:
        if self.minimum > self.initial or self.initial > self.maximum:
            raise ValueError(f"{name}: initial must be inside [minimum, maximum]")
        if not self.multipliers:
            raise ValueError(f"{name}: actions cannot be empty")

def _default_parameters() -> dict[str, ParameterConfig]:
    return {
        "lr0": ParameterConfig(0.01, 0.0001, 0.02, (0.5, 0.8, 1.0, 1.2, 1.5)),
        "weight_decay": ParameterConfig(0.0005, 0.0001, 0.002, (0.8, 1.0, 1.2)),
        "momentum": ParameterConfig(0.937, 0.80, 0.98, (-0.02, 0.0, 0.02), True),
        "augmentation_strength": ParameterConfig(0.5, 0.0, 1.0, (-0.1, 0.0, 0.1), True),
    }

@dataclass(frozen=True)
class SearchSpaceConfig:
    parameters: dict[str, ParameterConfig] = field(default_factory=_default_parameters)

    def validate(self) -> None:
        if not self.parameters:
            raise ValueError("search space cannot be empty")
        for name, parameter in self.parameters.items():
            parameter.validate(name)

def load_config(path):
    data = yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {}
    if not isinstance(data, dict):
        raise ValueError('configuration root must be a mapping')
    parameters = _default_parameters()
    for name, raw in data.get('search_space', {}).get('parameters', {}).items():
        if name not in parameters:
            raise ValueError(f'unsupported hyperparameter: {name}')
        values = dict(raw)
        if 'multipliers' in values:
            values['multipliers'] = tuple(values['multipliers'])
        parameters[name] = ParameterConfig(**values)
    space = SearchSpaceConfig(parameters)
    space.validate()
    return SimpleNamespace(search_space=space)
