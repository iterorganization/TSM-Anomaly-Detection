"""Data models for detector input payloads."""

from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator

from tsmadkit.types import NonEmptyStr


class DataDict(BaseModel):
    """
    Time-aligned signal data.

    ``time`` contains the sample timestamps. ``values`` maps each signal name
    to its sample values, where each signal value list must have the same
    length as ``time``. Lists and NumPy arrays are both accepted; arrays are
    only checked by shape.

    Example::

        {
            "time": [0.0, 0.1, 0.2],
            "values": {
                "signal_1": [0.1, 0.2, 0.3],
                "signal_2": [0.4, 0.5, 0.6],
            },
        }

    """
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    time: np.ndarray | list[int] | list[float]
    values: dict[NonEmptyStr, np.ndarray | list[Any]]

    @model_validator(mode="after")
    def validate_sample_lengths(self):
        if isinstance(self.time, np.ndarray) and self.time.ndim != 1:
            raise ValueError(
                f"time: must be one-dimensional, got shape {self.time.shape}"
            )
        if isinstance(self.time, np.ndarray) and not np.issubdtype(self.time.dtype, np.number):
            raise ValueError(
                f"time: must be numeric, got dtype {self.time.dtype}"
            )

        num_samples = len(self.time)
        for signal_name, signal_values in self.values.items():
            is_scalar = isinstance(signal_values, np.ndarray) and signal_values.ndim == 0
            if is_scalar or len(signal_values) != num_samples:
                raise ValueError(
                    f"values.{signal_name}: first axis must match the "
                    f"{num_samples} samples of 'time'"
                )
        return self
