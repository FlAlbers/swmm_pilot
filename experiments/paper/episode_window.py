"""Validate completed paper episodes and recover their logged step durations."""

from datetime import datetime
import math

import numpy as np
import pandas as pd


def completed_step_durations(frame: pd.DataFrame, event: dict, control_interval_sec: int) -> pd.Series:
    """Require the full window, allowing one second of SWMM clock precision."""
    options = event["input_overrides"]["options"]
    start = datetime.strptime(options["START_DATE"] + " " + options["START_TIME"], "%m/%d/%Y %H:%M:%S")
    end = datetime.strptime(options["END_DATE"] + " " + options["END_TIME"], "%m/%d/%Y %H:%M:%S")
    expected_steps = math.ceil((end - start).total_seconds() / control_interval_sec)
    times = pd.to_datetime(frame["swmm_time"])
    actual_end = times.iloc[-1] if not frame.empty else pd.NaT
    if pd.isna(actual_end) or abs((actual_end - end).total_seconds()) > 1.0:
        raise ValueError(
            f"Episode did not reach its frozen simulation end time: expected {end}, "
            f"last logged {actual_end} ({len(frame)}/{expected_steps} control steps)."
        )
    if len(frame) != expected_steps:
        raise ValueError(f"Incomplete simulation window: {len(frame)} / {expected_steps} control steps.")
    last = frame.iloc[-1]
    if str(last["terminated"]).lower() != "true" or str(last["truncated"]).lower() != "false":
        raise ValueError("Episode did not terminate normally.")
    durations = (times - times.shift(fill_value=pd.Timestamp(start))).dt.total_seconds()
    if not np.isfinite(durations).all() or (durations <= 0).any():
        raise ValueError("Non-increasing episode timestamps.")
    return durations
