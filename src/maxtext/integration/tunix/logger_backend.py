# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Custom Tunix logging backend for MaxText."""

import numpy as np


class MaxTextLoggingBackend:
  """A Tunix-compatible logging backend that forwards metrics to MaxText's MetricLogger.

  This class implements the `metrax.logging.LoggingBackend` protocol.
  """

  def __init__(self, metric_logger):
    """Initializes the backend.

    Args:
      metric_logger: An instance of MaxText's `MetricLogger`.
    """
    self.metric_logger = metric_logger
    self._current_step = -1
    self._metrics_cache = {"scalar": {}}

  def log_scalar(self, event: str, value: float | np.ndarray, **kwargs):
    """Logs a scalar value to MaxText.

    Args:
      event: Name of the metric (e.g. "train/loss").
      value: Numeric value.
      **kwargs: Must include 'step'.
    """
    step = kwargs.get("step")
    if step is None:
      return

    # If step changes, we don't flush yet because Tunix flushes are per-backend.
    # We want to accumulate all scalars for a single step.
    if step != self._current_step:
      self._current_step = step
      self._metrics_cache = {"scalar": {}}

    val = float(value)

    # Handle the high-fidelity timing specially
    if event == "step_time_sec":
      # This is the "signal" that the step metrics are complete.
      # We record the time into the math engine to update TFLOPs.
      self.metric_logger.record_train_metrics(self._metrics_cache, step, val)
      # Then we write everything to the various sinks (Tensorboard, GCS, etc)
      self.metric_logger.write_metrics(self._metrics_cache, step)
      self._metrics_cache = {"scalar": {}}
      return

    # Map Tunix names to MaxText names
    display_name = event
    if event == "loss":
      display_name = "learning/loss"
    elif event == "perplexity":
      display_name = "learning/perplexity"
    elif event == "grad_norm":
      display_name = "learning/grad_norm"

    self._metrics_cache["scalar"][display_name] = val

  def close(self):
    """Flushes and cleans up."""
    self.metric_logger.flush_metrics_and_cleanup()
