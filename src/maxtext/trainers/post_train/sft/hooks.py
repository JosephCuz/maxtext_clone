# Copyright 2023–2025 Google LLC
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


"""Training and data loading hooks for SFT"""

from collections import defaultdict
from sys import version_info

if version_info >= (3, 12):
  # pylint: disable=no-name-in-module
  from typing import override
else:
  from typing_extensions import override

import jax.numpy as jnp
from flax import nnx

from tunix.sft import peft_trainer
from tunix.sft import hooks as sft_hooks

from maxtext.common.goodput import GoodputEvent, record_goodput
from maxtext.common.metric_logger import MetadataKey
from maxtext.utils import max_logging, max_utils


class SFTTrainingHooks(sft_hooks.TrainingHooks):
  """Hooks for SFT training."""

  def __init__(self, config, mesh, learning_rate_schedule, goodput_recorder):
    self.config = config
    self.mesh = mesh
    self.learning_rate_schedule = learning_rate_schedule
    self.goodput_recorder = goodput_recorder
    self.metric_logger = None
    self.metadata = {}
    self.train_metadata = defaultdict(float)
    self.eval_metadata = defaultdict(float)

  def with_metric_logger(self, metric_logger):
    """Sets the metric logger."""
    self.metric_logger = metric_logger

  @override
  def on_train_start(self, train_ctx: peft_trainer.PeftTrainer):
    """Called at the beginning of training."""
    self.metadata["first_train_step"] = train_ctx.train_steps
    max_logging.log(f"Training started at step {train_ctx.train_steps}")

    # Initialize the logger with model params so it can calculate TFLOPs later
    if self.metric_logger:
      state = nnx.state(train_ctx.model)
      params = state.filter(nnx.Param)
      self.metric_logger.write_setup_info_to_tensorboard(params)

  @override
  def on_train_end(self, train_ctx: peft_trainer.PeftTrainer):  # pylint: disable=unused-argument
    """Called at the end of training."""
    assert (
        "first_train_step" in self.metadata
    ), "SFTTrainingHooks.on_train_start() must be called before SFTTrainingHooks.on_train_end()"

    if self.metric_logger:
      self.metric_logger.flush_metrics_and_cleanup()

  @override
  def on_train_step_start(self, train_ctx: peft_trainer.PeftTrainer):
    """Called at the beginning of a training step."""
    if self.config.enable_goodput_recording:
      record_goodput(self.goodput_recorder, f"record_{GoodputEvent.STEP.value}_start_time", train_ctx.train_steps)

    # Calculate the number of non-padded tokens in the batch
    total_weights = jnp.sum(train_ctx.data_hooks.train_batch["targets_segmentation"] != 0)

    self.train_metadata[train_ctx.train_steps] = {
        "total_weights": total_weights,
    }

  @override
  def on_train_step_end(
      self,
      train_ctx: peft_trainer.PeftTrainer,
      train_step: int,
      train_loss: float,
      step_time: float,
  ):
    """Called at the end of training step.
    This hook is called by Tunix after the step counter has been incremented for logging purposes.
    Therefore, using `train_step - 1` to refer to the state of the previous step counter.
    However, we will use the current `train_step` value to record metrics in this hook to be
    consistent with Tunix's metric logging convention.
    """

    assert train_step - 1 in self.train_metadata, (
        "SFTTrainingHooks.on_train_step_start() must be called before" " SFTTrainingHooks.on_train_step_end()"
    )

    if self.metadata["first_train_step"] == train_step - 1:
      max_utils.print_mem_stats("After params initialized")

    metrics = {
        "scalar": {
            "learning/total_weights": self.train_metadata[train_step - 1]["total_weights"],
        }
    }
    # We record into the shared logger state.
    # The MaxTextLoggingBackend will perform the final 'write_metrics' call
    # once it receives the 'step_time_sec' signal from Tunix.
    if self.metric_logger and MetadataKey.PER_DEVICE_TFLOPS in self.metric_logger.metadata:
      self.metric_logger.record_train_metrics(metrics, train_step, 1e-6)

    del self.train_metadata[train_step - 1]

  @override
  def on_eval_step_start(self, train_ctx: peft_trainer.PeftTrainer):
    """Called at the beginning of an evaluation step."""
    self.eval_metadata["eval_step_count"] += 1.0
    # Calculate the number of non-padded tokens in the batch
    self.eval_metadata["total_weights"] += jnp.sum(train_ctx.data_hooks.eval_batch["targets_segmentation"] != 0)

  @override
  def on_eval_step_end(self, train_ctx: peft_trainer.PeftTrainer, eval_loss: float):
    """Called at the end of evaluation step."""
    assert (
        self.eval_metadata["eval_step_count"] > 0
    ), "SFTTrainingHooks.on_eval_step_start() must be called before SFTTrainingHooks.on_eval_step_end()"

  @override
  def on_eval_start(self, train_ctx: peft_trainer.PeftTrainer):
    """Called at the beginning of evaluation."""
    self.eval_metadata.clear()

  @override
  def on_eval_end(self, train_ctx: peft_trainer.PeftTrainer, eval_loss: float):
    """Called at the end of evaluation."""
    avg_loss = eval_loss / self.eval_metadata["eval_step_count"]
    metrics = {
        "scalar": {
            "evaluation/loss": avg_loss,
            "evaluation/total_weights": self.eval_metadata["total_weights"],
        }
    }
    self.metric_logger.record_eval_metrics(metrics, train_ctx.train_steps)
    self.metric_logger.write_metrics(metrics, train_ctx.train_steps, is_training=False)


class SFTDataHooks(sft_hooks.DataHooks):
  """Hooks for SFT data."""

  def __init__(self, config, mesh, goodput_recorder):
    self.config = config
    self.mesh = mesh
    self.goodput_recorder = goodput_recorder
    self.train_data_iterator = None
    self.eval_data_iterator = None
    self.train_batch = None
    self.eval_batch = None

  def with_train_data_iterator(self, train_data_iterator):
    """Sets the train data iterator."""
    self.train_data_iterator = train_data_iterator

  def with_eval_data_iterator(self, eval_data_iterator):
    """Sets the eval data iterator."""
    self.eval_data_iterator = eval_data_iterator

  @override
  def load_next_train_batch(self, train_ctx: peft_trainer.PeftTrainer):
    """Loads the next train batch."""
    try:
      self.train_batch = next(self.train_data_iterator)
    except Exception as e:  # pylint: disable=broad-exception-caught
      max_logging.log(f"Exception in load_next_train_batch: {str(e)}")
      self.train_batch = None
    return self.train_batch

  @override
  def load_next_eval_batch(self, train_ctx: peft_trainer.PeftTrainer):
    """Loads the next eval batch."""
    try:
      self.eval_batch = next(self.eval_data_iterator)
    except Exception as e:  # pylint: disable=broad-exception-caught
      max_logging.log(f"Exception in load_next_eval_batch: {str(e)}")
      self.eval_batch = None
    return self.eval_batch
