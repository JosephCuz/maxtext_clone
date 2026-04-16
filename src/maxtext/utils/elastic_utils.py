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

"""Utility functions for Elastic Training."""

import contextlib
import functools

import jax
from maxtext.utils import gcs_utils
from maxtext.utils import max_logging
import pathwaysutils
from pathwaysutils.debug import watchdog
from pathwaysutils.elastic import manager


elastic_manager: manager.Manager | None = None


def elastic_enabled(config) -> bool:
  """Returns whether elastic mode is enabled."""
  return pathwaysutils.is_pathways_backend_used() and config.elastic_enabled


def clean_up_checkpoints(checkpoint_dir: str):
  """Cleans up incomplete checkpoints after an elastic event."""
  max_logging.log("Elastic utils: Checking for incomplete checkpoint after an elastic event...")
  checkpoint_dir = gcs_utils.add_trailing_slash(checkpoint_dir)

  # 1. List the "directories" (steps)
  checkpoints = gcs_utils.gcs_list_directories(checkpoint_dir)

  # 2. Filter for directories that are numbers
  checkpoints = [cp for cp in checkpoints if cp.isdigit()]

  if not checkpoints:
    max_logging.log("Found no existing checkpoints. Continuing")
    return

  # Sort naturally (numerical sort) and get the last one
  checkpoints.sort(key=int)
  latest_checkpoint_name = checkpoints[-1]
  latest_checkpoint_path = f"{checkpoint_dir}{latest_checkpoint_name}/"

  max_logging.log(f"Checking latest checkpoint: {latest_checkpoint_path}")

  # 3. Check for commit_success file
  success_markers = gcs_utils.gcs_glob_pattern(f"{latest_checkpoint_path}commit_success*")

  if not success_markers:
    max_logging.log(f"No commit_success file found. Deleting {latest_checkpoint_path}...")
    # TODO: Use Orbax 'Cancel Ongoing Checkpointing' API when available to
    # prevent deleting a checkpoint that is currently being written.
    gcs_utils.gcs_delete_directory(latest_checkpoint_path)
  else:
    max_logging.log(f"Found commit_success file. Keeping {latest_checkpoint_path}.")


def get_local_batch_size(config, global_batch_size: int | None = None) -> int:
  """Returns the local batch size based on the config."""
  if global_batch_size is None:
    global_batch_size = config.global_batch_size_to_load

  if config.elastic_enabled:
    try:
      local_device_count = get_devices_per_host()
      if local_device_count is None:
        raise ValueError(
            "Failed to get local device count. Please check if you are using"
            " the Pathways backend."
        )
    except Exception as e:
      raise ValueError(
          "Failed to get local device count. Please check if you are using the"
          " Pathways backend."
      ) from e
    return config.per_device_batch_size * local_device_count
  return global_batch_size // jax.process_count()


def live_devices():
  """Returns the list of live devices."""
  global elastic_manager
  # If pathways is not used or elastic_manager is not initialized, return all devices
  if pathwaysutils.is_pathways_backend_used():
    if elastic_manager is None:
      elastic_manager = manager.Manager()
    # Filter devices that are in active slices
    return [d for d in jax.devices() if d.slice_index in elastic_manager.active_slice_indices]
  return jax.devices()


def live_slice_indices() -> set[int]:
  return {d.slice_index for d in live_devices()}


def list_all_devices():
  """Returns the list of all devices."""
  global elastic_manager
  # If pathways is not used or elastic_manager is not initialized,
  # return all devices
  if pathwaysutils.is_pathways_backend_used():
    if elastic_manager is None:
      elastic_manager = manager.Manager()
    # Filter devices that are in all slices
    return [
        d
        for d in jax.devices()
        if d.slice_index in elastic_manager.all_slice_indices
    ]
  return jax.devices()


def get_devices_per_host():
  """Dynamically calculates the number of chips per physical worker VM,

  even when running under the Pathways proxy backend.
  """
  global elastic_manager
  if elastic_manager is None:
    elastic_manager = manager.Manager()

  # Get all devices in all slices
  all_devices = list_all_devices()

  first_dev = all_devices[0]
  first_process = first_dev.process_index

  # Some devices in multi-slice environments also use slice_index.
  # getattr is used so it doesn't crash on standard open-source JAX backends.
  first_slice = getattr(first_dev, "slice_index", getattr(first_dev, "slice_id", 0))

  # Count how many chips belong to this specific physical host
  devices_on_this_host = sum(
      1 for d in all_devices
      if d.process_index == first_process and
      getattr(d, "slice_index", getattr(d, "slice_id", 0)) == first_slice
  )

  return devices_on_this_host


def chain_callbacks(*funcs):
  """Helper function to chain callbacks."""

  def wrapper():
    for func in funcs:
      func()

  return wrapper


def elastic_retry(config, callback_fn=None):
  """Decorator for elastic retry.

  If an elastic event occurs, the decorator will retry the decorated function
  up to `config.elastic_max_retries` times.
  Before each retry, it cleans up partial checkpoints by calling
  `clean_up_checkpoints`. If `callback_fn` is provided, it is
  called after `clean_up_checkpoints`.

  Args:
    config: Config object.
    callback_fn: Optional callback function to be called after
      `clean_up_checkpoints` on an elastic event.

  Returns:
    A decorator for elastic retry.
  """
  global elastic_manager
  if not elastic_enabled(config):
    msg = (
        "Elastic training requires the Pathways backend, and elastic_enabled"
        " must be set to True: current config.elastic_enabled:"
        f" {config.elastic_enabled}, pathways backend used:"
        f" {pathwaysutils.is_pathways_backend_used()}"
    )
    raise ValueError(msg)

  max_logging.log("Elastic Retry Enabled")
  if elastic_manager is None:
    elastic_manager = manager.Manager()

  cleanup_partial = functools.partial(clean_up_checkpoints, config.checkpoint_dir)

  if callback_fn is None:
    effective_callback = cleanup_partial
  else:
    effective_callback = chain_callbacks(cleanup_partial, callback_fn)

  return elastic_manager.elastic_retry(
      max_retries=config.elastic_max_retries,
      timeout=config.elastic_timeout_seconds,
      minimum_slice_count=config.elastic_min_slice_count,
      on_elastic_event_callback=effective_callback,
  )


def wait_for_checkpoint_on_scale_up(config, checkpoint_manager):
  """Waits for a checkpoint to finish before interrupting for scale up."""
  if (
      config.elastic_enabled
      and elastic_manager is not None
      and elastic_manager.new_slice_event.is_set()
  ):
    max_logging.log(
        "Started a checkpoint and a new slice is available. Waiting for current"
        " checkpoint to finish before interrupting."
    )
    if checkpoint_manager is not None:
      checkpoint_manager.wait_until_finished()
    max_logging.log("Checkpoint save completed. Interrupting")
    raise manager.ScaleUpSignalError()


def scale_up_signal_error():
  """Returns the ScaleUpSignalError class."""
  return manager.ScaleUpSignalError


@contextlib.contextmanager
def maybe_watchdog(enabled: bool, *args, **kwargs):
  """Applies a watchdog timeout only if elastic training is enabled."""
  if enabled:
    with watchdog.watchdog(*args, **kwargs):
      yield
  else:
    # Do nothing, let the step take as long as it needs
    with contextlib.nullcontext():
      yield

