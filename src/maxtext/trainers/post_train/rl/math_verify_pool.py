# Copyright 2023-2026 Google LLC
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

"""Process-isolated, timeout-bounded math_verify grader.

This module is intentionally free of any project-side imports (no JAX, no
maxtext, no tunix). It is re-imported by every spawned worker process, so any
heavy import here would defeat the point of process isolation.

Workers run on CPU only — `silent_worker_init` is set as the Pool initializer
so that JAX/XLA never tries to grab the accelerator from inside a grader
worker, math_verify is imported exactly once per worker process at
startup rather than on every grading call.
"""

import atexit
import itertools
import multiprocessing
import os
import time
import uuid
from etils import epath

# Module-level persistent pool state.
_POOL = None
_POOL_NUM_PROCS = None
_DEFAULT_MAX_PROCS = 8
# Recycle a worker after this many tasks. Bounds sympy's internal cache
# growth in long-lived workers without paying the cold-start cost too often.
_MAX_TASKS_PER_CHILD = 100
# SIGTERM grace period before escalating to SIGKILL on stuck workers.
_TERMINATE_GRACE_SECONDS = 2.0


def silent_worker_init():
  """Pool initializer: hide accelerators and pre-import math_verify.

  Runs once per worker immediately after spawn. The env vars must be set
  BEFORE math_verify load. Then we eagerly import math_verify so the first real
  grading call doesn't pay multi-second cold-start latency inside the
  per-item timeout.
  """
  os.environ["JAX_PLATFORMS"] = "cpu"
  os.environ["TPU_VISIBLE_DEVICES"] = ""
  os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
  os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
  # Quiet TF / TPU log noise in workers. Override unconditionally — the
  # parent trainer process often sets these to 0 for its own debugging,
  # and `setdefault` would inherit that loud value into every spawned
  # grader worker. We want the workers silent regardless.
  os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
  os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
  os.environ["TPU_MIN_LOG_LEVEL"] = "3"
  os.environ["TPU_STDERR_LOG_LEVEL"] = "3"
  os.environ["GRPC_VERBOSITY"] = "ERROR"
  try:
    # Eagerly import the heavy grader stack so all subsequent
    # `_verify_math_worker` calls in this worker are fast.
    import math_verify  # noqa: F401
    from math_verify import parse, verify  # noqa: F401
    from math_verify.parser import (  # noqa: F401
        ExprExtractionConfig,
        LatexExtractionConfig,
    )
  except Exception:
    # If the import fails, individual jobs will fail too and return 0.0;
    # don't crash the worker at startup.
    pass


def verify_math_worker(idx, golds, predictions, parse_log_path, verify_log_path):
  """Worker-side math_verify grader."""
  try:
    from math_verify import parse, verify
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig

    gold_targets = (ExprExtractionConfig(), LatexExtractionConfig())
    pred_targets = (ExprExtractionConfig(), LatexExtractionConfig())

    log_file = parse_log_path / f"{idx}.txt"
    log_content = (
        "START ============================\n"
        f"Index: {idx}\n"
        f"Golds: {golds}\n"
        f"Predictions: {predictions}\n"
        "END ==============================\n"
    )
    log_file.write_text(log_content)

    extracted_predictions = list(
        itertools.chain.from_iterable(parse(pred, pred_targets, parsing_timeout=None) for pred in predictions)
    )
    extracted_golds = list(
        itertools.chain.from_iterable(parse(gold, gold_targets, parsing_timeout=None) for gold in golds)
    )
    if not extracted_predictions or not extracted_golds:
      return 0.0

    log_file = verify_log_path / f"{idx}.txt"
    log_content = (
        "START ============================\n"
        f"Index: {idx}\n"
        f"Golds: {golds}\n"
        f"Extracted Golds: {extracted_golds}\n"
        f"Predictions: {predictions}\n"
        f"Extracted Predictions: {extracted_predictions}\n"
        "END ==============================\n"
    )
    log_file.write_text(log_content)
    return max(
        (1.0 if any(verify(gold, pred, timeout_seconds=None) for gold in extracted_golds) else 0.0)
        for pred in extracted_predictions
    )
  except Exception:
    return 0.0


def _shutdown_pool():
  """Tear down the persistent pool, if any. Safe to call repeatedly.

  SIGTERM first with a grace period, then SIGKILL any survivors. SIGKILL is
  handled by the kernel, so workers stuck in sympy/FLINT C extensions (which
  ignore Python signals) are still reaped. Without this, `Pool.terminate()`
  internally calls `p.join()` on each worker and blocks forever on the stuck
  ones.
  """
  global _POOL, _POOL_NUM_PROCS
  pool = _POOL
  _POOL = None
  _POOL_NUM_PROCS = None
  if pool is None:
    return
  try:
    workers = list(getattr(pool, "_pool", []))
    for w in workers:
      if w.is_alive():
        w.terminate()
    deadline = time.monotonic() + _TERMINATE_GRACE_SECONDS
    for w in workers:
      remaining = max(0.0, deadline - time.monotonic())
      w.join(timeout=remaining)
    for w in workers:
      if w.is_alive():
        w.kill()
        w.join(timeout=1.0)
    pool.terminate()
    pool.join()
  except Exception:
    pass


def _get_pool(num_procs):
  """Return the persistent pool, creating or resizing it as needed."""
  global _POOL, _POOL_NUM_PROCS
  if _POOL is None or _POOL_NUM_PROCS != num_procs:
    _shutdown_pool()
    ctx = multiprocessing.get_context("spawn")
    _POOL = ctx.Pool(
        processes=num_procs,
        initializer=silent_worker_init,
        maxtasksperchild=_MAX_TASKS_PER_CHILD,
    )
    _POOL_NUM_PROCS = num_procs
  return _POOL


atexit.register(_shutdown_pool)


def math_verify_pool(tmvp_config, items, timeout=15, num_procs=None, log_fn=None):
  """Grade a batch of (idx, golds, predictions) items in spawned CPU workers.

  Uses a persistent module-level pool. The first call pays the spawn +
  math_verify-import cost; subsequent calls reuse warm workers and grade.

  Args:
    items: list of (idx, golds, predictions) tuples. `idx` is unused
      here but preserved for caller-side bookkeeping; results are returned in
      the same order as `items`.
    timeout: per-item wall-clock timeout in seconds. Items that exceed this
      get a 0.0 score; if any item times out the pool is rebuilt on the next
      call to clear potentially-hung workers.
    num_procs: max worker count. None ⇒ min(_DEFAULT_MAX_PROCS, len(items),
      cpu_count()).
    log_fn: optional callable(str) for failure logging.

  Returns:
    list[float] of scores, length == len(items).
  """
  if not items:
    return []

  call_id = uuid.uuid4().hex
  print(f"math_verify_pool called for {len(items)} items for call_id: {call_id}")
  logs_dir = tmvp_config.base_output_directory + tmvp_config.run_name + "/math_verify"
  pool_log_path = epath.Path(logs_dir) / "pool"
  pool_log_path.mkdir(parents=True, exist_ok=True)
    
  parse_log_path = epath.Path(logs_dir) / "parse" / f"{call_id}"
  parse_log_path.mkdir(parents=True, exist_ok=True)

  verify_log_path = epath.Path(logs_dir) / "verify" / f"{call_id}"
  verify_log_path.mkdir(parents=True, exist_ok=True)

  result_log_path = epath.Path(logs_dir) / "worker" / f"{call_id}"
  result_log_path.mkdir(parents=True, exist_ok=True)

  # log pool
  log_file = pool_log_path / f"{call_id}.txt"
  log_content = (
      "START ============================\n"
      f"Total Items: {len(items)}\n"
      f"Items: {items}\n"
      "END ==============================\n"
  )
  log_file.write_text(log_content)

  cpu_count = multiprocessing.cpu_count()
  if num_procs is None:
    num_procs = min(_DEFAULT_MAX_PROCS, len(items), cpu_count)
  else:
    num_procs = max(1, min(num_procs, len(items), cpu_count))

  results = [0.0] * len(items)
  cnt = 0
  pool = _get_pool(num_procs)
  saw_timeout = False
  try:
    jobs = [pool.apply_async(verify_math_worker, (idx, golds, predictions, parse_log_path, verify_log_path)) for (idx, golds, predictions) in items]
    for i, job in enumerate(jobs):
      try:
        results[i] = float(job.get(timeout=timeout))
        log_file = result_log_path / f"{i}.txt"
        log_content = (
            "START ============================\n"
            f"Idx: {i}\n"
            f"Score: {results[i]}\n"
            "END ==============================\n"
        )
        log_file.write_text(log_content)
        cnt += 1
      except multiprocessing.TimeoutError:
        if log_fn is not None:
          log_fn(f"math_verify_pool timed out for golds: {items[i][1]} " f"and predictions: {items[i][2]}")
        saw_timeout = True
      except Exception as e:
        if log_fn is not None:
          log_fn(f"math_verify_pool failed ({e}) for golds: {items[i][1]} " f"and predictions: {items[i][2]}")
  finally:
    # If anything timed out, the worker that owned that task may still be
    # stuck. Tear the pool down so the next call gets fresh
    # workers; the cold-start cost is amortized over the next batch.
    print("math_verify_pool exiting with results received for: ", cnt, " items")
    if saw_timeout:
      _shutdown_pool()
  return results
