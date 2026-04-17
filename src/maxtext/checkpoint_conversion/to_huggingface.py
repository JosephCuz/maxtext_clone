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

"""Converts MaxText checkpoints to HuggingFace-compatible formats.

This script supports three operation modes based on the provided paths:
  1. MERGE: (Provide both load_parameters_path AND lora_input_adapters_path)
     Merges LoRA weights into the base model and saves as a full 16-bit HF model.
  2. LORA_ONLY: (Provide ONLY lora_input_adapters_path)
     Converts MaxText LoRA weights to a standalone HF PEFT adapter (adapter_model.safetensors).
  3. BASE_ONLY: (Provide ONLY load_parameters_path)
     Standard conversion of a base MaxText model to HF format.

Key Parameters:
  model_name: (Required) Name of the model (e.g., "llama3.1-8b").
  load_parameters_path: Path to the base MaxText checkpoint.
  lora_input_adapters_path: Path to the LoRA MaxText checkpoint.
  base_output_directory: Directory where the HF artifacts will be saved.
  scan_layers: (bool) Must match the training configuration (True/False).
  weight_dtype: Output dtype, recommended "bfloat16".

Example Usage:
  # Mode 1: Merge and Convert to Full Model
  python src/maxtext/checkpoint_conversion/to_huggingface.py \
    src/maxtext/configs/base.yml \
    model_name="llama3.1-8b" \
    load_parameters_path="/path/to/base" \
    lora_input_adapters_path="/path/to/lora" \
    base_output_directory="/path/to/merged_model" \
    weight_dtype="bfloat16"

  # Mode 2: Convert to Standalone PEFT Adapter
  python src/maxtext/checkpoint_conversion/to_huggingface.py \
    src/maxtext/configs/base.yml \
    model_name="llama3.1-8b" \
    load_parameters_path="" \
    lora_input_adapters_path="/path/to/lora" \
    base_output_directory="/path/to/adapter"

  # Mode 3: Convert Base Model only
  python src/maxtext/checkpoint_conversion/to_huggingface.py \
    src/maxtext/configs/base.yml \
    model_name="llama3.1-8b" \
    load_parameters_path="/path/to/base" \
    lora_input_adapters_path="" \
    base_output_directory="/path/to/hf_base"

  Note: Other parameters in base.yml (like per_device_batch_size, max_target_length, etc.)
  are used to initialize the model structure and should be consistent with the
  checkpoint being converted, but often don't need to be changed from their defaults.
"""

import jax
import os
from typing import Sequence
import time
import copy
import numpy as np
from maxtext.configs import pyconfig
import json
from safetensors.numpy import save_file
from transformers import AutoTokenizer, AutoProcessor

from absl import app
from absl import flags

from maxtext.configs import pyconfig
from maxtext.checkpoint_conversion.utils.param_mapping import (
    HOOK_FNS,
    PARAM_MAPPING,
)
from maxtext.checkpoint_conversion.utils.hf_shape import HF_SHAPE
from maxtext.checkpoint_conversion.utils.hf_model_configs import HF_MODEL_CONFIGS
from maxtext.checkpoint_conversion.utils.utils import (
    validate_and_filter_param_map_keys,
    process_maxtext_param,
    save_model_files,
    load_orbax_checkpoint,
    detect_and_extract_checkpoint,
    MemoryMonitorTqdm,
    print_peak_memory,
)
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils.globals import HF_IDS


flags.DEFINE_bool(
    "override_model_architecture",
    False,
    "If True, overrides Hugging Face config architecture parameters (heads, layers, dims) "
    "with values from the MaxText config. If False, raises a ValueError on mismatch.",
)

FLAGS = flags.FLAGS


def _get_model_mappings(
    model_name: str, scan_layers: bool, hf_config_dict: dict, maxtext_config: pyconfig.HyperParameters
):
  """Retrieves parameter, shape, and hook function mappings for the model.

  Args:
    model_name: The name of the model (e.g., "gemma2-2b").
    scan_layers: Boolean indicating if the model was trained with scanned layers.
    hf_config_dict: The Hugging Face model configuration dictionary.
    maxtext_config: The maxtext model configuration.

  Returns:
    A dictionary containing the parameter mapping, shape mapping, and hook
    function mapping required for the conversion.

  Raises:
    ValueError: If mappings for the specified `model_name` are not found.
  """
  if model_name not in PARAM_MAPPING or model_name not in HF_SHAPE or model_name not in HOOK_FNS:
    raise ValueError(f"Mappings not found for model: {model_name}. Available PARAM_MAPPING keys: {PARAM_MAPPING.keys()}")

  return {
      "param_mapping": PARAM_MAPPING[model_name](hf_config_dict, maxtext_config, scan_layers),
      "shape_mapping": HF_SHAPE[model_name](hf_config_dict),
      "hook_fn_mapping": HOOK_FNS[model_name](hf_config_dict, maxtext_config, scan_layers, saving_to_hf=True),
  }


def _validate_or_update_architecture(hf_config, max_config, override: bool):
  """Validates consistency between HF and MaxText configs or overrides HF config if requested.

  Args:
    hf_config: The Hugging Face configuration object.
    max_config: The MaxText configuration object (HyperParameters).
    override: Boolean, if True, update hf_config with max_config values.
              If False, raise error on mismatch.
  """
  # Mapping from Hugging Face config attribute -> MaxText config attribute
  # Note: We use derived MaxText attributes (e.g. emb_dim) which account for scale factors.
  attributes_to_check = [
      ("hidden_size", "emb_dim"),
      ("intermediate_size", "mlp_dim"),
      ("kv_lora_rank", "kv_lora_rank"),
      ("moe_intermediate_size", "moe_mlp_dim"),
      ("n_routed_experts", "num_experts"),
      ("n_shared_experts", "shared_experts"),
      ("num_attention_heads", "num_query_heads"),
      ("num_experts", "num_experts"),
      ("num_experts_per_tok", "num_experts_per_tok"),
      ("num_hidden_layers", "num_decoder_layers"),
      ("num_key_value_heads", "num_kv_heads"),
      ("num_local_experts", "num_experts"),
      ("q_lora_rank", "q_lora_rank"),
      ("qk_nope_head_dim", "qk_nope_head_dim"),
      ("qk_rope_head_dim", "qk_rope_head_dim"),
      ("v_head_dim", "v_head_dim"),
      ("vocab_size", "vocab_size"),
  ]

  if max_config.attention_type == "mla":
    attributes_to_check.extend(
        [
            ("qk_nope_head_dim", "qk_nope_head_dim"),
            ("qk_rope_head_dim", "qk_rope_head_dim"),
            ("v_head_dim", "v_head_dim"),
            ("kv_lora_rank", "kv_lora_rank"),
            ("q_lora_rank", "q_lora_rank"),
        ]
    )
  else:
    attributes_to_check.append(("head_dim", "head_dim"))

  mismatches = []

  for hf_attr, mt_attr in attributes_to_check:
    # Skip checks if the HF config doesn't have this attribute (e.g. layer_norm_eps vs rms_norm_eps)
    if not hasattr(hf_config, hf_attr):
      continue

    # Skip checks if MaxText config doesn't have the attribute (shouldn't happen for valid configs)
    if not hasattr(max_config, mt_attr):
      continue

    hf_value = getattr(hf_config, hf_attr)
    mt_value = getattr(max_config, mt_attr)

    # Handle None values
    if hf_value is None or mt_value is None:
      continue

    # Special handling for Gemma 2 where local and global layers are bundled
    if max_config.model_name.startswith("gemma2") and hf_attr == "num_hidden_layers":
      if isinstance(mt_value, int):
        mt_value = mt_value * 2

    # Handle vocab size padding
    if hf_attr == "vocab_size" and isinstance(mt_value, int) and isinstance(hf_value, int):
      # MaxText often pads vocab size to a multiple of 128 or 256 for TPU efficiency
      if mt_value >= hf_value and (mt_value - hf_value) < 256:
        mt_value = hf_value

    # Compare values (with tolerance for floats)
    is_match = False
    if isinstance(hf_value, float) or isinstance(mt_value, float):
      try:
        is_match = abs(float(hf_value) - float(mt_value)) < 1e-6
      except (ValueError, TypeError):
        is_match = hf_value == mt_value
    else:
      is_match = hf_value == mt_value

    if not is_match:
      if override:
        max_logging.log(f"⚠️ Overwriting HF Config '{hf_attr}': {hf_value} -> {mt_value} (from MaxText '{mt_attr}')")
        setattr(hf_config, hf_attr, mt_value)
      else:
        mismatches.append(f"{hf_attr} (HF={hf_value} vs MaxText={mt_value})")

  if mismatches:
    error_msg = (
        "Architecture mismatches detected between standard Hugging Face config and provided MaxText config:\n  - "
        + "\n  - ".join(mismatches)
        + "\n\nAction Required: Pass the flag `--override_model_architecture` to force the conversion using MaxText values."
    )
    raise ValueError(error_msg)


def main(argv: Sequence[str]) -> None:
  """Main function to convert a MaxText checkpoint to HuggingFace format.

  This function orchestrates the entire conversion process. It loads the
  MaxText checkpoint, transforms the parameter keys and weights according to
  pre-defined mappings, and saves the resulting model, configuration, and
  tokenizer in a format compatible with the Hugging Face ecosystem.

  Args:
    argv: Command-line arguments, which are parsed by `pyconfig`.
  """
  # --- 1. Initialization and System Checks ---
  config = pyconfig.initialize(argv)
  assert (
      config.load_full_state_path == ""
  ), "This script expects parameters, not a full state. Use generate_param_only_checkpoint first if needed."
  max_utils.print_system_information()
  overall_start = time.time()

  # --- 2. Determine Mode based on provided paths ---
  base_path = getattr(config, "load_parameters_path", "")
  lora_path = getattr(config, "lora_input_adapters_path", "")
  has_base = len(str(base_path).strip()) > 0
  has_lora = len(str(lora_path).strip()) > 0

  if has_base and has_lora: mode = "MERGE"
  elif has_lora: mode = "LORA_ONLY"
  elif has_base: mode = "BASE_ONLY"
  else: raise ValueError("Need to provide load_parameters_path or lora_input_adapters_path")
  max_logging.log(f"Execute Mode: {mode}")

  # --- 3. Load Weights ---
  maxtext_state_dict = {}
  if has_base:
      max_logging.log(f"Loading Base: {base_path}")
      maxtext_state_dict = detect_and_extract_checkpoint(load_orbax_checkpoint(config))

  detected_r = 16
  if has_lora:
      max_logging.log(f"Loading LoRA: {lora_path}")
      lora_checkpoint_raw = load_orbax_checkpoint(config, custom_path=lora_path)
      lora_params = detect_and_extract_checkpoint(lora_checkpoint_raw)
      
      # Auto-detect Rank (r) from lora_a shape
      for k, v in lora_params.items():
          if k.endswith("lora_a"):
              val = np.array(v["value"]) if isinstance(v, dict) else np.array(v)
              detected_r = val.shape[-1]
              max_logging.log(f"Auto-detected LoRA Rank (r): {detected_r}")
              break

      if mode == "MERGE":
          # Execute Flattened Merge Logic (W + deltaW)
          def merge_logic(base_dict, lora_dict):
              for lora_key, a_val in lora_dict.items():
                  if lora_key.endswith("-kernel_lora_a"):
                      base_key = lora_key.replace("-kernel_lora_a", "-kernel")
                      lora_b_key = lora_key.replace("-kernel_lora_a", "-kernel_lora_b")
                      if base_key in base_dict:
                          wa = np.array(a_val["value"]) if isinstance(a_val, dict) else np.array(a_val)
                          wb = np.array(lora_dict[lora_b_key]["value"]) if isinstance(lora_dict[lora_b_key], dict) else np.array(lora_dict[lora_b_key])
                          base_node = base_dict[base_key]
                          base_w = np.array(base_node["value"]) if isinstance(base_node, dict) else np.array(base_node)
                          
                          scaling = getattr(config, "lora_alpha", detected_r * 2) / detected_r
                          wa_f32, wb_f32 = wa.astype(np.float32), wb.astype(np.float32)
                          if wa.ndim == 3:
                              delta_w = np.einsum('ihr,rho->ioh', wa_f32, wb_f32)
                              # Handle Scanned Layer shape permutations
                              if base_w.shape != delta_w.shape: 
                                  if base_w.shape == (wa.shape[1], wa.shape[0], wb.shape[2]): delta_w = delta_w.transpose(2, 0, 1)
                                  elif base_w.shape == (wa.shape[0], wa.shape[1], wb.shape[2]): delta_w = delta_w.transpose(0, 2, 1)
                                  else: delta_w = delta_w.reshape(base_w.shape)
                          else: delta_w = wa_f32 @ wb_f32

                          final_w = (base_w.astype(np.float32) + (scaling * delta_w)).astype(wa.dtype)
                          if isinstance(base_dict[base_key], dict): base_dict[base_key]["value"] = final_w
                          else: base_dict[base_key] = final_w
                          max_logging.log(f"✅ Merged: {base_key}")
          merge_logic(maxtext_state_dict, lora_params)

  # --- 4. Mapping and Transformation ---
  output_directory = config.base_output_directory or f"tmp/{config.run_name}"
  model_key = config.model_name
  hf_config_obj = HF_MODEL_CONFIGS[model_key]
  hf_tokenizer_id = HF_IDS[model_key]
  tokenizer = AutoTokenizer.from_pretrained(hf_tokenizer_id, token=config.hf_access_token)
  processor = AutoProcessor.from_pretrained(hf_tokenizer_id, token=config.hf_access_token) if config.use_multimodal else None
  
  mappings = _get_model_mappings(model_key, config.scan_layers, hf_config_obj.to_dict(), config)
  param_map = mappings["param_mapping"]

  transformed_hf_weights = {}
  found_hf_modules = set()

  if mode == "LORA_ONLY":
      # PEFT-specific conversion logic.
      max_logging.log("🚀 Running PEFT-specific conversion...")
      for mt_key, content in lora_params.items():
          if mt_key.endswith("-kernel_lora_a"):
              lora_b_key = mt_key.replace("-kernel_lora_a", "-kernel_lora_b")
              lookup_key = mt_key.replace("-kernel_lora_a", "-kernel")
              if lookup_key in param_map:
                  wa = np.array(content["value"]) if isinstance(content, dict) else np.array(content)
                  wb = np.array(lora_params[lora_b_key]["value"]) if isinstance(lora_params[lora_b_key], dict) else np.array(lora_params[lora_b_key])
                  hf_paths = param_map[lookup_key]
                  if not isinstance(hf_paths, list): hf_paths = [hf_paths]

                  for i in range(min(wa.shape[1] if wa.ndim > 1 else 1, len(hf_paths))):
                      name = hf_paths[i].replace(".weight", "")
                      found_hf_modules.add(hf_paths[i].split(".")[-2])
                      if wa.ndim == 3:
                          transformed_hf_weights[f"base_model.model.{name}.lora_A.weight"] = wa[:, i, :].T
                          transformed_hf_weights[f"base_model.model.{name}.lora_B.weight"] = wb[:, i, :].T
                      else:
                          transformed_hf_weights[f"base_model.model.{name}.lora_A.weight"] = wa.T
                          transformed_hf_weights[f"base_model.model.{name}.lora_B.weight"] = wb.T
                  max_logging.log(f"✅ Mapped LoRA: {lookup_key}")
  else:
      # Mode 1 & 3: Standard Full-Weight transformation pipeline
      _validate_or_update_architecture(hf_config_obj, config, override=FLAGS.override_model_architecture)
      filtered_keys = validate_and_filter_param_map_keys(param_map.keys(), maxtext_state_dict.keys())
      processed_list = []
      for key in MemoryMonitorTqdm(filtered_keys, total=len(filtered_keys)):
          weight = [maxtext_state_dict[k] for k in key] if isinstance(key, tuple) else maxtext_state_dict[key]
          processed_list.extend(process_maxtext_param(key, weight, param_map, mappings["hook_fn_mapping"], mappings["shape_mapping"], config))
      transformed_hf_weights = dict(processed_list)

  # --- 5. Saving ---
  max_logging.log(f"\nSaving to {output_directory}...")
  os.makedirs(output_directory, exist_ok=True)
  if mode == "LORA_ONLY":
      save_file(transformed_hf_weights, os.path.join(output_directory, "adapter_model.safetensors"))
      adapter_config = {
          "base_model_name_or_path": hf_tokenizer_id,
          "peft_type": "LORA", "task_type": "CAUSAL_LM",
          "r": int(detected_r), "lora_alpha": int(getattr(config, "lora_alpha", detected_r * 2)),
          "target_modules": list(found_hf_modules), "lora_dropout": 0.0, "bias": "none", "inference_mode": True,
      }
      with open(os.path.join(output_directory, "adapter_config.json"), "w") as f: json.dump(adapter_config, f, indent=4)
      tokenizer.save_pretrained(output_directory)
  else:
      save_model_files(weight_arrays=transformed_hf_weights, config=hf_config_obj, tokenizer=tokenizer, processor=processor, output_dir=output_directory)

  max_logging.log(f"✅ Conversion Complete! Overall Elapse: {(time.time() - overall_start) / 60:.2f} min")
  print_peak_memory()


if __name__ == "__main__":
  jax.config.update("jax_default_prng_impl", "unsafe_rbg")
  os.environ["TF_CPP_MIN_LOG_LEVEL"] = "0"

  jax.config.update("jax_platforms", "cpu")
  os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"

  app.run(main)
