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

"""Unit tests for DPO data preparation."""
import unittest
import numpy as np
from maxtext.input_pipeline import input_pipeline_utils


class TestDPOTunixPrep(unittest.TestCase):
  """Tests for DPOTunixPrep transform."""

  def setUp(self):
    self.pad_id = 0
    self.prep = input_pipeline_utils.DPOTunixPrep(pad_id=self.pad_id, max_target_length=21)

  def test_column_remapping(self):
    """Verify that columns are renamed to match Tunix expectations."""
    sample = {"input": np.array([1, 2, 3]), "chosen": np.array([4, 5]), "rejected": np.array([6, 7, 8])}
    output = self.prep.map(sample)

    # Check that old keys are removed
    self.assertNotIn("input", output)
    self.assertNotIn("chosen", output)
    self.assertNotIn("rejected", output)

    # Check that new keys exist
    self.assertIn("prompt_ids", output)
    self.assertIn("chosen_ids", output)
    self.assertIn("rejected_ids", output)
    self.assertIn("prompt_mask", output)
    self.assertIn("chosen_mask", output)
    self.assertIn("rejected_mask", output)

  def test_padding_and_truncation(self):
    """Verify padding and truncation logic for prompt and responses."""
    # Example where data is shorter than max_len
    sample = {"input": np.array([1, 2]), "chosen": np.array([3, 4, 5]), "rejected": np.array([6])}
    output = self.prep.map(sample)

    self.assertEqual(output["prompt_ids"].shape[0], 10)
    self.assertEqual(output["chosen_ids"].shape[0], 11)
    self.assertEqual(output["rejected_ids"].shape[0], 11)

    # Example where data is longer than max_len
    long_sample = {"input": np.arange(25), "chosen": np.arange(25), "rejected": np.arange(25)}  # > max_length
    output_long = self.prep.map(long_sample)
    self.assertEqual(output_long["prompt_ids"].shape[0], 10)
    self.assertEqual(output_long["chosen_ids"].shape[0], 11)

  def test_left_vs_right_padding(self):
    """Verify prompt is left-padded and responses are right-padded."""
    sample = {"input": np.array([1, 2]), "chosen": np.array([3, 4]), "rejected": np.array([5, 6, 7])}
    output = self.prep.map(sample)

    # Prompt should be [0, 0, 0, 0, 0, 0, 1, 2] (Left-padded)
    np.testing.assert_array_equal(output["prompt_ids"][-2:], [1, 2])
    np.testing.assert_array_equal(output["prompt_ids"][:8], [self.pad_id] * 8)

    # Responses should be [3, 4, 0, 0, ...] (Right-padded)
    np.testing.assert_array_equal(output["chosen_ids"][:2], [3, 4])
    np.testing.assert_array_equal(output["chosen_ids"][2:], [self.pad_id] * (9))

    np.testing.assert_array_equal(output["rejected_ids"][:3], [5, 6, 7])
    np.testing.assert_array_equal(output["rejected_ids"][3:], [self.pad_id] * (8))

  def test_mask_generation(self):
    """Verify that masks correctly identify padding tokens."""
    sample = {"input": np.array([1, 2]), "chosen": np.array([3, 4]), "rejected": np.array([5, 6, 7])}
    output = self.prep.map(sample)

    # Prompt mask for [0, 0, 0, 0, 0, 0, 1, 2] should be [0, 0, 0, 0, 0, 0, 1, 1]
    expected_prompt_mask = [0] * 8 + [1] * 2
    np.testing.assert_array_equal(output["prompt_mask"], expected_prompt_mask)

    # Chosen mask for [3, 4, 0, 0, ...] should be [1, 1, 0, 0, ...]
    expected_chosen_mask = [1, 1] + [0] * (9)
    np.testing.assert_array_equal(output["chosen_mask"], expected_chosen_mask)

    # Rejected mask for [5, 6, 7, 0, 0, ...] should be [1, 1, 1, 0, 0, ...]
    expected_rejected_mask = [1, 1, 1] + [0] * (8)
    np.testing.assert_array_equal(output["rejected_mask"], expected_rejected_mask)


if __name__ == "__main__":
  unittest.main()
