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

  def test_column_remapping(self):
    """Verify that columns are renamed to match Tunix expectations."""
    prep = input_pipeline_utils.DPOTunixPrep(
        pad_id=self.pad_id, max_target_length=21, data_column_names=("input", "chosen", "rejected")
    )
    sample = {"input": np.array([1, 2, 3]), "chosen": np.array([4, 5]), "rejected": np.array([6, 7, 8])}
    output = prep.map(sample)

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

  def test_two_column_prefix_extraction(self):
    """Verify common prefix extraction for 2-column datasets."""
    # The column names will be remappend into "chosen" and "rejected"
    prep = input_pipeline_utils.DPOTunixPrep(
        pad_id=self.pad_id, max_target_length=21, data_column_names=("liked", "disliked")
    )
    sample = {
        "liked": np.array([1, 2, 3, 10, 11]),
        "disliked": np.array([1, 2, 3, 20, 21, 22]),
    }
    output = prep.map(sample)

    # Prefix is [1, 2, 3], left-padded.
    self.assertEqual(output["prompt_ids"].shape[0], 10)
    np.testing.assert_array_equal(output["prompt_ids"], [self.pad_id] * 7 + [1, 2, 3])
    # Prompt mask for [0, 0, 0, 0, 0, 1, 2, 3] should be [0, 0, 0, 0, 0, 1, 1, 1]
    np.testing.assert_array_equal(output["prompt_mask"], [0] * 7 + [1, 1, 1])

    # chosen_ids (len 11) should be right-padded
    self.assertEqual(output["chosen_ids"].shape[0], 11)
    np.testing.assert_array_equal(output["chosen_ids"], [10, 11] + [self.pad_id] * 9)
    # chosen_mask for [10, 11, 0, 0, ...] should be [1, 1, 0, 0, ...]
    np.testing.assert_array_equal(output["chosen_mask"], [1, 1] + [0] * 9)

    # rejected_ids (len 11) should be right-padded
    self.assertEqual(output["rejected_ids"].shape[0], 11)
    np.testing.assert_array_equal(output["rejected_ids"], [20, 21, 22] + [self.pad_id] * 8)
    # rejected_mask for [20, 21, 22, 0, 0, ...] should be [1, 1, 1, 0, 0, ...]
    np.testing.assert_array_equal(output["rejected_mask"], [1, 1, 1] + [0] * 8)

  def test_three_column_remapping(self):
    """Verify standard 3-column remapping."""
    prep = input_pipeline_utils.DPOTunixPrep(
        pad_id=self.pad_id, max_target_length=20, data_column_names=("input", "chosen", "rejected")
    )
    sample = {"input": np.array([1, 2]), "chosen": np.array([3, 4]), "rejected": np.array([5, 6, 7])}
    output = prep.map(sample)

    self.assertNotIn("input", output)
    # Prompt should be left-padded
    np.testing.assert_array_equal(output["prompt_ids"], [self.pad_id] * 8 + [1, 2])
    np.testing.assert_array_equal(output["prompt_mask"], [0] * 8 + [1, 1])

    # Chosen and rejected are right-padded
    np.testing.assert_array_equal(output["chosen_ids"], [3, 4] + [self.pad_id] * 8)
    np.testing.assert_array_equal(output["chosen_mask"], [1, 1] + [0] * 8)
    np.testing.assert_array_equal(output["rejected_ids"], [5, 6, 7] + [self.pad_id] * 7)
    np.testing.assert_array_equal(output["rejected_mask"], [1, 1, 1] + [0] * 7)

  def test_three_column_truncation(self):
    """Verify that masks correctly identify padding tokens."""
    prep = input_pipeline_utils.DPOTunixPrep(
        pad_id=self.pad_id, max_target_length=9, data_column_names=("input", "chosen", "rejected")
    )
    sample = {"input": np.arange(1, 10), "chosen": np.arange(10, 20), "rejected": np.arange(20, 30)}
    output = prep.map(sample)

    # Prompt is truncated to 4 chars.
    np.testing.assert_array_equal(output["prompt_ids"], np.arange(1, 5))
    np.testing.assert_array_equal(output["prompt_mask"], [1] * 4)

    # Chosen and rejected are truncated to 5 chars.
    np.testing.assert_array_equal(output["chosen_ids"], np.arange(10, 15))
    np.testing.assert_array_equal(output["chosen_mask"], [1] * 5)
    np.testing.assert_array_equal(output["rejected_ids"], np.arange(20, 25))
    np.testing.assert_array_equal(output["rejected_mask"], [1] * 5)


if __name__ == "__main__":
  unittest.main()
