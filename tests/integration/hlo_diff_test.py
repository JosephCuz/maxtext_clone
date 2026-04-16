import unittest
import os
import shutil
import tempfile
import hashlib
import re
import jax
import pytest
from maxtext.trainers.pre_train import train_compile


@pytest.mark.tpu_backend
class HloDiffTest(unittest.TestCase):
  """Tests for HLO Graph Diff Verification."""

  def setUp(self):
    # Disable cache to ensure compilation occurs every time
    jax.config.update("jax_enable_compilation_cache", False)
    # Force CPU platform to avoid TPU initialization conflict
    jax.config.update("jax_platforms", "cpu")

  def check_truncated_files_equal(self, file_path1, file_path2, num_lines=1000):
    """Asserts that the first num_lines of two text files are identical, ignoring FileNames section."""
    import difflib
    
    def get_filtered_lines(file_path):
      with open(file_path, "r") as f:
        lines = []
        for _ in range(num_lines):
          line = f.readline()
          if not line:
            break
          if line.startswith("FileNames"):
            break # Stop reading if we hit FileNames section
          lines.append(line)
        return lines
        
    lines1 = get_filtered_lines(file_path1)
    lines2 = get_filtered_lines(file_path2)
    
    if lines1 == lines2:
      return True
      
    print("\n" + "="*20 + " HLO Diff " + "="*20)
    for line in difflib.unified_diff(lines1, lines2, fromfile=file_path1, tofile=file_path2):
      print(line, end="")
    print("="*50 + "\n")
    return False

  def test_sample_hlo_diff(self):
    """Test HLO diff for a sample configuration."""
    temp_dir = tempfile.gettempdir()
    local_landing_dir = os.path.join(temp_dir, "hlo_diff_dump")
    
    # Clean up before run
    if os.path.exists(local_landing_dir):
      shutil.rmtree(local_landing_dir)
    os.makedirs(local_landing_dir, exist_ok=True)

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    train_compile_path = os.path.join(base_dir, "src/maxtext/trainers/pre_train/train_compile.py")
    config_path = os.path.join(base_dir, "src/maxtext/configs/base.yml")
    python_path = os.path.join(base_dir, "src/")

    # Arguments for train_compile
    # We simulate a topology to avoid needing real TPUs
    test_args = [
        "python3",
        train_compile_path,
        config_path,
        "compile_topology=a3",
        "compile_topology_num_slices=1",
        "attention=dot_product",
        "steps=1",
        "dataset_type=synthetic",
        "dump_hlo=False",
        f"dump_hlo_local_dir={local_landing_dir}",
        "dump_hlo_delete_local_after=False",
    ]

    print("Running train_compile via subprocess with args:", test_args)
    import subprocess
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONPATH"] = python_path
    env["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + f" --xla_dump_to={local_landing_dir} --xla_dump_hlo_as_text --xla_dump_hlo_module_re=jit_train_step"
    
    result = subprocess.run(test_args, env=env, capture_output=True, text=True)
    print("STDOUT:", result.stdout)
    print("STDERR:", result.stderr)
    
    self.assertEqual(result.returncode, 0, f"train_compile failed with exit code {result.returncode}")
    
    print("Files in landing dir:", os.listdir(local_landing_dir))

    # Locate the dumped HLO file
    files = os.listdir(local_landing_dir)
    print("Files again:", files)
    matches = [f for f in files if "after_optimizations" in f and f.endswith(".txt")]
    print("Matches:", matches)
    dumped_hlo = matches[0] if matches else None
    
    self.assertTrue(dumped_hlo, "Dumped HLO file not found!")
    
    dumped_hlo_path = os.path.join(local_landing_dir, dumped_hlo)
    
    reference_hlo_path = os.path.join(os.path.dirname(__file__), "reference_hlo.txt")
    
    if not os.path.exists(reference_hlo_path):
      print(f"Reference file not found. Creating it at {reference_hlo_path}")
      with open(dumped_hlo_path, "r") as f_in, open(reference_hlo_path, "w") as f_out:
        for _ in range(1000):
          line = f_in.readline()
          if not line:
            break
          f_out.write(line)
      print("Reference file created. Please commit it.")
    else:
      self.assertTrue(
          self.check_truncated_files_equal(dumped_hlo_path, reference_hlo_path),
          "HLO deviation detected! If this is intended, please run 'python3 tools/update_hlo_references.py' to update the reference HLO. Otherwise, make sure the change is not changing behavior.",
      )
      print(f"HLO comparison successful against {reference_hlo_path}")
    
    # Clean up
    shutil.rmtree(local_landing_dir)

if __name__ == '__main__':
  unittest.main()
