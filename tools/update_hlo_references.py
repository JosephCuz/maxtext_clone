import os
import subprocess

def main():
  base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
  test_dir = os.path.join(base_dir, "tests/integration/")
  reference_file = os.path.join(test_dir, "reference_hlo.txt")
  test_file = os.path.join(test_dir, "hlo_diff_test.py")
  
  if os.path.exists(reference_file):
    print(f"Removing existing reference file: {reference_file}")
    os.remove(reference_file)
  else:
    print(f"No existing reference file found at {reference_file}. Creating new one.")
    
  print(f"Running test to generate new reference: {test_file}")
  
  env = os.environ.copy()
  env["PYTHONPATH"] = os.path.join(base_dir, "src/")
  
  result = subprocess.run(["python3", test_file], env=env, capture_output=True, text=True)
  
  print("STDOUT:", result.stdout)
  print("STDERR:", result.stderr)
  
  if result.returncode == 0:
    print("Reference file updated successfully.")
  else:
    print(f"Failed to update reference file. Test exited with code {result.returncode}")

if __name__ == "__main__":
  main()
