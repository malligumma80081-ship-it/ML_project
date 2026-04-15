import subprocess
import sys
import os

def run_step(command, description):
    print(f"\n{'='*50}")
    print(f"STEP: {description}")
    print(f"{'='*50}")
    try:
        result = subprocess.run(command, shell=True, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error during {description}: {e}")
        return False

def main():
    print("Starting Full ML Pipeline...")

    # Step 1: Data Generation
    if not run_step("python scripts/data_generator.py", "Data Generation"):
        return

    # Step 2: Training & Tuning
    if not run_step("python scripts/train.py", "Model Training & Optuna Tuning"):
        return

    # Step 3: Monitoring (against a simulated drift batch)
    if not run_step("python scripts/monitor.py", "Drift Monitoring"):
        return

    print("\n" + "="*50)
    print("PIPELINE COMPLETE SUCCESSFULY")
    print("="*50)
    print("\nYou can now start the FastAPI server using:")
    print("uvicorn app.main:app --reload")

if __name__ == "__main__":
    main()
