
import sys
import importlib
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

print("=" * 60)
print("CUSTOMER CHURN PREDICTION - ENVIRONMENT CHECK")
print("=" * 60)

# 1. Python version
print("\n1. Python Version")
print(sys.version)

if sys.version_info[:2] != (3, 11):
    print("WARNING: This project setup targets Python 3.11.")
else:
    print("PASS: Python version is compatible.")

# 2. Required libraries
packages = {
    "pandas": "pandas",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "plotly": "plotly",
    "sklearn": "scikit-learn",
    "imblearn": "imbalanced-learn",
    "xgboost": "xgboost",
    "shap": "shap",
    "lifelines": "lifelines",
    "evidently": "evidently",
    "streamlit": "streamlit",
    "joblib": "joblib",
    "jupyter": "jupyter",
    "pytest": "pytest"
}

print("\n2. Library Verification")

failed = []

for module_name, package_name in packages.items():
    try:
        importlib.import_module(module_name)
        installed_version = version(package_name)
        print(f"PASS: {package_name} - {installed_version}")
    except (ImportError, PackageNotFoundError, Exception) as error:
        print(f"FAIL: {package_name} - {error}")
        failed.append(package_name)

# 3. Project folders
print("\n3. Project Folder Verification")

required_folders = [
    "data/raw",
    "data/processed",
    "data/external",
    "notebooks",
    "src",
    "models",
    "reports/figures",
    "reports/experiment_results",
    "app/pages",
    "tests",
    "docs"
]

for folder in required_folders:
    if Path(folder).is_dir():
        print(f"PASS: {folder}")
    else:
        print(f"FAIL: {folder}")
        failed.append(folder)

# 4. Virtual environment
print("\n4. Virtual Environment")

if sys.prefix != sys.base_prefix:
    print("PASS: Virtual environment is active.")
else:
    print("FAIL: Virtual environment is not active.")
    failed.append("Virtual environment")

# Final result
print("\n" + "=" * 60)

if not failed:
    print("SUCCESS: ALL ENVIRONMENT CHECKS PASSED!")
    print("You are ready for Phase 2.")
else:
    print("SOME CHECKS FAILED.")
    print("Please resolve the following:")
    for item in failed:
        print("-", item)

print("=" * 60)
