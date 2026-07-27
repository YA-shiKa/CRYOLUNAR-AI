"""Convert CryoLunar_Demo.py to a Jupyter notebook using jupytext."""
import subprocess, sys

try:
    result = subprocess.run(
        ["jupytext", "--to", "notebook", "CryoLunar_Demo.py"],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        print("Converted to CryoLunar_Demo.ipynb")
    else:
        print("jupytext not available:", result.stderr)
        print("Install with: pip install jupytext")
        print("Then run   : jupytext --to notebook CryoLunar_Demo.py")
except FileNotFoundError:
    print("jupytext not found. Install with: pip install jupytext")
    print("Or open CryoLunar_Demo.py directly in VS Code / Jupyter.")
