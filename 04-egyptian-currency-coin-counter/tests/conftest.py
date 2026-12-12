
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Ensure this project's directory takes priority.
project_path = str(PROJECT_ROOT)

if project_path in sys.path:
    sys.path.remove(project_path)

sys.path.insert(0, project_path)

# Prevent another project's generic "src" package from being reused.
for module_name in list(sys.modules):
    if module_name == "src" or module_name.startswith("src."):
        del sys.modules[module_name]
