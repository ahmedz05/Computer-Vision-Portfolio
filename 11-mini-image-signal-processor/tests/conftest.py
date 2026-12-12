
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
project_path = str(PROJECT_ROOT)

if project_path in sys.path:
    sys.path.remove(project_path)

sys.path.insert(0, project_path)

# Other projects also use a package named "src".
# Clear cached modules so this project imports its own implementation.
for module_name in list(sys.modules):
    if module_name == "src" or module_name.startswith("src."):
        del sys.modules[module_name]
