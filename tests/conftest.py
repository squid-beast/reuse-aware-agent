import os
import tempfile

# At module level of the tests anchor, which pytest loads before it imports any test module:
# tests/integration/ is imported (then deselected) before tests/unit/. The first mini-swe-agent
# import creates its global config folder, else the user's own, loads the .env in it and prints a
# banner unless silent (minisweagent/__init__.py lines 26-36), and reads its global cost and call
# limits once (minisweagent/models/__init__.py lines 20-21). Assigned, not setdefault, and every
# other MSWEA_* variable dropped, so nothing a developer exported reaches the tests. The folder is
# removed when the process exits.
_MSWEA_CONFIG = tempfile.TemporaryDirectory(prefix="mswea-tests-")
for _name in [k for k in os.environ if k.startswith("MSWEA_")]:
    del os.environ[_name]
os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = _MSWEA_CONFIG.name
os.environ["MSWEA_SILENT_STARTUP"] = "1"
