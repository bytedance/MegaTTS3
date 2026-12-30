import os
import sys
import types

# Make the repo root importable regardless of the CWD pytest is launched from.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# frontend_function imports whisper/librosa at module level, but the unit
# tests only exercise g2p(); stub the heavy optional deps when absent.
for _name in ("whisper", "librosa"):
    if _name not in sys.modules:
        try:
            __import__(_name)
        except ImportError:
            sys.modules[_name] = types.ModuleType(_name)
