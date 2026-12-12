import os, sys
# Make the simulator and learning code in <repo>/lfd importable.
LFD_DIR = os.environ.get("LFD_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../lfd")))
if LFD_DIR not in sys.path:
    sys.path.insert(0, LFD_DIR)
