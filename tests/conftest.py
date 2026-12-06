import os
import sys
from pathlib import Path

os.environ["SITESENSE_LLM"] = "off"  # tests never call a paid API
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
