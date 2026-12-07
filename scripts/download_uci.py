from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from loadrecal.data import download_uci
print(download_uci(Path(__file__).resolve().parents[1] / "data" / "raw"))
