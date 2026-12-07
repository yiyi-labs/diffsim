"""Run the frozen validation search, resumable without touching legacy artifacts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from thermotwin.experiments import search
if __name__=='__main__': search()
