"""Generate the Navier-Stokes benchmark reference:  python scripts/make_ns_reference.py --out refs/ns"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.ns_spectral import main

if __name__ == '__main__':
    main()
