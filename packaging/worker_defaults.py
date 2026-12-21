"""Apply process-local defaults before importing numerical libraries."""
import os

# Let waiting OpenMP workers sleep so the game can use those cores.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
