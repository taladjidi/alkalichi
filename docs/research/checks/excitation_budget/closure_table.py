"""Build the record TrappedTable (87Rb, 150 C, -2.5 GHz, n_v 19) of the current tree and pickle it; log its wall time."""
import pickle
import sys
import time
from pathlib import Path

from alkalichi.pumping import build_trapped_table

TEMPERATURE = 423.15  # K; owner regime 150 C
DETUNING = -2.5e9  # Hz from F2_F3p
N_VELOCITY = 19  # record table Doppler nodes (P3 plan.md)

out = Path(sys.argv[1])
clock = time.perf_counter()
trapped = build_trapped_table(TEMPERATURE, DETUNING, n_velocity=N_VELOCITY)
seconds = time.perf_counter() - clock
out.write_bytes(pickle.dumps(trapped))
print(f"table built in {seconds:.1f} s, generator {trapped.generator.shape} {trapped.generator.nbytes/1e6:.0f} MB", flush=True)
