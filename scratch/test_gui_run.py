import sys, os, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

print("1. Importing app_rvc parts...", flush=True)
t0 = time.time()
import app_rvc
print(f"Imported in {time.time() - t0:.2f}s", flush=True)
