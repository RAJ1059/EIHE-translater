import time
import asyncio
import edge_tts
import json
import os

print("Starting edge_tts.list_voices()...")
t0 = time.time()
try:
    voices = asyncio.run(edge_tts.list_voices())
    print(f"Success! Got {len(voices)} voices in {time.time() - t0:.2f}s")
    formatted = sorted([f"{v['ShortName']}-{v['Gender']}" for v in voices])
    cache_path = os.path.join(os.path.dirname(__file__), "..", "soni_translate", "edge_tts_voices_cache.json")
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(formatted, f, indent=2)
    print(f"Cached {len(formatted)} voices to {cache_path}")
except Exception as e:
    print(f"Error after {time.time() - t0:.2f}s: {e}")
