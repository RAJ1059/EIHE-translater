import sys, os, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from soni_translate.text_to_speech import edge_tts_voices_list

t0 = time.time()
v = edge_tts_voices_list()
print(f"Voices: {len(v)} loaded in {time.time() - t0:.4f} sec")
