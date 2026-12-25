"""Test the trained AI model WITHOUT the website.   python tools/check_ai.py path\to\brain_image.jpg [more images]"""
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
print("Python", platform.python_version())
try:
    import onnxruntime
    print("onnxruntime", onnxruntime.__version__, "- OK")
except Exception as e:
    sys.exit(f"PROBLEM: onnxruntime is not installed in this Python ({e}).\nFix:  python -m pip install onnxruntime")

import numpy as np
from PIL import Image
from ai_service.app import pipeline
from ai_service.app.models import onnx_classifier as oc
from ai_service.app.models.base import registry

print("Looking in:", oc.TRAINED_DIR)
found = [p.name for p in oc.TRAINED_DIR.glob("*") if (p / "model.onnx").is_file()] if oc.TRAINED_DIR.is_dir() else []
print("Model folders found:", found or "NONE - copy the trained/<task> folder into ai_service/trained/")
n = oc.register_trained(registry)
print("Models loaded:", n, "| errors:", oc.LOAD_ERRORS or "none")
if len(sys.argv) < 2:
    sys.exit("Now give me an image:  python tools/check_ai.py my_brain_scan.jpg")
for path in sys.argv[1:]:
    with Image.open(path) as im:
        g = np.asarray(im.convert("L"), dtype=np.float32)
    r = registry.run_diagnosis([{"array": pipeline._prepare(g), "file_id": 1}], {"specialty": "Neurology", "modality": "MRI brain"})
    print("\n", path)
    if not r.available:
        print("  NOT AVAILABLE:", r.reason)
        continue
    for p in r.predictions:
        print(f"  {p.label:<14} {p.score:6.1%}")
    u = registry.run_urgency([{"array": pipeline._prepare(g), "file_id": 1}], {"specialty": "Neurology", "modality": "MRI brain"})
    print("  PRIORITY:", f"{u.category} ({u.confidence:.0%})" if u.available else f"not available - {u.reason}")
    print("  notes:", *r.limitations, sep="\n   - ")
