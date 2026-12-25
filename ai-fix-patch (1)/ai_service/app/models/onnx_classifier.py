"""Runs image classifiers trained with tools/train_model.py (ONNX, CPU-only, no PyTorch needed on the server).

Each folder in ai_service/trained/ is one task (for example brain_mri). A case is routed to a task by matching the
task's keywords against the case's specialty / modality text. If nothing matches, the result stays "unavailable".
"""
import json
import logging
from pathlib import Path

import numpy as np

from ..schemas import DiagnosisAnalysis, Prediction, UrgencyClassification
from .base import BaseDiagnosisModel, BaseUrgencyModel

log = logging.getLogger("ai.models")
TRAINED_DIR = Path(__file__).resolve().parents[2] / "trained"
MEAN, STD = 0.485, 0.456  # must match tools/train_model.py


class OnnxTask:
    def __init__(self, folder: Path, run=None):
        self.meta = json.loads((folder / "meta.json").read_text())
        self.labels = self.meta["labels"]
        self.keywords = [k.lower() for k in self.meta.get("keywords", [])]
        if run is None:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(folder / "model.onnx"), providers=["CPUExecutionProvider"])
            name = sess.get_inputs()[0].name
            run = lambda batch: sess.run(None, {name: batch})[0]
        self.run = run

    def matches(self, ctx: dict) -> bool:
        text = " ".join(str(v) for v in (ctx or {}).values() if v).lower()
        return any(k in text for k in self.keywords)

    def classify(self, arrays: list) -> tuple[np.ndarray, float]:
        x = (np.stack(arrays).astype(np.float32) - MEAN) / STD            # (n,224,224), already in [0,1]
        batch = np.repeat(x[:, None, :, :], 3, axis=1)                    # grey -> 3 channels
        logits = np.asarray(self.run(batch), dtype=np.float64)
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = (e / e.sum(axis=1, keepdims=True)).mean(axis=0)           # average over the case's images
        entropy = float(-(probs * np.log(probs + 1e-12)).sum() / np.log(len(probs)))
        return probs, entropy


def pick_task(tasks, ctx):
    """Choose the model for a case. Returns (task, warning). With a single model and no keyword match it is used with a warning."""
    task = next((t for t in tasks if t.matches(ctx or {})), None)
    if task is None and len(tasks) == 1:
        task = tasks[0]
        return task, (f"The case's specialty/modality did not mention {task.meta['task'].replace('_', ' ')}; "
                      f"this result assumes the images are of that type.")
    return task, None


NORMAL_LABELS = {"notumor", "no tumor", "normal", "healthy", "negative", "nofracture", "no fracture", "not fractured", "non fracture"}


def _norm(label: str) -> str:
    return label.lower().replace("_", " ").replace("-", " ").strip()


class OnnxDiagnosisModel(BaseDiagnosisModel):
    name = "onnx-classifier"
    version = "multi"

    def __init__(self, tasks: list):
        self.tasks = tasks

    def predict(self, prepared_input, case_context=None) -> DiagnosisAnalysis:
        arrays = [p["array"] for p in prepared_input if p.get("array") is not None]
        if not arrays:
            return DiagnosisAnalysis(available=False, reason="No analysable images in this case.")
        task, warn = pick_task(self.tasks, case_context)
        if task is None:
            have = ", ".join(sorted({k for t in self.tasks for k in t.keywords[:2]}))
            return DiagnosisAnalysis(available=False, reason=f"No trained model matches this case's specialty/modality. Available regions: {have}.")
        probs, unc = task.classify(arrays)
        order = np.argsort(-probs)
        m = task.meta
        acc = m.get("metrics", {}).get("accuracy")
        return DiagnosisAnalysis(
            available=True, reason=None, model_name=m["name"], model_version=m["version"], task=m["task"],
            predictions=[Prediction(label=task.labels[i], score=float(probs[i])) for i in order],
            uncertainty=round(unc, 3),
            limitations=([warn] if warn else []) + [
                "Research prototype trained on a public Kaggle dataset; not clinically validated.",
                f"Validation accuracy on its own dataset: {acc:.1%}." if acc is not None else "Validation metrics not recorded.",
                "Assumes the images are the body region this model was trained on; it cannot tell if they are not.",
                "A physician must review every result.",
            ])


class OnnxUrgencyModel(BaseUrgencyModel):
    """Review-priority triage derived from the image classifier's probabilities (rules, not a separately trained network).

    abnormal probability = 1 - probability of the 'normal/no finding' class.
      >= 50%  -> Priority Review      < 20% -> Routine Review      in between -> Insufficient Information (physician to look closely)
    """
    name, version = "priority-from-classifier", "rules-1"
    HIGH, LOW = 0.5, 0.2

    def __init__(self, tasks):
        self.tasks = tasks

    def predict(self, prepared_input, case_context=None) -> UrgencyClassification:
        arrays = [p["array"] for p in prepared_input if p.get("array") is not None]
        if not arrays:
            return UrgencyClassification(available=False, reason="No analysable images in this case.")
        task, warn = pick_task(self.tasks, case_context)
        if task is None:
            return UrgencyClassification(available=False, reason="No trained model matches this case's specialty/modality.")
        normal = [i for i, l in enumerate(task.labels) if _norm(l) in NORMAL_LABELS]
        if not normal:
            return UrgencyClassification(available=False, reason=f"Cannot tell which class of '{task.meta['task']}' means 'no finding', so no priority was set.")
        probs, _ = task.classify(arrays)
        abn = float(1.0 - probs[normal].sum())
        if abn >= self.HIGH:
            cat, conf = "Priority Review", abn
        elif abn < self.LOW:
            cat, conf = "Routine Review", 1.0 - abn
        else:
            cat, conf = "Insufficient Information", max(abn, 1.0 - abn)
        why = (f"Derived from the {task.meta['task'].replace('_', ' ')} image classifier: estimated chance of an abnormal finding is {abn:.0%} "
               f"(Priority at {self.HIGH:.0%} or more, Routine below {self.LOW:.0%}). A physician decides.")
        return UrgencyClassification(available=True, reason=None, category=cat, confidence=round(conf, 3),
                                     explanation=(warn + " " if warn else "") + why)


LOAD_ERRORS: list = []


class BrokenModel(BaseDiagnosisModel):
    """Shown instead of a silent 'unavailable' when a trained model exists but cannot be loaded."""
    name, version = "onnx-classifier", "error"

    def __init__(self, why):
        self.why = why

    def predict(self, prepared_input, case_context=None) -> DiagnosisAnalysis:
        return DiagnosisAnalysis(available=False, reason=f"A trained model was found but could not be loaded: {self.why}")


def register_trained(registry) -> int:
    LOAD_ERRORS.clear()
    if not TRAINED_DIR.is_dir():
        return 0
    tasks = []
    for folder in sorted(p for p in TRAINED_DIR.iterdir() if (p / "model.onnx").is_file() and (p / "meta.json").is_file()):
        try:
            tasks.append(OnnxTask(folder))
        except Exception as exc:
            log.warning("Could not load trained model %s: %s", folder.name, exc)
            LOAD_ERRORS.append(f"{folder.name}: {type(exc).__name__}: {exc}")
    if tasks:
        registry.diagnosis = OnnxDiagnosisModel(tasks)
        registry.urgency = OnnxUrgencyModel(tasks)
    elif LOAD_ERRORS:
        registry.diagnosis = BrokenModel("; ".join(LOAD_ERRORS))
    return len(tasks)
