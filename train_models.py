from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from credit_risk.modeling import train_and_persist


if __name__ == "__main__":
    results = train_and_persist(project_root=ROOT)
    print(f"Best model: {results['best_model_name']}")
    print(f"ROC AUC: {results['metrics'][results['best_model_name']]['roc_auc']:.3f}")
