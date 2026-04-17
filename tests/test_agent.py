from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import MLPredictionAgent
from src.train import train_and_save_model


def test_agent_predicts(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    train_and_save_model(str(model_path))

    agent = MLPredictionAgent(model_path=str(model_path))
    result = agent.predict("feature_0=0.1, feature_1=-0.2, feature_2=1.3, feature_3=0.4")

    assert result.predicted_class in {0, 1}
    assert 0.0 <= result.confidence <= 1.0
