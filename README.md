# ML Example Project with Agent Creation

This repository demonstrates a tiny machine-learning workflow and an "agent" that uses the trained model to respond to user requests.

## What this project includes

- Synthetic dataset generation for binary classification.
- Training script using `RandomForestClassifier`.
- Persisted model artifact (`artifacts/model.joblib`).
- A simple prediction agent (`MLPredictionAgent`) that:
  - loads the model,
  - parses user input,
  - returns predictions and probabilities.

## Project structure

```text
.
├── README.md
├── requirements.txt
├── artifacts/               # created after training
├── src
│   ├── agent.py
│   ├── run_agent.py
│   └── train.py
└── tests
    └── test_agent.py
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
python src/run_agent.py
```

## Using the agent

Once running, provide features in `key=value` format:

```text
feature_0=0.5, feature_1=-1.2, feature_2=0.8, feature_3=1.1
```

The agent will return:
- predicted class (`0` or `1`)
- confidence (probability)

Type `exit` to quit.

## Run tests

```bash
pytest -q
```
