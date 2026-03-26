# ChurnIQ - Customer Churn Prediction

> End-to-end ML pipeline + FastAPI backend + Streamlit dashboard + optional Gemini analysis

## Stack
| Layer | Tech |
|---|---|
| ML | Scikit-learn, Logistic Regression, Random Forest, optional SMOTE |
| Data | Pandas, NumPy, 10,500 synthetic records |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit |
| AI Analysis | Gemini 1.5 Flash |

## Results
| Model | Accuracy | F1 | AUC-ROC |
|---|---|---|---|
| Logistic Regression | 67.3% | 0.544 | 0.755 |
| Random Forest | 74.4% | 0.416 | 0.767 |
| Ensemble (Voting) | 73.3% | 0.516 | 0.767 |

SMOTE F1 improvement: +54.7% (baseline 0.334 -> post-SMOTE 0.516)

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the API
```bash
uvicorn main:app --reload --port 8000
```

### 3. Start the Streamlit dashboard
```bash
streamlit run streamlit_app.py
```

### 4. Optional Gemini setup
Set `GEMINI_API_KEY` in your environment, or enter it directly in the Streamlit UI when you want AI analysis.

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Basic API status |
| GET | `/health` | API health check |
| POST | `/predict` | Single customer churn prediction |
| GET | `/docs` | Interactive Swagger UI |

## File Structure

```text
customer churn prediction/
├── main.py
├── streamlit_app.py
├── requirements.txt
├── index.html
└── ml/
    ├── __init__.py
    └── artifacts/
        ├── __init__.py
        ├── gemini_model.py
        ├── train_model.py
        ├── metadata.json
        ├── scaler.pkl
        ├── logistic_regression.pkl
        ├── random_forest.pkl
        └── ensemble.pkl
```

## Notes

- The Streamlit UI reads the same local model artifacts used by the FastAPI app.
- If saved artifacts are missing, the backend can retrain them.
- Gemini analysis is optional and runs only when you provide an API key.
