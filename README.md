# Telecom Customer Churn Prediction

A TensorFlow classifier for exploring which telecom customers are at risk of leaving.

## Notebook versions

- [Run the full analysis](churn.ipynb) for training, both threshold reports, the ROC curve, permutation importance and a retention scenario.
- [Original code](reference/original.ipynb) preserves all eight analysis cells from the [Aditya HTML export](https://github.com/Adi8642/projects/blob/06a0c97c9eb88638691d6ea4ec9885202eb3422d/Telco_Customer_Churn%20method%20aditya.html) without saved outputs or personal metadata. Both original HTML files contain the same analysis.

The maintained version fits imputation on training data, imports permutation importance explicitly and computes ROC AUC from probabilities. It compares both thresholds on the same predictions. Package installation lives in the setup instructions.

## Setup

Use Python 3.12 in a virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the analysis

Place your authorised IBM Telco Customer Churn sample in the repository root as `WA_Fn-UseC_-Telco-Customer-Churn.csv`. Launch `jupyter lab churn.ipynb` and run the cells in order. The raw customer file is excluded.

## Inside the notebook

- Parse charges and explore the churn distribution by contract.
- Hold out a stratified 20% test set. Fit medians, scaling and categorical encoding on training data.
- Train a class-weighted neural network with dropout and early stopping on validation recall.
- Compare classification metrics at 0.4 and 0.5 and mark both operating points on the ROC curve.
- Shuffle each of 12 encoded features five times and plot changes in ROC AUC.

## Example run

The model ran on 7,043 records with 1,409 held out, including 374 customers who churned. Test ROC AUC was 0.838 in this run. Training results can vary.

| Threshold | Precision | Recall | F1 | Customers flagged |
| --- | --- | --- | --- | --- |
| 0.4 | 37.7% | 97.1% | 0.543 | 962 |
| 0.5 | 48.7% | 81.6% | 0.610 | 626 |

At 0.4 the model flagged 336 more customers than at 0.5. The lower threshold caught more churn cases but produced more false alarms. Tenure and monthly charges showed the largest average drops in ROC AUC when shuffled.

The final scenario uses an assumed 25% retention rate and a customer lifetime value of $1,200. The resulting estimate is illustrative. It excludes intervention costs and does not measure realised savings.

Adapted from [the original project collection](https://github.com/Adi8642/projects/tree/06a0c97c9eb88638691d6ea4ec9885202eb3422d).

## More projects

[TenderPilot DE](https://github.com/avsaditya9686/Tenderpilot) · [Enterprise RAG Assistant](https://github.com/avsaditya9686/Enterprise-RAG-Assistant) · [StockPulse](https://github.com/avsaditya9686/StockPulse) · [LLM Chatbot with Session Memory](https://github.com/avsaditya9686/n8n-LLM-Chatbot) · [Earthquake and Tsunami Analysis](https://github.com/avsaditya9686/Earthquake-Tsunami-Analysis)
