# Telecom Customer Churn Prediction

A TensorFlow classifier for exploring which telecom customers are at risk of leaving.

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
- Compare classification metrics at a 0.4 probability threshold and inspect the ROC curve.

## Example run

On 7,043 records, the test split contained 1,409 customers, including 374 who churned. At the 0.4 threshold the model identified 341 of those 374, with 91.2% recall and 45% precision for churn. The high recall comes with frequent false alarms. Results can vary with training.

The final scenario uses an assumed 25% retention rate and a customer lifetime value of $1,200. The resulting estimate is illustrative. It excludes intervention costs and does not measure realised savings.

Adapted from [the original project collection](https://github.com/Adi8642/projects/tree/06a0c97c9eb88638691d6ea4ec9885202eb3422d).

## More projects

[TenderPilot DE](https://github.com/avsaditya9686/Tenderpilot) · [Enterprise RAG Assistant](https://github.com/avsaditya9686/Enterprise-RAG-Assistant) · [StockPulse](https://github.com/avsaditya9686/StockPulse) · [LLM Chatbot with Session Memory](https://github.com/avsaditya9686/n8n-LLM-Chatbot) · [Earthquake and Tsunami Analysis](https://github.com/avsaditya9686/Earthquake-Tsunami-Analysis)
