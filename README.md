# Spam Email Detection

A machine learning project that detects **spam emails** from email text using Python and scikit-learn. `train.py` trains the model on `mail_data.csv`, and `predict.py` uses the trained model to check whether an email is spam or ham.

Tech stack: Python, scikit-learn, pandas.

## How to run

```bash
git clone https://github.com/rohannp02y/spam_mail_detection.git
cd spam_mail_detection
pip install -r requirements.txt
python train.py
python predict.py
```

## Setup

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Prepare data

Make sure `mail_data.csv` is in the same folder, with:

- `Message` column (email text)
- `Category` column (spam or ham)

### Step 3: Train the model

```bash
python train.py
```

This creates two files:

- `model.pkl` — the trained model
- `vectorizer.pkl` — the text vectorizer

### Step 4: Make predictions

```bash
python predict.py
```

## Project structure

```
spam_mail_detection/
├── mail_data.csv
├── predict.py
├── requirements.txt
├── train.py
└── README.md
```

## Author

**Rohan Neupane**

- GitHub: https://github.com/rohannp02y
- LinkedIn: https://www.linkedin.com/in/rohan-neupane
