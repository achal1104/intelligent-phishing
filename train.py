"""Train a classifier on features CSV.
Usage:
    python src/train.py --data data/features.csv --model artifacts/phish_model.joblib
"""
import argparse
import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

def main(data_path, model_path):
    df = pd.read_csv(data_path)
    if 'label' not in df.columns:
        raise ValueError('Features CSV must include `label` column')

    X = df.drop(columns=['url','label','suffix'], errors='ignore')
    y = df['label'].map({"phishing":1, "legitimate":0}).fillna(df['label'])

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_val)
    print('Validation results:')
    print(classification_report(y_val, preds))

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(clf, model_path)
    print(f"Saved model to {model_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--model', default='artifacts/phish_model.joblib')
    args = parser.parse_args()
    main(args.data, args.model)
