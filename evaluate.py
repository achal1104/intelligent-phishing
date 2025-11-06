"""Evaluate saved model on features CSV and print confusion matrix and report."""
import argparse
import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix

def main(data_path, model_path):
    df = pd.read_csv(data_path)
    clf = joblib.load(model_path)

    X = df.drop(columns=['url','label','suffix'], errors='ignore')
    y = df['label'].map({"phishing":1, "legitimate":0}).fillna(df['label'])

    preds = clf.predict(X)
    print('Classification report:')
    print(classification_report(y, preds))
    print('Confusion matrix:')
    print(confusion_matrix(y, preds))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    main(args.data, args.model)
