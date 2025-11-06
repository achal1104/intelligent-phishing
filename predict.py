"""Predict on single URL or CSV of URLs using saved model.
Usage:
    python src/predict.py --model artifacts/phish_model.joblib --url "http://..."
    python src/predict.py --model artifacts/phish_model.joblib --input data/urls_to_check.csv --output data/predictions.csv
"""
import argparse
import pandas as pd
import joblib
from src.extract_features import extract as extract_feature  # local import fixed in package layout

def featurize_single(url):
    return pd.DataFrame([extract_feature(url)])

def main(model_path, url, input_csv, output_csv):
    clf = joblib.load(model_path)

    if url:
        df = featurize_single(url)
        X = df.drop(columns=['url','suffix'], errors='ignore')
        pred = clf.predict(X)[0]
        proba = clf.predict_proba(X)[0,1] if hasattr(clf, 'predict_proba') else None
        print({'url': url, 'prediction': int(pred), 'probability': float(proba) if proba is not None else None})
    else:
        df_in = pd.read_csv(input_csv)
        records = [extract_feature(u) for u in df_in['url'].astype(str).tolist()]
        feat_df = pd.DataFrame(records)
        X = feat_df.drop(columns=['url','suffix'], errors='ignore')
        preds = clf.predict(X)
        feat_df['prediction'] = preds
        feat_df.to_csv(output_csv, index=False)
        print(f"Wrote predictions to {output_csv}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--url', required=False)
    parser.add_argument('--input', required=False)
    parser.add_argument('--output', required=False, default='data/predictions.csv')
    args = parser.parse_args()
    main(args.model, args.url, args.input, args.output)
