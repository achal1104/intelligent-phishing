"""Extract URL-based features for phishing detection.
Usage:
    python src/extract_features.py --input data/urls.csv --output data/features.csv
"""
import argparse
import pandas as pd
import re
import tldextract

def count_chars(s, ch):
    return s.count(ch)

def has_ip(url):
    # simple IP detection
    m = re.search(r"https?://(\d{1,3}(?:\.\d{1,3}){3})", url)
    return 1 if m else 0

def extract(url):
    features = {}
    features['url'] = url
    features['length'] = len(url)
    features['num_dots'] = count_chars(url, '.')
    features['num_hyphens'] = count_chars(url, '-')
    features['num_at'] = count_chars(url, '@')
    features['num_qm'] = count_chars(url, '?')
    features['num_eq'] = count_chars(url, '=')
    features['num_slash'] = count_chars(url, '/')
    features['has_ip'] = has_ip(url)

    te = tldextract.extract(url)
    features['subdomain_len'] = len(te.subdomain)
    features['domain_len'] = len(te.domain)
    features['suffix'] = te.suffix

    # suspicious tokens
    suspicious = ['login', 'verify', 'update', 'secure', 'bank', 'confirm']
    features['suspicious_token_count'] = sum(1 for t in suspicious if t in url.lower())

    return features

def main(input_path, output_path):
    df = pd.read_csv(input_path)
    if 'url' not in df.columns:
        raise ValueError('Input CSV must contain `url` column')

    records = [extract(u) for u in df['url'].astype(str).tolist()]
    feat_df = pd.DataFrame(records)

    # merge label if exists
    if 'label' in df.columns:
        feat_df = feat_df.merge(df[['url','label']], on='url', how='left')

    feat_df.to_csv(output_path, index=False)
    print(f"Saved features to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    main(args.input, args.output)
