import numpy as np
import pandas as pd
import json
import time
from datetime import datetime

class FeatureEngineer:
    def __init__(self):
        pass

    def calculate_metadata(self, account_data, comments_data):
        """
        Derives behavioral features from raw account and comment data.
        Returns a dictionary of numerical features.
        """
        if not comments_data:
            return None

        df = pd.DataFrame(comments_data)
        
        # Posting Speed (Average seconds between comments)
        if len(df) > 1:
            timestamps = df['created_utc'].sort_values().values
            diffs = np.diff(timestamps)
            avg_inter_comment_gap = np.mean(diffs)
            std_inter_comment_gap = np.std(diffs)
        else:
            avg_inter_comment_gap = 0
            std_inter_comment_gap = 0

        # Text Repetition (Are they spamming the same phrase?)
        unique_comments = df['text'].nunique()
        total_comments = len(df)
        repetition_ratio = 1.0 - (unique_comments / total_comments)

        # Account Age (in days)
        account_age_days = (datetime.now().timestamp() - account_data['account_created_utc']) / 86400

        # Karma Ratios
        total_karma = account_data['link_karma'] + account_data['comment_karma']
        karma_ratio = account_data['comment_karma'] / (total_karma + 1) # Avoid div by zero

        return {
            'avg_gap_seconds': avg_inter_comment_gap,
            'std_gap_seconds': std_inter_comment_gap,
            'repetition_ratio': repetition_ratio,
            'account_age_days': account_age_days,
            'karma_ratio': karma_ratio,
            'comment_count': total_comments
        }

def build_feature_dataset(raw_json_path: str):
    """
    Load raw JSON data and output a training CSV with engineered features.
    """
    with open(raw_json_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    engineer = FeatureEngineer()
    rows = []

    for item in raw_data:
        label = item["label"]
        meta = item["metadata"]
        comments = item["comments"]

        engineered = engineer.calculate_metadata(meta, comments)
        if engineered is None:
            continue

        combined_text = " [SEP] ".join([c['text'] for c in comments[:10]])

        row = {
            "username": meta["username"],
            "link_karma": meta["link_karma"],
            "comment_karma": meta["comment_karma"],
            "is_gold": meta["is_gold"],
            "is_mod": meta["is_mod"],
            "verified": meta["verified"],
            **engineered,
            "combined_text": combined_text,
            "label": label
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    output_file = f"training_data_{int(time.time())}.csv"
    df.to_csv(output_file, index=False)
    print(f"Feature dataset saved to {output_file} with {len(df)} records.")
    return df

if __name__ == "__main__":
    build_feature_dataset("raw_data_1769314118.json")