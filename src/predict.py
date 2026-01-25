import torch
import os
import numpy as np
import joblib
from dotenv import load_dotenv
from transformers import DistilBertTokenizer
from model import HybridBotDetector
from data_pipline import RedditDataCollector, logging

load_dotenv()

def predict_user(username):
    # Setup
    device = torch.device("cpu") # Laptops usually use CPU for single predictions
    print(f"Analyzing user: {username}...")

    # Fetch Live Data (Using your collector)
    collector = RedditDataCollector(
        os.getenv("REDDIT_CLIENT_ID"), 
        os.getenv("REDDIT_CLIENT_SECRET"), 
        os.getenv("REDDIT_USER_AGENT")
    )
    
    raw_user = collector.collect_user(username, label=0)
    
    if not raw_user:
        print("User not found or suspended.")
        return

    meta = raw_user["metadata"]
    comments = raw_user["comments"]

    # Engineer Features (same as training)
    from features import FeatureEngineer
    engineer = FeatureEngineer()
    engineered = engineer.calculate_metadata(meta, comments)
    if engineered is None:
        print("Not enough comment data to generate features.")
        return

    combined_text = " [SEP] ".join([c['text'] for c in comments[:10]])

    # Prepare Data for Model
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    encoding = tokenizer.encode_plus(
        combined_text,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    # Metadata columns (must match train.py)
    meta_cols = [
        'account_age_days', 'link_karma', 'comment_karma', 
        'is_gold', 'is_mod', 'verified', 
        'avg_gap_seconds', 'std_gap_seconds', 'repetition_ratio', 
        'karma_ratio', 'comment_count'
    ]

    meta_values = {
        "account_age_days": engineered["account_age_days"],
        "link_karma": meta["link_karma"],
        "comment_karma": meta["comment_karma"],
        "is_gold": meta["is_gold"],
        "is_mod": meta["is_mod"],
        "verified": meta["verified"],
        "avg_gap_seconds": engineered["avg_gap_seconds"],
        "std_gap_seconds": engineered["std_gap_seconds"],
        "repetition_ratio": engineered["repetition_ratio"],
        "karma_ratio": engineered["karma_ratio"],
        "comment_count": engineered["comment_count"]
    }
    meta_vector = np.array([[meta_values[col] for col in meta_cols]])

    # Load and apply scaler
    if os.path.exists("meta_scaler.pkl"):
        scaler = joblib.load("meta_scaler.pkl")
        meta_vector = scaler.transform(meta_vector)
    else:
        print("Warning: meta_scaler.pkl not found. Using raw metadata values.")

    meta_tensor = torch.tensor(meta_vector, dtype=torch.float)

    # Load Model
    model = HybridBotDetector(meta_input_dim=len(meta_cols))
    try:
        model.load_state_dict(torch.load("bot_detector_model.pth", map_location=device))
    except FileNotFoundError:
        print("Error: Model file 'bot_detector_model.pth' not found. Run train.py first!")
        return

    model.eval() # Set to evaluation mode

    # Predict
    with torch.no_grad():
        output = model(
            encoding['input_ids'], 
            encoding['attention_mask'], 
            meta_tensor
        )
        probability = output.item()

    # Result
    print(f"\n--- REPORT FOR {username} ---")
    print(f"Bot Probability: {probability:.4f} ({probability*100:.1f}%)")
    if probability > 0.5:
        print("Verdict: BOT DETECTED")
    else:
        print("Verdict: HUMAN DETECTED")

if __name__ == "__main__":
    predict_user("AutoModerator") 