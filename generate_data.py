"""
Synthetic data generator for OpenAI data science interview prep.
Run this script to regenerate both datasets:
    python generate_data.py

Outputs:
    data/ai_product_analytics.csv
    data/content_moderation.csv
"""

import numpy as np
import pandas as pd
import uuid
from datetime import datetime, timedelta
import os

RNG = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_uuids(n):
    return [str(uuid.uuid4()) for _ in range(n)]


# ---------------------------------------------------------------------------
# Dataset 1: AI Product Analytics
# ---------------------------------------------------------------------------

def generate_ai_product_analytics(n_sessions=2000, n_users=400):
    user_ids = make_uuids(n_users)

    # Assign each user a subscription tier (stable across sessions)
    tier_weights = [0.60, 0.30, 0.10]
    user_tiers = RNG.choice(["free", "pro", "enterprise"], size=n_users, p=tier_weights)
    user_tier_map = dict(zip(user_ids, user_tiers))

    # Assign each user to experiment group (50/50 split, user-level assignment)
    user_groups = RNG.choice(["control", "treatment"], size=n_users)
    user_group_map = dict(zip(user_ids, user_groups))

    # Countries (weighted toward US/EU/Asia)
    countries = ["US", "UK", "Germany", "India", "Canada", "France", "Japan", "Brazil", "Australia", "Mexico"]
    country_weights = [0.30, 0.12, 0.10, 0.12, 0.08, 0.08, 0.07, 0.06, 0.04, 0.03]

    # Session-level assignment: sessions per user skewed by tier
    sessions_per_user = {
        uid: RNG.integers(2, 12) if user_tier_map[uid] == "free"
        else RNG.integers(5, 20) if user_tier_map[uid] == "pro"
        else RNG.integers(10, 30)
        for uid in user_ids
    }
    # Trim / expand to hit exactly n_sessions
    session_user_ids = []
    for uid, count in sessions_per_user.items():
        session_user_ids.extend([uid] * count)
    # Shuffle and sample
    session_user_ids = RNG.permutation(session_user_ids).tolist()
    if len(session_user_ids) > n_sessions:
        session_user_ids = session_user_ids[:n_sessions]
    else:
        extra = RNG.choice(user_ids, size=n_sessions - len(session_user_ids))
        session_user_ids = session_user_ids + extra.tolist()
    session_user_ids = RNG.permutation(session_user_ids).tolist()
    n_sessions = len(session_user_ids)

    # Dates: 2024-01-01 to 2024-06-30 (181 days), with slight growth trend
    start = datetime(2024, 1, 1)
    day_weights = np.linspace(1.0, 2.0, 181)  # increasing usage over time
    day_weights /= day_weights.sum()
    day_offsets = RNG.choice(181, size=n_sessions, p=day_weights)
    dates = [start + timedelta(days=int(d)) for d in day_offsets]

    # Feature used
    feature_probs = {"chat": 0.50, "code": 0.25, "image": 0.15, "analysis": 0.10}
    features = RNG.choice(list(feature_probs.keys()), size=n_sessions, p=list(feature_probs.values()))

    # Tokens used (by tier)
    tokens = []
    for uid in session_user_ids:
        tier = user_tier_map[uid]
        if tier == "free":
            t = int(RNG.normal(800, 300))
        elif tier == "pro":
            t = int(RNG.normal(3000, 1000))
        else:
            t = int(RNG.normal(8000, 2500))
        tokens.append(max(50, t))

    # Response time (ms): enterprise/pro get better latency
    response_times = []
    for uid in session_user_ids:
        tier = user_tier_map[uid]
        if tier == "free":
            rt = int(RNG.normal(1800, 400))
        elif tier == "pro":
            rt = int(RNG.normal(1200, 300))
        else:
            rt = int(RNG.normal(800, 200))
        response_times.append(max(200, rt))

    # Conversation turns
    conv_turns = [max(1, int(RNG.normal(4, 2))) for _ in range(n_sessions)]

    # User ratings: treatment group is slightly better
    # Missing ~20% (MNAR: low-quality sessions less likely to be rated)
    ratings = []
    for i, uid in enumerate(session_user_ids):
        group = user_group_map[uid]
        tier = user_tier_map[uid]
        # Base rating
        if group == "treatment":
            base = RNG.normal(4.1, 0.9)
        else:
            base = RNG.normal(3.7, 1.0)
        # Tier bonus
        if tier == "enterprise":
            base += 0.2
        elif tier == "pro":
            base += 0.1
        rating = np.clip(base, 1, 5)
        # MNAR: lower quality sessions less likely to be rated
        quality = (rating - 1) / 4.0
        rate_prob = 0.5 + 0.4 * quality  # 50%-90% chance of rating based on quality
        if RNG.random() < rate_prob:
            ratings.append(round(float(rating), 1))
        else:
            ratings.append(None)

    # Churn (30-day): lower in treatment, higher for free tier
    churned = []
    for uid in session_user_ids:
        group = user_group_map[uid]
        tier = user_tier_map[uid]
        base_churn = {"free": 0.30, "pro": 0.12, "enterprise": 0.05}[tier]
        if group == "treatment":
            base_churn *= 0.75  # treatment reduces churn
        churned.append(bool(RNG.random() < base_churn))

    # Country
    session_countries = RNG.choice(countries, size=n_sessions, p=country_weights)

    df = pd.DataFrame({
        "session_id": make_uuids(n_sessions),
        "user_id": session_user_ids,
        "date": [d.date() for d in dates],
        "subscription_tier": [user_tier_map[uid] for uid in session_user_ids],
        "feature_used": features,
        "tokens_used": tokens,
        "response_time_ms": response_times,
        "conversation_turns": conv_turns,
        "user_rating": ratings,
        "country": session_countries,
        "experiment_group": [user_group_map[uid] for uid in session_user_ids],
        "churned_30d": churned,
    })
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Dataset 2: Content Moderation
# ---------------------------------------------------------------------------

# Synthetic text templates per category
TEXT_TEMPLATES = {
    "safe": [
        "Can you recommend a good recipe for pasta?",
        "What time does the museum open on Sundays?",
        "I loved the new movie that came out last week!",
        "How do I change the settings in this app?",
        "Just finished my workout, feeling great today.",
        "Looking for book recommendations on machine learning.",
        "The weather has been really nice this week.",
        "Anyone have tips for learning a new language quickly?",
        "My cat keeps knocking things off the table, so funny.",
        "What are the best hiking trails near Denver?",
    ],
    "spam": [
        "Click here to claim your FREE iPhone NOW!!!",
        "Make $5000 a day working from home — limited spots!",
        "You've been selected for a special prize. Verify now.",
        "Buy followers cheap! 10k followers for $9.99",
        "URGENT: Your account will be suspended. Click link.",
        "Amazing weight loss secret doctors don't want you to know",
        "Earn passive income with this one weird trick",
        "Double your crypto investment guaranteed — DM me",
        "Get prescription meds without a doctor online cheap",
        "Free gift cards available — act now before they run out",
    ],
    "hate": [
        "People from [group] shouldn't be allowed here.",
        "I can't stand [group], they ruin everything.",
        "[Group] are all criminals and should be deported.",
        "Why do we let [group] into our country anyway?",
        "[Group] are inferior and everyone knows it.",
        "Society would be better without [group] in it.",
        "I hate [group] with a passion.",
        "[Group] don't deserve equal rights.",
        "Keep [group] out of our neighborhoods.",
        "The world would be cleaner without [group].",
    ],
    "explicit": [
        "[explicit sexual content — redacted for dataset]",
        "Send me explicit photos, I'll pay well.",
        "[Adult content involving real person names — redacted]",
        "Looking for casual hookups, no strings attached, DM me.",
        "[Graphic sexual description — redacted]",
        "Hot singles in your area want to meet you tonight.",
        "[Explicit solicitation — redacted]",
        "Selling adult content, cheapest prices online.",
        "[Explicit roleplay request — redacted]",
        "NSFW content available, just ask.",
    ],
    "misinformation": [
        "Vaccines contain microchips that track your location.",
        "The moon landing was staged in a Hollywood studio.",
        "Drinking bleach cures COVID — spread the word!",
        "5G towers are spreading the virus, tear them down.",
        "Climate change is a hoax invented by scientists for grants.",
        "The earth is actually flat — NASA has been lying to us.",
        "Eating [food] daily cures cancer according to hidden research.",
        "The election was stolen — here's the proof they don't want you to see.",
        "Essential oils can replace chemotherapy for all cancers.",
        "Historical event X never happened — it was fabricated.",
    ],
}

def generate_content_moderation(n_posts=1500):
    # Label distribution (safe is majority)
    label_probs = {"safe": 0.50, "spam": 0.20, "hate": 0.10, "explicit": 0.10, "misinformation": 0.10}
    labels = RNG.choice(list(label_probs.keys()), size=n_posts, p=list(label_probs.values()))

    # Build text from templates
    texts = []
    for label in labels:
        templates = TEXT_TEMPLATES[label]
        base = templates[RNG.integers(0, len(templates))]
        texts.append(base)

    # Platform
    platforms = RNG.choice(["chat", "forum", "api"], size=n_posts, p=[0.45, 0.40, 0.15])

    # Prior violations (correlated with label)
    prior_violations = []
    for label in labels:
        if label == "safe":
            v = RNG.choice([0, 1, 2], p=[0.85, 0.12, 0.03])
        elif label in ("spam", "explicit"):
            v = RNG.choice([0, 1, 2, 3, 4], p=[0.30, 0.30, 0.20, 0.12, 0.08])
        else:
            v = RNG.choice([0, 1, 2, 3, 4, 5], p=[0.25, 0.25, 0.20, 0.15, 0.10, 0.05])
        prior_violations.append(int(v))

    # Model score: probability that post is a violation (binary: safe=0, else=1)
    is_violation = np.array([0 if l == "safe" else 1 for l in labels])
    model_scores = []
    for i, label in enumerate(labels):
        viol = is_violation[i]
        if label == "safe":
            # Model mostly predicts low score, occasional false positive
            score = RNG.beta(1.5, 8)
        elif label == "spam":
            score = RNG.beta(7, 2)
        elif label == "hate":
            score = RNG.beta(6, 2.5)
        elif label == "explicit":
            score = RNG.beta(7.5, 1.5)
        elif label == "misinformation":
            # Hardest category — model weaker here
            score = RNG.beta(3.5, 3.5)
        model_scores.append(round(float(np.clip(score, 0.001, 0.999)), 4))

    # Model label (threshold=0.5)
    model_labels = ["violation" if s >= 0.5 else "safe" for s in model_scores]

    # Confidence: abs distance from 0.5, scaled
    confidence = [round(abs(s - 0.5) * 2, 4) for s in model_scores]

    # Review time (ms): harder cases take longer
    review_times = []
    for s in model_scores:
        uncertainty = 1 - abs(s - 0.5) * 2  # high when score near 0.5
        base = int(RNG.normal(3000 + 4000 * uncertainty, 500))
        review_times.append(max(500, base))

    # Timestamps: 90-day window
    start = datetime(2024-1-1, 1, 1)
    offsets = RNG.integers(0, 90 * 24 * 3600, size=n_posts)
    timestamps = [start + timedelta(seconds=int(o)) for o in offsets]

    # Human label: binary mapping for ROC curve purposes
    # Keep the fine-grained label as human_label, add binary column
    human_label_binary = ["safe" if l == "safe" else "violation" for l in labels]

    df = pd.DataFrame({
        "post_id": make_uuids(n_posts),
        "text": texts,
        "platform": platforms,
        "human_label": labels,
        "human_label_binary": human_label_binary,
        "model_score": model_scores,
        "model_label": model_labels,
        "confidence": confidence,
        "review_time_ms": review_times,
        "prior_violations": prior_violations,
        "timestamp": timestamps,
    })
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    print("Generating AI Product Analytics dataset...")
    df_ai = generate_ai_product_analytics(n_sessions=2000, n_users=400)
    df_ai.to_csv("data/ai_product_analytics.csv", index=False)
    print(f"  Saved: data/ai_product_analytics.csv  ({len(df_ai):,} rows, {df_ai.shape[1]} columns)")

    print("Generating Content Moderation dataset...")
    df_mod = generate_content_moderation(n_posts=1500)
    df_mod.to_csv("data/content_moderation.csv", index=False)
    print(f"  Saved: data/content_moderation.csv  ({len(df_mod):,} rows, {df_mod.shape[1]} columns)")

    print("\nDone! Datasets written to data/")
