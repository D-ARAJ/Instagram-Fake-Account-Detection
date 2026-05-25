''' # streamlit_multi_model.py
import streamlit as st
import instaloader
import joblib
import numpy as np
import os
from datetime import datetime, timezone

st.set_page_config(page_title="IG Fake Detector", page_icon="📷", layout="centered")
st.title("Instagram Fake Account Detector — Multi-Model")
st.write("Predict if an Instagram account is REAL or FAKE using different feature sets.")

# ---------------------------
# Model mapping
# ---------------------------
MODEL_MAP = {
    "Followers–Following (ratio)": ("model_ratio.joblib", "scaler_ratio.joblib"),
    "Engagement (likes/comments)": ("model_engagement.joblib", "scaler_engagement.joblib"),
    "Verified-aware": ("model_verified.joblib", "scaler_verified.joblib"),
    "Combined (all features)": ("model_combined.joblib", "scaler_combined.joblib")
}

model_choice = st.selectbox("Choose prediction model", list(MODEL_MAP.keys()))

# Load selected model and scaler
def load_model(choice):
    m, s = MODEL_MAP[choice]
    if not (os.path.exists(m) and os.path.exists(s)):
        st.error(f"Missing model or scaler: {m}, {s}. Train the model first.")
        st.stop()
    clf = joblib.load(m)
    scaler = joblib.load(s)
    return clf, scaler

clf, scaler = load_model(model_choice)

# ---------------------------
# Instaloader setup
# ---------------------------
L = instaloader.Instaloader(download_pictures=False, download_videos=False,
                            download_comments=False, save_metadata=False)

if st.button("Login with saved INSTA_USER (optional)"):
    user = os.environ.get("INSTA_USER")
    pw = os.environ.get("INSTA_PASS")
    if not user or not pw:
        st.warning("Set INSTA_USER and INSTA_PASS environment variables.")
    else:
        try:
            L.login(user, pw)
            st.success(f"Logged in as {user}")
        except Exception as e:
            st.error(f"Login failed: {e}")

st.markdown("---")
use_username = st.checkbox("Fetch features from Instagram username (auto)", value=True)

# ---------------------------
# Helper functions
# ---------------------------
def safe_div(a, b):
    return a / b if b != 0 else 0.0

def explain(features, model_used, prediction):
    text = "### 🔍 Explanation\n"
    notes = []
    
    if "ratio" in model_used.lower() or "combined" in model_used.lower():
        if features.get("num_followers",0) < 50:
            notes.append("Very low followers — suspicious for real accounts.")
        if features.get("num_following",0) > 2000:
            notes.append("Following very many accounts — typical of fake accounts.")
        ratio = features.get("follower_following_ratio",0)
        if ratio < 0.1:
            notes.append("Extremely low follower/following ratio.")

    if "engagement" in model_used.lower() or "combined" in model_used.lower():
        if features.get("posts_count",0) < 3:
            notes.append("Very few posts.")
        if features.get("avg_likes",0) < 5 and features.get("avg_comments",0) < 2:
            notes.append("Low engagement on posts.")

    if "verified" in model_used.lower() or "combined" in model_used.lower():
        if features.get("is_verified",0):
            notes.append("Verified account — usually real.")
        if features.get("is_private",0):
            notes.append("Private account — harder to verify authenticity.")

    if features.get("has_profile_pic",1)==0:
        notes.append("No profile picture — suspicious.")
    if features.get("account_age_days",365) < 30:
        notes.append("Very new account — suspicious.")

    if not notes:
        text += "- No major red flags detected. Likely real."
    else:
        if prediction=="FAKE":
            text += "- The account shows these suspicious indicators:\n"
        else:
            text += "- The account appears mostly normal, but review the following:\n"
        for n in notes:
            text += f"  - {n}\n"
    return text

# ---------------------------
# Auto-fetch mode
# ---------------------------
if use_username:
    username = st.text_input("Instagram username (without @)")
    if st.button("Fetch & Predict"):
        if not username:
            st.warning("Enter username")
        else:
            try:
                profile = instaloader.Profile.from_username(L.context, username)

                # Basic profile info
                feat = {}
                feat["num_followers"] = int(getattr(profile,"followers",0) or 0)
                feat["num_following"] = int(getattr(profile,"followees",0) or 0)
                feat["posts_count"] = int(getattr(profile,"mediacount",0) or 0)
                feat["is_private"] = 1 if getattr(profile,"is_private",False) else 0
                feat["is_verified"] = 1 if getattr(profile,"is_verified",False) else 0
                feat["has_profile_pic"] = 0 if getattr(profile,"profile_pic_url","") in (None,"") else 1
                feat["bio_length"] = len(getattr(profile,"biography","") or "")
                feat["username_length"] = len(username)

                # Fetch posts for engagement
                likes_sum, comments_sum, sampled = 0,0,0
                oldest_post_ts = None
                try:
                    for post in profile.get_posts():
                        sampled +=1
                        likes_sum += getattr(post,"likes",0) or 0
                        comments_sum += getattr(post,"comments",0) or 0
                        ts = getattr(post,"date_utc",None)
                        if ts:
                            ts_val = ts.replace(tzinfo=timezone.utc).timestamp()
                            if oldest_post_ts is None or ts_val < oldest_post_ts:
                                oldest_post_ts = ts_val
                        if sampled>=30: break
                except Exception:
                    sampled=0

                feat["avg_likes"] = (likes_sum/sampled) if sampled>0 else 0.0
                feat["avg_comments"] = (comments_sum/sampled) if sampled>0 else 0.0
                feat["follower_following_ratio"] = safe_div(feat["num_followers"]+1, feat["num_following"]+1)
                feat["gap_follow_ff"] = abs(feat["num_followers"]-feat["num_following"])
                if oldest_post_ts:
                    now_ts = datetime.now(timezone.utc).timestamp()
                    feat["account_age_days"] = max(1,int((now_ts-oldest_post_ts)/86400))
                else:
                    feat["account_age_days"] = 365
                feat["post_frequency"] = round(feat["posts_count"]/(feat["account_age_days"]+1),6)
                feat["engagement_rate"] = round((feat["avg_likes"]+feat["avg_comments"])/(feat["num_followers"]+1),6)

                st.write("Fetched features:", feat)

                # Prepare input vector per selected model
                if model_choice=="Followers–Following (ratio)":
                    X = np.array([[feat["num_followers"], feat["num_following"]]])
                elif model_choice=="Engagement (likes/comments)":
                    X = np.array([[feat["num_followers"],feat["num_following"],feat["posts_count"],feat["avg_likes"],feat["avg_comments"],feat["follower_following_ratio"]]])
                elif model_choice=="Verified-aware":
                    X = np.array([[feat["num_followers"],feat["num_following"],feat["posts_count"],feat["is_verified"]]])
                else: # combined
                    combined_cols = [
                        "username_length","num_followers","num_following","posts_count",
                        "is_private","has_profile_pic","bio_length","avg_likes","avg_comments",
                        "account_age_days","follower_following_ratio","is_verified",
                        "engagement_rate","gap_follow_ff","post_frequency"
                    ]
                    X = np.array([[feat[c] for c in combined_cols]])

                X_scaled = scaler.transform(X)
                pred = clf.predict(X_scaled)[0]
                proba = clf.predict_proba(X_scaled)[0]
                label = "FAKE" if int(pred)==1 else "REAL"
                st.subheader(f"Prediction: {label} (Confidence: {max(proba):.2f})")
                st.markdown(explain(feat, model_choice, label))

            except Exception as e:
                st.error(f"Error fetching username: {e}")

# ---------------------------
# Manual Input Mode
# ---------------------------
else:
    st.info("Enter features manually for prediction:")

    username_len = st.number_input("username_length",1,30,value=8)
    num_followers = st.number_input("num_followers",0,step=1,value=1000)
    num_following = st.number_input("num_following",0,step=1,value=200)
    posts_count = st.number_input("posts_count",0,step=1,value=50)
    is_private = st.selectbox("is_private",[0,1])
    has_profile_pic = st.selectbox("has_profile_pic",[0,1])
    bio_length = st.number_input("bio_length",0,value=20)
    avg_likes = st.number_input("avg_likes",0,value=50)
    avg_comments = st.number_input("avg_comments",0,value=3)
    account_age_days = st.number_input("account_age_days",1,value=365)
    is_verified = st.selectbox("is_verified",[0,1])

    engagement_rate = round((avg_likes+avg_comments)/(num_followers+1),6)
    gap_follow_ff = abs(num_followers - num_following)
    post_frequency = round(posts_count/(account_age_days+1),6)
    follower_following_ratio = safe_div(num_followers+1, num_following+1)

    feat = {
        "username_length": username_len,
        "num_followers": num_followers,
        "num_following": num_following,
        "posts_count": posts_count,
        "is_private": is_private,
        "has_profile_pic": has_profile_pic,
        "bio_length": bio_length,
        "avg_likes": avg_likes,
        "avg_comments": avg_comments,
        "account_age_days": account_age_days,
        "follower_following_ratio": round(follower_following_ratio,3),
        "is_verified": is_verified,
        "engagement_rate": engagement_rate,
        "gap_follow_ff": gap_follow_ff,
        "post_frequency": post_frequency
    }

    if st.button("Predict Manual"):
        # Prepare input vector
        if model_choice=="Followers–Following (ratio)":
            X = np.array([[feat["num_followers"], feat["num_following"]]])
        elif model_choice=="Engagement (likes/comments)":
            X = np.array([[feat["num_followers"],feat["num_following"],feat["posts_count"],feat["avg_likes"],feat["avg_comments"],feat["follower_following_ratio"]]])
        elif model_choice=="Verified-aware":
            X = np.array([[feat["num_followers"],feat["num_following"],feat["posts_count"],feat["is_verified"]]])
        else:
            combined_cols = [
                "username_length","num_followers","num_following","posts_count",
                "is_private","has_profile_pic","bio_length","avg_likes","avg_comments",
                "account_age_days","follower_following_ratio","is_verified",
                "engagement_rate","gap_follow_ff","post_frequency"
            ]
            X = np.array([[feat[c] for c in combined_cols]])

        X_scaled = scaler.transform(X)
        pred = clf.predict(X_scaled)[0]
        proba = clf.predict_proba(X_scaled)[0]
        label = "FAKE" if int(pred)==1 else "REAL"
        st.subheader(f"Prediction: {label} (Confidence: {max(proba):.2f})")
        st.markdown(explain(feat, model_choice, label)) 












# streamlit_multi_model.py
import streamlit as st
import instaloader
import joblib
import numpy as np
import os
from datetime import datetime, timezone

st.set_page_config(page_title="IG Fake Detector", page_icon="📷", layout="centered")
st.title("Instagram Fake Account Detector — Multi-Model (Updated Features)")
st.write("Choose a model, enter a username (or manual features) and predict Real / Fake.")

# -------------------
# Model mapping
# -------------------
MODEL_MAP = {
    "Followers–Following (ratio)": ("model_ratio.joblib", "scaler_ratio.joblib"),
    "Engagement (likes/comments)": ("model_engagement.joblib", "scaler_engagement.joblib"),
    "Verified-aware": ("model_verified.joblib", "scaler_verified.joblib"),
    "Combined (all features)": ("model_combined.joblib", "scaler_combined.joblib")
}

model_choice = st.selectbox("Choose model", list(MODEL_MAP.keys()))

def load_model_and_scaler(choice):
    m, s = MODEL_MAP[choice]
    if not (os.path.exists(m) and os.path.exists(s)):
        st.error(f"Missing model/scaler files: {m}, {s}. Retrain with new dataset and save these files.")
        return None, None
    clf = joblib.load(m)
    scaler = joblib.load(s)
    return clf, scaler

clf, scaler = load_model_and_scaler(model_choice)
if clf is None:
    st.stop()

# -------------------
# Instaloader instance
# -------------------
L = instaloader.Instaloader(download_pictures=False, download_videos=False,
                            download_comments=False, save_metadata=False)

if st.button("Login with saved env INSTA_USER (optional)"):
    user = os.environ.get("INSTA_USER")
    pw = os.environ.get("INSTA_PASS")
    if not user or not pw:
        st.warning("Set INSTA_USER and INSTA_PASS environment variables.")
    else:
        try:
            L.login(user, pw)
            st.success(f"Logged in as {user}")
        except Exception as e:
            st.error(f"Login failed: {e}")

st.markdown("---")
use_username = st.checkbox("Fetch features from Instagram username (auto)", value=True)

# -------------------
# Helper functions
# -------------------
def safe_div(a, b):
    return a / b if b != 0 else 0.0

def display_privacy(is_private):
    """Display if account is Private or Public."""
    privacy_status = "Private" if is_private else "Public"
    st.write(f"**Account Privacy:** {privacy_status}")

def display_profile_pic(profile_pic_url):
    """Display a clickable link to view profile picture."""
    if profile_pic_url:
        st.markdown(
            f"**Profile Picture:** [Click here to view]({profile_pic_url})",
            unsafe_allow_html=True
        )
    else:
        st.info("No profile picture available")

# -------------------
# FEATURE FETCH + PREDICTION FUNCTION
# -------------------
def predict_combined(feat):
    combined_cols = [
        "username_length","num_followers","num_following","posts_count",
        "is_private","has_profile_pic","bio_length","avg_likes","avg_comments",
        "account_age_days","follower_following_ratio","is_verified",
        "engagement_rate","gap_follow_ff","post_frequency"
    ]
    X = np.array([[feat[c] for c in combined_cols]])
    X_scaled = scaler.transform(X)
    pred = clf.predict(X_scaled)[0]
    proba = clf.predict_proba(X_scaled)[0]
    label = "FAKE" if int(pred)==1 else "REAL"
    return label, max(proba)

# -------------------
# AUTO USERNAME FETCH
# -------------------
if use_username:
    username = st.text_input("Instagram username (without @)")
    if st.button("Fetch & Predict"):
        if not username:
            st.warning("Enter username")
        else:
            try:
                profile = instaloader.Profile.from_username(L.context, username)

                # Basic profile info
                num_followers = int(getattr(profile, "followers",0) or 0)
                num_following = int(getattr(profile, "followees",0) or 0)
                posts_count = int(getattr(profile, "mediacount",0) or 0)
                is_private = 1 if getattr(profile, "is_private", False) else 0
                is_verified = 1 if getattr(profile, "is_verified", False) else 0
                has_profile_pic = 0 if (getattr(profile, "profile_pic_url", None) in (None,"")) else 1
                bio_text = getattr(profile, "biography","") or ""
                bio_length = len(bio_text)
                username_len = len(username)

                # Display privacy and profile picture
                display_privacy(is_private)
                profile_pic_url = getattr(profile, "profile_pic_url", "")
                display_profile_pic(profile_pic_url)

                # Sample posts for avg likes/comments & account age
                likes_sum = 0
                comments_sum = 0
                sampled = 0
                oldest_post_ts = None
                try:
                    for post in profile.get_posts():
                        sampled += 1
                        likes_sum += getattr(post, "likes",0) or 0
                        comments_sum += getattr(post, "comments",0) or 0
                        created = getattr(post, "date_utc", None)
                        if created:
                            ts = created.replace(tzinfo=timezone.utc).timestamp()
                            if oldest_post_ts is None or ts < oldest_post_ts:
                                oldest_post_ts = ts
                        if sampled >= 30: break
                except Exception:
                    sampled = 0

                avg_likes = (likes_sum / sampled) if sampled>0 else 0.0
                avg_comments = (comments_sum / sampled) if sampled>0 else 0.0
                follower_following_ratio = safe_div(num_followers+1, num_following+1)
                gap_follow_ff = abs(num_followers - num_following)

                if oldest_post_ts:
                    now_ts = datetime.now(timezone.utc).timestamp()
                    account_age_days = max(1, int((now_ts-oldest_post_ts)/86400))
                else:
                    account_age_days = 365

                post_frequency = round(posts_count/(account_age_days+1),6)
                engagement_rate = round((avg_likes + avg_comments)/(num_followers+1),6)

                feat = {
                    "username_length": username_len,
                    "num_followers": num_followers,
                    "num_following": num_following,
                    "posts_count": posts_count,
                    "is_private": is_private,
                    "has_profile_pic": has_profile_pic,
                    "bio_length": bio_length,
                    "avg_likes": avg_likes,
                    "avg_comments": avg_comments,
                    "account_age_days": account_age_days,
                    "follower_following_ratio": round(follower_following_ratio,3),
                    "is_verified": is_verified,
                    "engagement_rate": engagement_rate,
                    "gap_follow_ff": gap_follow_ff,
                    "post_frequency": post_frequency
                }

                st.write("Fetched features:", feat)
                label, conf = predict_combined(feat)
                st.subheader(f"Prediction: {label} (Confidence: {conf:.2f})")

                # Explanation
                st.markdown("**Explanation:**")
                if label=="FAKE":
                    st.write("- Low followers, posts, or engagement may indicate spam/fake behavior.")
                    st.write("- Account might be very new, private, or suspicious username pattern.")
                else:
                    st.write("- Normal followers, posts, engagement, and account age indicate a real account.")
                    if is_verified: st.write("- Verified accounts are more likely real.")

            except Exception as e:
                st.error(f"Error fetching username: {e}")

# -------------------
# MANUAL INPUT MODE
# -------------------
else:
    st.write("Or enter manual feature values below (combined inputs).")
    username_len = st.number_input("username_length", 1, 30, value=8)
    num_followers = st.number_input("num_followers", 0, step=1, value=1000)
    num_following = st.number_input("num_following", 0, step=1, value=200)
    posts_count = st.number_input("posts_count", 0, step=1, value=50)
    is_private = st.selectbox("is_private", [0,1])
    has_profile_pic = st.selectbox("has_profile_pic", [0,1])
    bio_length = st.number_input("bio_length", 0, value=20)
    avg_likes = st.number_input("avg_likes", 0, value=50)
    avg_comments = st.number_input("avg_comments", 0, value=3)
    account_age_days = st.number_input("account_age_days", 1, value=365)
    is_verified = st.selectbox("is_verified", [0,1])

    engagement_rate = round((avg_likes + avg_comments)/(num_followers+1),6)
    gap_follow_ff = abs(num_followers - num_following)
    post_frequency = round(posts_count/(account_age_days+1),6)
    follower_following_ratio = safe_div(num_followers+1, num_following+1)

    feat = {
        "username_length": username_len,
        "num_followers": num_followers,
        "num_following": num_following,
        "posts_count": posts_count,
        "is_private": is_private,
        "has_profile_pic": has_profile_pic,
        "bio_length": bio_length,
        "avg_likes": avg_likes,
        "avg_comments": avg_comments,
        "account_age_days": account_age_days,
        "follower_following_ratio": round(follower_following_ratio,3),
        "is_verified": is_verified,
        "engagement_rate": engagement_rate,
        "gap_follow_ff": gap_follow_ff,
        "post_frequency": post_frequency
    }

    if st.button("Predict Manual"):
        label, conf = predict_combined(feat)
        st.subheader(f"Prediction: {label} (Confidence: {conf:.2f})")
        st.markdown("**Explanation:**")
        if label=="FAKE":
            st.write("- Low followers, posts, or engagement may indicate spam/fake behavior.")
            st.write("- Account might be very new, private, or suspicious username pattern.")
        else:
            st.write("- Normal followers, posts, engagement, and account age indicate a real account.")
            if is_verified: st.write("- Verified accounts are more likely real.") '''







# streamlit_multi_model_updated.py
import streamlit as st
import instaloader
import joblib
import numpy as np
import os
from datetime import datetime, timezone

st.set_page_config(page_title="IG Fake Detector", page_icon="📷", layout="centered")
st.title("Instagram Fake Account Detector — Multi-Model (Updated Features)")
st.write("Choose a model, enter a username (or manual features) and predict Real / Fake.")

# -------------------
# Model mapping
# -------------------
MODEL_MAP = {
    "Followers–Following (ratio)": ("model_ratio.joblib", "scaler_ratio.joblib"),
    "Engagement (likes/comments)": ("model_engagement.joblib", "scaler_engagement.joblib"),
    "Verified-aware": ("model_verified.joblib", "scaler_verified.joblib"),
    "Combined (all features)": ("model_combined.joblib", "scaler_combined.joblib")
}

# Map relevant columns for each model
FEATURE_MAP = {
    "Followers–Following (ratio)": ["num_followers", "num_following"],
    "Engagement (likes/comments)": ["num_followers","num_following","posts_count","avg_likes","avg_comments","follower_following_ratio"],
    "Verified-aware": ["num_followers","num_following","posts_count","is_verified"],
    "Combined (all features)": [
        "username_length","num_followers","num_following","posts_count",
        "is_private","has_profile_pic","bio_length","avg_likes","avg_comments",
        "account_age_days","follower_following_ratio","is_verified",
        "engagement_rate","gap_follow_ff","post_frequency"
    ]
}

model_choice = st.selectbox("Choose model", list(MODEL_MAP.keys()))

def load_model_and_scaler(choice):
    m, s = MODEL_MAP[choice]
    if not (os.path.exists(m) and os.path.exists(s)):
        st.error(f"Missing model/scaler files: {m}, {s}. Retrain with new dataset and save these files.")
        return None, None
    clf = joblib.load(m)
    scaler = joblib.load(s)
    return clf, scaler

clf, scaler = load_model_and_scaler(model_choice)
if clf is None:
    st.stop()

# -------------------
# Instaloader instance
# -------------------
L = instaloader.Instaloader(download_pictures=False, download_videos=False,
                            download_comments=False, save_metadata=False)

if st.button("Login with saved env INSTA_USER (optional)"):
    user = os.environ.get("INSTA_USER")
    pw = os.environ.get("INSTA_PASS")
    if not user or not pw:
        st.warning("Set INSTA_USER and INSTA_PASS environment variables.")
    else:
        try:
            L.login(user, pw)
            st.success(f"Logged in as {user}")
        except Exception as e:
            st.error(f"Login failed: {e}")

st.markdown("---")
use_username = st.checkbox("Fetch features from Instagram username (auto)", value=True)

# -------------------
# Helper functions
# -------------------
def safe_div(a, b):
    return a / b if b != 0 else 0.0

def display_privacy(is_private):
    privacy_status = "Private" if is_private else "Public"
    st.write(f"**Account Privacy:** {privacy_status}")

def display_profile_pic(profile_pic_url):
    if profile_pic_url:
        st.markdown(f"**Profile Picture:** [Click here to view]({profile_pic_url})", unsafe_allow_html=True)
    else:
        st.info("No profile picture available")

def predict_model(feat, model_choice):
    cols = FEATURE_MAP[model_choice]
    X = np.array([[feat[c] for c in cols]])
    X_scaled = scaler.transform(X)
    pred = clf.predict(X_scaled)[0]
    proba = clf.predict_proba(X_scaled)[0]
    label = "FAKE" if int(pred)==1 else "REAL"
    return label, max(proba)

def explain_prediction(feat, model_choice, label):
    text = ""
    risk = []

    # Followers-Following ratio model
    if model_choice == "Followers–Following (ratio)":
        if feat["num_followers"] < 50:
            risk.append("Very low followers (<50) — common in fake accounts.")
        if feat["num_following"] > 2000:
            risk.append("Following too many accounts (>2000).")
        ratio = safe_div(feat["num_followers"], feat["num_following"])
        if ratio < 0.1:
            risk.append("Followers/Following ratio extremely low.")

    # Engagement model
    elif model_choice == "Engagement (likes/comments)":
        if feat["avg_likes"] < 5 and feat["avg_comments"] < 3:
            risk.append("Very low engagement on posts (likes/comments).")
        if feat["posts_count"] < 3:
            risk.append("Very few posts (<3).")
        ratio = safe_div(feat["num_followers"], feat["num_following"])
        if ratio < 0.1:
            risk.append("Followers/Following ratio extremely low.")

    # Verified-aware model
    elif model_choice == "Verified-aware":
        if feat["is_verified"] == 0:
            risk.append("Account not verified.")
        if feat["num_followers"] < 50:
            risk.append("Very low followers (<50).")
        if feat["posts_count"] < 3:
            risk.append("Very few posts (<3).")

    # Combined model
    else:
        if feat["num_followers"] < 50:
            risk.append("Very low followers (<50).")
        if feat["posts_count"] < 3:
            risk.append("Very few posts (<3).")
        if feat["avg_likes"] + feat["avg_comments"] < 5:
            risk.append("Low engagement (likes+comments).")
        if feat["is_private"]:
            risk.append("Account is private — harder to verify.")
        if feat["has_profile_pic"] == 0:
            risk.append("No profile picture.")
        if feat["account_age_days"] > 180:
            risk.append("No posts for a long time (>180 days).")
        if feat["follower_following_ratio"] < 0.1:
            risk.append("Followers/Following ratio extremely low.")
        if feat["is_verified"]:
            risk.append("Verified account — usually real.")

    if not risk:
        text = "Account appears mostly normal with no major red flags."
    else:
        text = "**Indicators considered by the model:**\n"
        for r in risk:
            text += f"- {r}\n"

    return text

# -------------------
# AUTO USERNAME FETCH
# -------------------
if use_username:
    username = st.text_input("Instagram username (without @)")
    if st.button("Fetch & Predict"):
        if not username:
            st.warning("Enter username")
        else:
            try:
                profile = instaloader.Profile.from_username(L.context, username)

                # Basic profile info
                num_followers = int(getattr(profile, "followers",0) or 0)
                num_following = int(getattr(profile, "followees",0) or 0)
                posts_count = int(getattr(profile, "mediacount",0) or 0)
                is_private = 1 if getattr(profile, "is_private", False) else 0
                is_verified = 1 if getattr(profile, "is_verified", False) else 0
                has_profile_pic = 0 if (getattr(profile, "profile_pic_url", None) in (None,"")) else 1
                bio_text = getattr(profile, "biography","") or ""
                bio_length = len(bio_text)
                username_len = len(username)

                # Display privacy and profile picture
                display_privacy(is_private)
                profile_pic_url = getattr(profile, "profile_pic_url", "")
                display_profile_pic(profile_pic_url)

                # Sample posts for avg likes/comments & account age
                likes_sum = 0
                comments_sum = 0
                sampled = 0
                oldest_post_ts = None
                try:
                    for post in profile.get_posts():
                        sampled += 1
                        likes_sum += getattr(post, "likes",0) or 0
                        comments_sum += getattr(post, "comments",0) or 0
                        created = getattr(post, "date_utc", None)
                        if created:
                            ts = created.replace(tzinfo=timezone.utc).timestamp()
                            if oldest_post_ts is None or ts < oldest_post_ts:
                                oldest_post_ts = ts
                        if sampled >= 30: break
                except Exception:
                    sampled = 0

                avg_likes = (likes_sum / sampled) if sampled>0 else 0.0
                avg_comments = (comments_sum / sampled) if sampled>0 else 0.0
                follower_following_ratio = safe_div(num_followers+1, num_following+1)
                gap_follow_ff = abs(num_followers - num_following)

                if oldest_post_ts:
                    now_ts = datetime.now(timezone.utc).timestamp()
                    account_age_days = max(1, int((now_ts-oldest_post_ts)/86400))
                else:
                    account_age_days = 365

                post_frequency = round(posts_count/(account_age_days+1),6)
                engagement_rate = round((avg_likes + avg_comments)/(num_followers+1),6)

                feat = {
                    "username_length": username_len,
                    "num_followers": num_followers,
                    "num_following": num_following,
                    "posts_count": posts_count,
                    "is_private": is_private,
                    "has_profile_pic": has_profile_pic,
                    "bio_length": bio_length,
                    "avg_likes": avg_likes,
                    "avg_comments": avg_comments,
                    "account_age_days": account_age_days,
                    "follower_following_ratio": round(follower_following_ratio,3),
                    "is_verified": is_verified,
                    "engagement_rate": engagement_rate,
                    "gap_follow_ff": gap_follow_ff,
                    "post_frequency": post_frequency
                }

                st.write("Fetched features:", feat)
                label, conf = predict_model(feat, model_choice)
                st.subheader(f"Prediction: {label} (Confidence: {conf:.2f})")

                # Explanation
                st.markdown("**Explanation:**")
                st.markdown(explain_prediction(feat, model_choice, label))

            except Exception as e:
                st.error(f"Error fetching username: {e}")

# -------------------
# MANUAL INPUT MODE
# -------------------
else:
    st.write("Or enter manual feature values below (combined inputs).")
    username_len = st.number_input("username_length", 1, 30, value=8)
    num_followers = st.number_input("num_followers", 0, step=1, value=1000)
    num_following = st.number_input("num_following", 0, step=1, value=200)
    posts_count = st.number_input("posts_count", 0, step=1, value=50)
    is_private = st.selectbox("is_private", [0,1])
    has_profile_pic = st.selectbox("has_profile_pic", [0,1])
    bio_length = st.number_input("bio_length", 0, value=20)
    avg_likes = st.number_input("avg_likes", 0, value=50)
    avg_comments = st.number_input("avg_comments", 0, value=3)
    account_age_days = st.number_input("account_age_days", 1, value=365)
    is_verified = st.selectbox("is_verified", [0,1])

    engagement_rate = round((avg_likes + avg_comments)/(num_followers+1),6)
    gap_follow_ff = abs(num_followers - num_following)
    post_frequency = round(posts_count/(account_age_days+1),6)
    follower_following_ratio = safe_div(num_followers+1, num_following+1)

    feat = {
        "username_length": username_len,
        "num_followers": num_followers,
        "num_following": num_following,
        "posts_count": posts_count,
        "is_private": is_private,
        "has_profile_pic": has_profile_pic,
        "bio_length": bio_length,
        "avg_likes": avg_likes,
        "avg_comments": avg_comments,
        "account_age_days": account_age_days,
        "follower_following_ratio": round(follower_following_ratio,3),
        "is_verified": is_verified,
        "engagement_rate": engagement_rate,
        "gap_follow_ff": gap_follow_ff,
        "post_frequency": post_frequency
    }

    if st.button("Predict Manual"):
        label, conf = predict_model(feat, model_choice)
        st.subheader(f"Prediction: {label} (Confidence: {conf:.2f})")
        st.markdown("**Explanation:**")
        st.markdown(explain_prediction(feat, model_choice, label))
