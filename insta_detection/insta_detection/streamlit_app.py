import streamlit as st
import instaloader
import joblib
import numpy as np
import os
import warnings


warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------
# Load trained model & scaler
# ---------------------------
MODEL_PATH = "rf_model.joblib"
SCALER_PATH = "scaler.joblib"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# ---------------------------
# Feature order must match training
# ---------------------------
FEATURES = [
    "username_length","num_followers","num_following","posts_count",
    "is_private","has_profile_pic","bio_length","avg_likes",
    "avg_comments","account_age_days","follower_following_ratio"
]

# ---------------------------
# Initialize Instaloader
# ---------------------------
L = instaloader.Instaloader(
    download_pictures=False,
    download_videos=False,
    download_comments=False,
    save_metadata=False,
    compress_json=False
)

# Optional: Login (for private account access)
def try_login():
    user = os.environ.get("INSTA_USER")
    pwd = os.environ.get("INSTA_PASS")
    if not user or not pwd:
        return False
    try:
        L.login(user, pwd)
        return True
    except Exception:
        return False

LOGGED_IN = try_login()

# ---------------------------
# Feature extraction
# ---------------------------
def extract_features(profile, max_posts=10):
    username_length = len(profile.username or "")
    num_followers = int(profile.followers or 0)
    num_following = int(profile.followees or 0)
    posts_count = int(profile.mediacount or 0)
    is_private = 1 if profile.is_private else 0
    has_profile_pic = 0 if (not profile.profile_pic_url) else 1
    bio_length = len(profile.biography or "")
    follower_following_ratio = (num_followers + 1) / (num_following + 1)

    posts_sampled = 0
    likes_sum = 0
    comments_sum = 0

    try:
        for post in profile.get_posts():
            likes_sum += getattr(post, "likes", 0) or 0
            comments_sum += getattr(post, "comments", 0) or 0
            posts_sampled += 1
            if posts_sampled >= max_posts:
                break
    except Exception:
        posts_sampled = 0

    if posts_sampled > 0:
        avg_likes = likes_sum / posts_sampled
        avg_comments = comments_sum / posts_sampled
    else:
        avg_likes = 0.0
        avg_comments = 0.0

    account_age_days = 365.0  # Approximation

    features = [
        username_length, num_followers, num_following, posts_count,
        is_private, has_profile_pic, bio_length, avg_likes,
        avg_comments, account_age_days, follower_following_ratio
    ]

    return features

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="Instagram Fake Account Detector", page_icon="📷")

st.title("📷 Instagram Fake Account Detection App")
st.write("Check if an Instagram account is *REAL or FAKE* using AI model — works even if posts < 50.")

username = st.text_input("Enter Instagram Username (without @):")

if st.button("Analyze"):
    if username.strip() == "":
        st.warning("Please enter a valid username.")
    else:
        try:
            profile = instaloader.Profile.from_username(L.context, username)
            st.image(profile.profile_pic_url, width=150)
            st.subheader(f"📊 Analyzing @{username}...")

            features = extract_features(profile)

            # ✅ Even if posts < 50, still predict normally
            X = np.array(features, dtype=float).reshape(1, -1)
            X_scaled = scaler.transform(X)
            pred = int(model.predict(X_scaled)[0])
            prob = model.predict_proba(X_scaled)[0].tolist()
            confidence = round(max(prob) * 100, 2)

            label = "FAKE" if pred == 1 else "REAL"

            if label == "REAL":
                st.success(f"✅ Prediction: {label} (Confidence: {confidence}%)")
            else:
                st.error(f"❌ Prediction: {label} (Confidence: {confidence}%)")

            # --- Show account stats ---
            st.markdown("### 🧾 Account Details")
            st.write(f"*Followers:* {features[1]}")
            st.write(f"*Following:* {features[2]}")
            st.write(f"*Posts Count:* {features[3]}")
            st.write(f"*Private:* {'Yes' if features[4]==1 else 'No'}")
            st.write(f"*Bio Length:* {features[6]} characters")
            st.write(f"*Follower/Following Ratio:* {round(features[10],2)}")

        except Exception as e:
            st.error(f"⚠ Could not fetch profile: {e}")

st.markdown("---")
st.caption("Developed by Chandana 💫 | Streamlit + Machine Learning")
# ---------------------- Streamlit UI ----------------------
st.title("Instagram Fake Account Detection")

st.write("Enter account details to check if it’s fake or real:")

posts = st.number_input("Number of posts", min_value=0)
followers = st.number_input("Number of followers", min_value=0)
following = st.number_input("Number of following", min_value=0)
verified = st.selectbox("Is the account verified?", ["No", "Yes"])

if st.button("Predict"):
    # Special rule: posts less than 50 → fake
    if posts < 50:
        st.error("⚠ Accounts with less than 50 posts are usually fake.")
        st.write("*Prediction: Fake Account 🚫*")
    else:
        # Encode verified
        verified_flag = 1 if verified == "Yes" else 0
        
        # Prepare input
        import numpy as np
        input_data = np.array([[posts, followers, following, verified_flag]])
        
        # Scale input
        input_scaled = scaler.transform(input_data)
        
        # Predict
        result = model.predict(input_scaled)
        
        if result[0] == 1:
            st.success("✅ Real Account")
        else:
            st.error("🚫 Fake Account")

st.title("Instagram Fake Account Detection")

st.write("Enter account details to check if it’s fake or real:")

posts = st.number_input("Number of posts", min_value=0)
followers = st.number_input("Number of followers", min_value=0)
following = st.number_input("Number of following", min_value=0)
verified = st.selectbox("Is the account verified?", ["No", "Yes"])

if st.button("Predict"):
    # Special rule: posts less than 50 → fake
    if posts < 50:
        st.error("⚠ Accounts with less than 50 posts are usually fake.")
        st.write("*Prediction: Fake Account 🚫*")
    else:
        # Encode verified
        verified_flag = 1 if verified == "Yes" else 0
        
        # Prepare input
        import numpy as np
        input_data = np.array([[posts, followers, following, verified_flag]])
        
        # Scale input
        input_scaled = scaler.transform(input_data)
        
        # Predict
        result = model.predict(input_scaled)
        
        if result[0] == 1:
            st.success("✅ Real Account")
        else:
            st.error("🚫 Fake Account")           