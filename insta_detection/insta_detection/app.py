import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = joblib.load("rf_model.joblib")
scaler = joblib.load("scaler.joblib")


# ---------------------------
# SAFE INT FUNCTION
# ---------------------------
def safe_int(value, default=0):
    try:
        return int(value)
    except:
        return default


# ---------------------------
# HOME PAGE
# ---------------------------
@app.route("/")
def home():
    return render_template("index.html")


# ---------------------------
# PREDICTION
# ---------------------------
@app.route("/detect", methods=["POST"])
def detect():
    try:
        print(request.form)  # Debug (optional)

        # Get inputs safely
        username = request.form.get("username", "")

        num_followers = safe_int(request.form.get("followers"))
        num_following = safe_int(request.form.get("following"))
        posts_count = safe_int(request.form.get("posts"))
        is_private = safe_int(request.form.get("is_private"))
        has_profile_pic = safe_int(request.form.get("has_profile_pic"))
        bio_length = safe_int(request.form.get("bio_length"))
        is_verified = safe_int(request.form.get("is_verified"))

        # Derived feature
        follower_following_ratio = (num_followers + 1) / (num_following + 1)

        # Feature array (same order as training)
        features = np.array([[ 
            len(username),
            num_followers,
            num_following,
            posts_count,
            is_private,
            has_profile_pic,
            bio_length,
            0, 0, 365,
            follower_following_ratio,
            is_verified
        ]])

        # Scale + Predict
        X_scaled = scaler.transform(features)
        pred = model.predict(X_scaled)[0]
        proba = model.predict_proba(X_scaled)[0]
        confidence = max(proba)

        label = "FAKE" if int(pred) == 1 else "REAL"
        fraud_score = int(confidence * 100)

        # ---------------------------
        # EXPLANATION
        # ---------------------------
        reasons = []

        if num_followers < 50:
            reasons.append("Very low followers")

        if num_following > 2000:
            reasons.append("Following too many accounts")

        if follower_following_ratio < 0.1:
            reasons.append("Very low follower/following ratio")

        if posts_count < 5:
            reasons.append("Very few posts")

        if is_private:
            reasons.append("Private account")

        if has_profile_pic == 0:
            reasons.append("No profile picture")

        if is_verified:
            reasons.append("Verified account (trusted)")

        if not reasons:
            reasons.append("No major suspicious signals")

        # UI color
        color = "red" if label == "FAKE" else "green"

        return render_template(
            "result.html",
            username=username,
            label=label,
            color=color,
            fraud_score=fraud_score,
            followers=num_followers,
            following=num_following,
            ratio=round(follower_following_ratio, 2),
            reasons=reasons
        )

    except Exception as e:
        return render_template("error.html", error=str(e))


# ---------------------------
# RUN APP
# ---------------------------
if __name__ == "__main__":
    print("🚀 Flask app running...")
    app.run(debug=True)