import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from flask import Flask, render_template, request
import joblib, numpy as np, instaloader, pandas as pd
import os

app = Flask(__name__)

# Load model and scaler
model = joblib.load("rf_model.joblib")
scaler = joblib.load("scaler.joblib")

# Instaloader
loader = instaloader.Instaloader()

# ---------------------------
# HOME PAGE
# ---------------------------
@app.route("/")
def home():
    return render_template("index_by_username.html")


# ---------------------------
# USERNAME PREDICTION
# ---------------------------
@app.route("/predict", methods=["POST"])
def predict():
    username = request.form.get("username")

    try:
        profile = instaloader.Profile.from_username(loader.context, username)

        # Features
        username_length = len(username)
        num_followers = profile.followers
        num_following = profile.followees
        posts_count = profile.mediacount
        is_private = int(profile.is_private)
        has_profile_pic = int(profile.profile_pic_url is not None)
        bio_length = len(profile.biography or "")
        is_verified = int(profile.is_verified)

        # Derived features (like Streamlit)
        follower_following_ratio = (num_followers + 1) / (num_following + 1)
        engagement_rate = 0  # simplified
        gap_follow_ff = abs(num_followers - num_following)
        post_frequency = posts_count / 365

        # Feature array
        features = np.array([[username_length, num_followers, num_following,
                              posts_count, is_private, has_profile_pic,
                              bio_length, 0, 0, 365,
                              follower_following_ratio, is_verified]])

        # Scale
        X_scaled = scaler.transform(features)

        # Predict
        pred = model.predict(X_scaled)[0]
        proba = model.predict_proba(X_scaled)[0]
        confidence = max(proba)

        # Label
        label = "FAKE" if int(pred) == 1 else "REAL"

        # Verified override
        if is_verified:
            label = "REAL"
            confidence = 0.99

        return render_template(
            "result_by_username.html",
            username=username,
            label=label,
            confidence=round(confidence * 100, 2)
        )

    except Exception as e:
        return render_template("error.html", error=str(e))


# ---------------------------
# BULK CSV UPLOAD
# ---------------------------
@app.route("/bulk", methods=["GET", "POST"])
def bulk_upload():
    if request.method == "POST":
        file = request.files["file"]

        if not file:
            return render_template("error.html", error="No file uploaded")

        try:
            df = pd.read_csv(file)

            results = []

            for _, row in df.iterrows():
                features = np.array([[row["username_length"],
                                      row["num_followers"],
                                      row["num_following"],
                                      row["posts_count"],
                                      row["is_private"],
                                      row["has_profile_pic"],
                                      row["bio_length"],
                                      row["avg_likes"],
                                      row["avg_comments"],
                                      row["account_age_days"],
                                      row["follower_following_ratio"],
                                      row["is_verified"]]])

                X_scaled = scaler.transform(features)
                pred = model.predict(X_scaled)[0]

                results.append("FAKE" if int(pred)==1 else "REAL")

            df["Prediction"] = results

            return df.to_html()

        except Exception as e:
            return render_template("error.html", error=str(e))

    return render_template("bulk_upload.html")


# ---------------------------
# RUN APP
# ---------------------------
if __name__ == "__main__":
    print("Starting Flask server...")
    app.run(debug=True)