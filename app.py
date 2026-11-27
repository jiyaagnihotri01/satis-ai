from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
import joblib

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REVIEWS_FILE = DATA_DIR / "reviews_with_topics_and_recommendations.csv"
MODEL_FILE = DATA_DIR / "best_sentiment_model.joblib"
MODEL_COMPARISON_FILE = DATA_DIR / "model_comparison.csv"

st.set_page_config(page_title="SatisAI | British Airways", page_icon="✈️", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: #111f36; padding: 14px; border-radius: 12px; border: 1px solid #263a58;}
[data-testid="stSidebar"] {background: #0c1729;}
</style>
""", unsafe_allow_html=True)

REQUIRED_COLUMNS = ["text", "sentiment", "complaint_theme", "priority", "recommendation"]
ACTIONS = {
    "Flight delays and disruption": "Improve disruption alerts, rebooking assistance and delay communication.",
    "Baggage handling": "Review baggage tracking, transfers and missing-bag resolution.",
    "Staff and customer service": "Strengthen service recovery, staff training and complaint escalation.",
    "Seats, cabin and food": "Review seat comfort, cabin cleanliness and onboard catering feedback.",
    "Booking and airport experience": "Simplify booking, check-in and boarding information.",
    "General feedback": "Review repeated feedback and investigate operational patterns.",
}
KEYWORDS = {
    "Flight delays and disruption": ["delay", "late", "cancel", "connection", "rebook", "disruption"],
    "Baggage handling": ["baggage", "luggage", "bag", "suitcase"],
    "Staff and customer service": ["staff", "crew", "service", "rude", "helpful"],
    "Seats, cabin and food": ["seat", "cabin", "food", "meal", "comfort", "clean"],
    "Booking and airport experience": ["booking", "check in", "airport", "gate", "boarding"],
}

@st.cache_data

def load_reviews():
    if not REVIEWS_FILE.exists():
        raise FileNotFoundError(f"Missing data file: {REVIEWS_FILE}")
    frame = pd.read_csv(REVIEWS_FILE)
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Processed reviews CSV is missing columns: {missing}")
    frame["text"] = frame["text"].fillna("").astype(str)
    return frame

@st.cache_data

def load_comparison():
    if MODEL_COMPARISON_FILE.exists():
        return pd.read_csv(MODEL_COMPARISON_FILE)
    return pd.DataFrame()

@st.cache_resource

def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Missing trained model: {MODEL_FILE}")
    return joblib.load(MODEL_FILE)

def theme_for(text):
    text = str(text).lower()
    scores = {theme: sum(word in text for word in words) for theme, words in KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else "General feedback"

def recommendation(sentiment, theme):
    action = ACTIONS.get(theme, ACTIONS["General feedback"])
    if sentiment == "Negative":
        return "HIGH", "Escalate for human review. " + action
    if sentiment == "Neutral":
        return "MEDIUM", "Monitor for recurring issues. " + action
    return "LOW", "Acknowledge positive feedback. " + action

def analyze_uploaded_csv(uploaded_file):
    incoming = pd.read_csv(uploaded_file)
    review_col = next((c for c in incoming.columns if any(k in c.lower() for k in ("review", "feedback", "comment", "text"))), None)
    title_col = next((c for c in incoming.columns if "title" in c.lower()), None)
    if review_col is None:
        raise ValueError("Your CSV needs a column named review, reviews, feedback, comment or text.")
    text = incoming[review_col].fillna("").astype(str)
    if title_col:
        text = incoming[title_col].fillna("").astype(str) + ". " + text
    text = text.str.strip()
    valid = text.str.len() > 0
    text = text[valid]
    if text.empty:
        raise ValueError("No non-empty review text was found in the uploaded CSV.")
    model = load_model()
    predictions = model.predict(text.tolist())
    result = pd.DataFrame({"text": text.tolist(), "sentiment": predictions})
    if hasattr(model, "predict_proba"):
        try:
            result["confidence"] = model.predict_proba(text.tolist()).max(axis=1)
        except Exception:
            result["confidence"] = pd.NA
    result["complaint_theme"] = result["text"].map(theme_for)
    actions = result.apply(lambda row: recommendation(row["sentiment"], row["complaint_theme"]), axis=1)
    result["priority"] = [x[0] for x in actions]
    result["recommendation"] = [x[1] for x in actions]
    return result

try:
    base_reviews = load_reviews()
except Exception as error:
    st.error(f"Could not load the supplied Phase 2 data: {error}")
    st.info("Check that the data folder is beside app.py and contains the Phase 2 CSV and model files. See README.md.")
    st.stop()

if "new_reviews" not in st.session_state:
    st.session_state.new_reviews = pd.DataFrame()
reviews = pd.concat([base_reviews, st.session_state.new_reviews], ignore_index=True) if not st.session_state.new_reviews.empty else base_reviews.copy()

st.sidebar.title("✈️ SatisAI")
st.sidebar.caption("British Airways | Customer Intelligence")
pages = ["Executive Dashboard", "Recent Reviews", "Upload Reviews", "Processed Reviews", "AI Recommendations", "AI Assistant", "Analytics", "Admin Panel", "Model Performance"]
page = st.sidebar.radio("Navigation", pages)
st.sidebar.divider()
st.sidebar.caption("Local VS Code prototype · Phase 4 AWS integration not connected")

st.title(page)
st.caption("Sentiment labels are derived from VADER in the source workflow. They are not independently verified passenger CSAT ratings. Recommendations require human review.")

if page == "Executive Dashboard":
    total = len(reviews)
    positive = int((reviews.sentiment == "Positive").sum())
    negative = int((reviews.sentiment == "Negative").sum())
    neutral = int((reviews.sentiment == "Neutral").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total reviews", f"{total:,}")
    c2.metric("Positive", f"{positive:,}")
    c3.metric("Negative", f"{negative:,}")
    c4.metric("Neutral", f"{neutral:,}")
    left, right = st.columns(2)
    with left:
        sentiment_counts = reviews.sentiment.value_counts().rename_axis("Sentiment").reset_index(name="Reviews")
        st.plotly_chart(px.pie(sentiment_counts, names="Sentiment", values="Reviews", hole=0.55, title="Sentiment Distribution", color="Sentiment", color_discrete_map={"Positive":"#20b486", "Negative":"#e45b67", "Neutral":"#e2b34c"}), use_container_width=True)
    with right:
        theme_counts = reviews.complaint_theme.value_counts().rename_axis("Theme").reset_index(name="Reviews")
        st.plotly_chart(px.bar(theme_counts, x="Reviews", y="Theme", orientation="h", title="Customer Review Themes"), use_container_width=True)
    st.subheader("Recent customer feedback")
    st.dataframe(reviews[["text", "sentiment", "complaint_theme", "priority"]].tail(10), use_container_width=True, hide_index=True)

elif page == "Recent Reviews":
    query = st.text_input("Search review text")
    options = sorted(reviews.sentiment.dropna().unique().tolist())
    selected = st.multiselect("Filter sentiment", options, default=options)
    view = reviews[reviews.sentiment.isin(selected)]
    if query:
        view = view[view.text.str.contains(query, case=False, na=False, regex=False)]
    st.caption(f"{len(view):,} matching reviews")
    st.dataframe(view[["text", "sentiment", "complaint_theme", "priority"]], use_container_width=True, hide_index=True)

elif page == "Upload Reviews":
    st.write("Upload a CSV with a review/reviews/text/feedback/comment column. An optional title column is supported.")
    uploaded = st.file_uploader("Choose a customer reviews CSV", type=["csv"])
    if uploaded is not None:
        try:
            preview = pd.read_csv(uploaded)
            st.write("File preview", preview.head())
            if st.button("Analyze reviews", type="primary"):
                uploaded.seek(0)
                st.session_state.new_reviews = analyze_uploaded_csv(uploaded)
                st.success(f"Analyzed {len(st.session_state.new_reviews):,} reviews. They are added for this app session.")
                st.dataframe(st.session_state.new_reviews, use_container_width=True, hide_index=True)
        except Exception as error:
            st.error(str(error))
    if not st.session_state.new_reviews.empty and st.button("Clear uploaded reviews"):
        st.session_state.new_reviews = pd.DataFrame()
        st.rerun()

elif page == "Processed Reviews":
    st.dataframe(reviews, use_container_width=True, hide_index=True)
    st.download_button("Download processed reviews CSV", reviews.to_csv(index=False).encode("utf-8"), "satisai_processed_reviews.csv", "text/csv")

elif page == "AI Recommendations":
    st.info("Recommendations are transparent rule-based suggestions derived from sentiment and complaint keywords. They are not generated by Amazon Bedrock in this phase.")
    negative = reviews[reviews.sentiment == "Negative"]
    st.metric("Negative reviews requiring attention", f"{len(negative):,}")
    st.dataframe(negative[["text", "complaint_theme", "priority", "recommendation"]], use_container_width=True, hide_index=True)
    st.subheader("Suggested operational actions")
    for theme, action in ACTIONS.items():
        count = int((negative.complaint_theme == theme).sum())
        if count:
            st.write(f"**{theme}** — {count} negative reviews. {action}")

elif page == "AI Assistant":
    st.info("Local data assistant for this prototype. Amazon Bedrock integration is planned for Phase 4.")
    question = st.text_input("Ask about customer feedback", placeholder="How many negative reviews? What are the top complaints?")
    if question:
        q = question.lower()
        if "negative" in q:
            answer = f"There are {(reviews.sentiment == 'Negative').sum():,} negative-labelled reviews."
        elif "positive" in q:
            answer = f"There are {(reviews.sentiment == 'Positive').sum():,} positive-labelled reviews."
        elif any(word in q for word in ("topic", "complaint", "theme")):
            top = reviews.complaint_theme.value_counts().head(3)
            answer = "Most frequent themes: " + ", ".join(f"{name} ({count})" for name, count in top.items()) + "."
        elif any(word in q for word in ("recommend", "improve", "action")):
            neg = reviews[reviews.sentiment == "Negative"].complaint_theme.value_counts()
            theme = neg.index[0] if not neg.empty else "General feedback"
            answer = f"Most frequent negative theme: {theme}. Suggested action: {ACTIONS.get(theme, ACTIONS['General feedback'])}"
        elif "accuracy" in q or "model" in q:
            cmp = load_comparison()
            if cmp.empty:
                answer = "Model comparison results are not available in the data folder."
            else:
                answer = "Model scores against VADER-generated labels: " + "; ".join(f"{r['Model']}: {r['Accuracy']:.1%}" for _, r in cmp.iterrows()) + ". This is not validated CSAT accuracy."
        else:
            answer = "Try asking about positive reviews, negative reviews, top complaints, recommended actions or model accuracy."
        st.write(answer)

elif page == "Analytics":
    left, right = st.columns(2)
    with left:
        counts = reviews.sentiment.value_counts().rename_axis("Sentiment").reset_index(name="Reviews")
        st.plotly_chart(px.bar(counts, x="Sentiment", y="Reviews", color="Sentiment", title="Sentiment Counts"), use_container_width=True)
    with right:
        st.plotly_chart(px.histogram(reviews, x="complaint_theme", color="sentiment", barmode="group", title="Sentiment by Complaint Theme"), use_container_width=True)
    if "sentiment_score_0_100" in reviews.columns:
        st.plotly_chart(px.histogram(reviews, x="sentiment_score_0_100", nbins=30, title="VADER-derived sentiment proxy (not observed CSAT)"), use_container_width=True)
    st.warning("The source dataset does not provide review timestamps, so a true time-series trend cannot be calculated.")

elif page == "Admin Panel":
    st.caption("Session-level filtering and export. No persistent database is connected yet.")
    themes = sorted(reviews.complaint_theme.dropna().unique().tolist())
    priorities = sorted(reviews.priority.dropna().unique().tolist())
    chosen_themes = st.multiselect("Complaint themes", themes, default=themes)
    chosen_priorities = st.multiselect("Priority", priorities, default=priorities)
    filtered = reviews[reviews.complaint_theme.isin(chosen_themes) & reviews.priority.isin(chosen_priorities)]
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button("Export filtered CSV", filtered.to_csv(index=False).encode("utf-8"), "satisai_admin_export.csv", "text/csv")

elif page == "Model Performance":
    comparison = load_comparison()
    if comparison.empty:
        st.warning("model_comparison.csv is missing from the data folder.")
    else:
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        metrics = [c for c in ["Accuracy", "Weighted_F1"] if c in comparison.columns]
        if metrics:
            st.plotly_chart(px.bar(comparison, x="Model", y=metrics, barmode="group", title="Classifier comparison (VADER-derived labels)"), use_container_width=True)
        st.warning("These metrics measure agreement with VADER-generated sentiment labels, not independently observed passenger satisfaction.")
