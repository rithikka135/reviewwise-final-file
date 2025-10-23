import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import altair as alt
import re
from textblob import TextBlob
from sqlalchemy import create_engine, text
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from transformers import pipeline
from datetime import datetime
import requests

# -------------------------------
# SQLite Configuration
# -------------------------------
engine = create_engine("sqlite:///data.db", connect_args={"check_same_thread": False})

# Create table if not exists
with engine.begin() as conn:
    conn.execute("""
    CREATE TABLE IF NOT EXISTS reviews (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        platform TEXT,
        product TEXT,
        review TEXT,
        sentiment TEXT,
        helpfulness REAL,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)

# -------------------------------
# Gmail Configuration for Alerts
# -------------------------------
GMAIL_USER = "rithikka91@gmail.com"
APP_PASSWORD = "ikgn ygfz ypbn kfus"
VENDOR_EMAIL = "arithikka123@gmail.com"

# -------------------------------
# Critical Keywords
# -------------------------------
CRITICAL_KEYWORDS = [
    "refund", "broken", "defective", "complaint", "return", "danger",
    "faulty", "not working", "damaged", "poor quality", "replace",
    "does not work", "needs replacement", "very disappointed", "never again"
]
CRITICAL_PATTERN = re.compile(r"\b(" + "|".join(CRITICAL_KEYWORDS) + r")\b", re.I)

# -------------------------------
# Chatbase Configuration
# -------------------------------
API_KEY = '578a50cc-3de4-4a04-952b-c917c5aa8c28'
CHATBOT_ID = '6Th4XLQ7zo7buABlOSVlj'
CHATBASE_URL = 'https://www.chatbase.co/api/v1/chat'
HEADERS = {'Authorization': f'Bearer {API_KEY}', 'Content-Type': 'application/json'}

def get_chatbase_reply(review):
    data = {"messages": [{"role": "user", "content": review}],
            "chatbotId": CHATBOT_ID,
            "temperature": 0.7}
    try:
        response = requests.post(CHATBASE_URL, headers=HEADERS, json=data)
        response.raise_for_status()
        result = response.json()
        return result.get("text", "⚠️ No valid response from Chatbase.")
    except Exception as e:
        return f"⚠️ Chatbase API error: {e}"

# -------------------------------
# Email Alerts
# -------------------------------
def send_email_alert(reviews, product, platform, alert_frequency):
    if not reviews:
        return
    last_alert_key = f"last_alert_sent_{product}_{platform}"
    today = datetime.today().date()
    
    if last_alert_key in st.session_state:
        last_sent = st.session_state[last_alert_key]
        if alert_frequency == "Daily" and last_sent == today:
            return
        elif alert_frequency == "Weekly" and (today - last_sent).days < 7:
            return

    msg = MIMEMultipart()
    msg['From'] = GMAIL_USER
    msg['To'] = VENDOR_EMAIL
    msg['Subject'] = f"⚠️ Critical Reviews Detected for {product} on {platform}"
    body = f"The following critical reviews were detected:\n\n" + "\n".join(reviews)
    msg.attach(MIMEText(body, 'plain'))
    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(GMAIL_USER, APP_PASSWORD)
        server.send_message(msg)
        server.quit()
        st.success("✅ Alert email sent successfully!")
        st.session_state[last_alert_key] = today
    except Exception as e:
        st.error(f"❌ Failed to send email: {e}")

# -------------------------------
# Load AI Model
# -------------------------------
@st.cache_resource
def load_ai_model():
    return pipeline("text2text-generation", model="google/flan-t5-small")

ai_model = load_ai_model()

# -------------------------------
# Helper Functions
# -------------------------------
def fetch_products(platform):
    with engine.connect() as conn:
        result = conn.execute(text("SELECT DISTINCT product FROM reviews WHERE platform = :platform"),
                              {"platform": platform}).fetchall()
        return [row[0] for row in result] if result else []

def fetch_reviews(platform, product):
    with engine.connect() as conn:
        data = conn.execute(text("""
            SELECT * FROM reviews 
            WHERE platform=:platform AND product=:product
            ORDER BY created_at DESC
        """), {"platform": platform, "product": product}).fetchall()
        df = pd.DataFrame(data, columns=['id','platform','product','review','sentiment','helpfulness','created_at'])
        if not df.empty:
            df['created_at'] = pd.to_datetime(df['created_at'])
            df['star_rating'] = df['helpfulness'].apply(lambda x: min(5, max(1, round(x / 20))))
        else:
            df['star_rating'] = []
        return df

def detect_critical_reviews(df):
    return df[df['review'].str.contains(CRITICAL_PATTERN)] if not df.empty else pd.DataFrame(columns=df.columns)

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="ReviewWise Dashboard", layout="wide")
st.markdown("<h1 style='text-align:center;color:#00796B;'>🧠 ReviewWise – Vendor Improvement Dashboard</h1>", unsafe_allow_html=True)

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if not st.session_state["logged_in"]:
    st.subheader("🔐 Vendor Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if username == "vendor1" and password == "12345":
            st.session_state["logged_in"] = True
            st.success(f"Welcome, {username}!")
        else:
            st.error("Invalid credentials!")

if st.session_state["logged_in"]:
    platform = st.sidebar.selectbox("Select Platform", ["Amazon", "Myntra"])
    products = fetch_products(platform)
    product = st.sidebar.selectbox("Select Product", products if products else ["Mirror", "Trimmer", "Lipstick"])
    alert_frequency = st.sidebar.radio("Email Alert Frequency", ["Daily", "Weekly"])
    
    df = fetch_reviews(platform, product)
    critical_reviews = detect_critical_reviews(df)
    tabs = st.tabs(["📊 Review Analytics", "➕ Add Review", "💬 AI Suggestions", "🧠 Vendor Chatbot"])

    # --- TAB 1 ---
    with tabs[0]:
        st.subheader("📈 Analytics Overview")
        if not df.empty:
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Reviews", len(df))
            col2.metric("Critical Reviews Today", len(critical_reviews))
            col3.metric("Products Monitored", len(products))

            st.subheader("⭐ Reviews with Star Ratings")
            st.dataframe(df[['review','sentiment','helpfulness','star_rating']])

            sentiment_counts = df['sentiment'].value_counts().reset_index()
            sentiment_counts.columns = ['Sentiment', 'Count']
            chart = alt.Chart(sentiment_counts).mark_bar().encode(
                x='Sentiment', y='Count', color='Sentiment', tooltip=['Sentiment','Count']
            )
            st.altair_chart(chart, use_container_width=True)

            st.subheader("🌐 Word Cloud of Reviews")
            text_wc = " ".join(df['review'].tolist())
            wc = WordCloud(width=800, height=400, background_color='white').generate(text_wc)
            plt.imshow(wc, interpolation='bilinear')
            plt.axis('off')
            st.pyplot(plt)
            plt.clf()

            if not critical_reviews.empty:
                st.subheader("⚠️ Critical Reviews Detected")
                st.dataframe(critical_reviews[['review','sentiment']])
                send_email_alert(critical_reviews['review'].tolist(), product, platform, alert_frequency)

                last_alert_key = f"last_alert_sent_{product}_{platform}"
                if last_alert_key in st.session_state:
                    last_sent = st.session_state[last_alert_key]
                    if alert_frequency == "Daily":
                        next_alert = last_sent + pd.Timedelta(days=1)
                    else:
                        next_alert = last_sent + pd.Timedelta(days=7)
                    st.info(f"📅 Next alert will be sent on: {next_alert.strftime('%Y-%m-%d')}")
        else:
            st.warning("No reviews found for this product/platform.")

    # --- TAB 2 ---
    with tabs[1]:
        st.subheader("➕ Add a New Review")
        with st.form("add_review_form"):
            review_input = st.text_area("Enter Customer Review")
            submitted = st.form_submit_button("Add Review")
            if submitted and review_input:
                polarity = TextBlob(review_input).sentiment.polarity
                sentiment = "Positive" if polarity > 0.05 else "Negative" if polarity < -0.05 else "Neutral"
                helpfulness = round(abs(polarity)*100, 1)
                with engine.begin() as conn:
                    conn.execute(text("""
                        INSERT INTO reviews (platform, product, review, sentiment, helpfulness)
                        VALUES (:platform, :product, :review, :sentiment, :helpfulness)
                    """), {"platform": platform, "product": product, "review": review_input,
                           "sentiment": sentiment, "helpfulness": helpfulness})
                st.success("✅ Review added successfully!")

    # --- TAB 3 ---
    with tabs[2]:
        st.subheader("💬 AI Suggestions for Negative Reviews")
        negative_reviews = df[df['sentiment'] == 'Negative']['review'].tolist()
        if negative_reviews:
            suggestions = []
            for review in negative_reviews:
                chatbase_reply = get_chatbase_reply(review)
                prompt = f"""Customer review: "{review}". Suggest 3 clear improvement points for the vendor."""
                response = ai_model(prompt, max_length=150, do_sample=False)
                ai_text = response[0]['generated_text'].strip()
                suggestions.append({
                    "Review": review,
                    "Chatbase Suggestion": chatbase_reply,
                    "Flan-T5 Suggestion": ai_text
                })
            suggestions_df = pd.DataFrame(suggestions)
            st.dataframe(suggestions_df)
            st.download_button("📥 Download AI Suggestions CSV",
                               data=suggestions_df.to_csv(index=False).encode('utf-8'),
                               file_name="ai_suggestions.csv",
                               mime="text/csv")
        else:
            st.info("No negative reviews found for AI suggestions.")

    # --- TAB 4 ---
    with tabs[3]:
        st.subheader("🧠 Vendor Chatbot (Ask Anything)")
        user_question = st.text_area("💬 Type your question for the chatbot:")
        if st.button("Ask Chatbase"):
            if user_question.strip():
                reply = get_chatbase_reply(user_question)
                st.markdown(f"**🤖 Chatbase Reply:** {reply}")
            else:
                st.warning("Please enter a question before sending.")
