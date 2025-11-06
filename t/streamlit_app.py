import streamlit as st
import requests

# Backend URL (make sure backend is running)
BACKEND_URL = "http://127.0.0.1:5000/predict"

st.set_page_config(
    page_title="Phishing Email Detector",
    page_icon="📧",
    layout="centered"
)

st.title("📧 Phishing Email Detection System")
st.markdown("Enter email details below and click **Detect** to check if it's phishing or safe.")

with st.form("email_form"):
    subject = st.text_input("📌 Email Subject")
    sender = st.text_input("📤 Sender Address")
    body = st.text_area("💬 Email Body", height=200)
    submitted = st.form_submit_button("🔍 Detect")

if submitted:
    if not subject and not body:
        st.warning("Please enter at least a subject or body text.")
    else:
        try:
            payload = {"subject": subject, "sender": sender, "body": body}
            response = requests.post(BACKEND_URL, json=payload, timeout=10)

            if response.status_code == 200:
                result = response.json()
                st.subheader("🧠 Prediction Result")
                st.success(f"**{result['prediction']}** ({result['confidence']}% confidence)")
            else:
                st.error(f"Server error: {response.text}")

        except Exception as e:
            st.error(f"⚠️ Could not connect to backend. Error: {e}")
