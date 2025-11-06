import re
from bs4 import BeautifulSoup
from urllib.parse import urlparse
import numpy as np

def extract_handcrafted_features(subject: str, body: str, sender: str):
    """Extract safe handcrafted phishing features"""

    subject = str(subject or "")
    body = str(body or "")
    sender = str(sender or "")

    text = (subject + " " + body).lower()
    soup = BeautifulSoup(body, "html.parser")

    # --- URLs ---
    urls = re.findall(r'http[s]?://\S+', body)
    valid_domains = []
    for u in urls:
        try:
            netloc = urlparse(u).netloc
            if netloc:
                valid_domains.append(netloc.lower())
        except Exception:
            continue
    num_urls = len(valid_domains)
    unique_domains = len(set(valid_domains))

    # --- Suspicious words ---
    suspicious_words = [
        "login", "verify", "update", "account", "password", "bank", "urgent",
        "security", "click", "confirm", "limited", "suspend", "alert",
        "unlock", "invoice", "refund"
    ]
    suspicious_count = sum(word in text for word in suspicious_words)

    # --- HTML structure ---
    html_tags = len(soup.find_all())
    has_form = 1 if soup.find("form") else 0
    has_link = 1 if num_urls > 0 else 0
    exclamation_count = body.count("!")

    # --- Style features ---
    total_chars = len(text)
    uppercase_ratio = (
        sum(1 for c in body if c.isupper()) / total_chars
        if total_chars > 0 else 0
    )
    special_chars = len(re.findall(r'[^a-zA-Z0-9\s]', text))
    words = re.findall(r'\b\w+\b', text)
    avg_word_len = np.mean([len(w) for w in words]) if words else 0

    # --- Sender domain ---
    sender_domain = ""
    if "@" in sender:
        sender_domain = sender.split("@")[-1].split(">")[0].strip().lower()

    mismatch_domain = 0
    if sender_domain and valid_domains:
        mismatch_domain = int(all(sender_domain not in d for d in valid_domains))

    sender_suspicious = int(any(w in sender.lower() for w in [
        "support", "helpdesk", "alert", "security", "admin", "noreply"
    ]))

    # --- Organization match ---
    org_words = re.findall(r'\b[a-z]{3,}\b', sender_domain)
    org_match = 0
    for word in org_words:
        if word in text:
            org_match = 1
            break

    return {
        "num_urls": num_urls,
        "unique_domains": unique_domains,
        "suspicious_count": suspicious_count,
        "html_tags": html_tags,
        "has_form": has_form,
        "has_link": has_link,
        "exclamation_count": exclamation_count,
        "special_chars": special_chars,
        "uppercase_ratio": uppercase_ratio,
        "avg_word_len": avg_word_len,
        "sender_suspicious": sender_suspicious,
        "mismatch_domain": mismatch_domain,
        "org_match": org_match
    }
