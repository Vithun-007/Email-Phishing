import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from features import extract_handcrafted_features
from scipy.sparse import hstack
from sklearn.metrics import classification_report, accuracy_score

print("📥 Loading dataset...")
df = pd.read_csv("emails.csv")

# Detect main columns
cols = [c.lower() for c in df.columns]
text_col = next((c for c in df.columns if "text" in c.lower()), None)
label_col = next((c for c in df.columns if "type" in c.lower() or "label" in c.lower()), None)

print(f"Detected columns: {df.columns.tolist()}")

if not text_col or not label_col:
    raise ValueError("❌ Could not find 'email text' or 'label/type' column in dataset.")

# Clean data
df = df[[text_col, label_col]].dropna()
df[text_col] = df[text_col].astype(str).fillna("")  # Convert all to string
df[label_col] = df[label_col].astype(str).str.strip().str.lower().map(lambda x: 1 if "phish" in x else 0)

print("🔍 Extracting features...")
tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
X_text = tfidf.fit_transform(df[text_col])

# Handcrafted features
handcrafted_features = df[text_col].apply(lambda x: extract_handcrafted_features("", x, ""))
X_meta = pd.DataFrame(list(handcrafted_features))

scaler = StandardScaler()
X_meta_scaled = scaler.fit_transform(X_meta)

# Combine both
X_combined = hstack([X_text, X_meta_scaled])
y = df[label_col]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_combined, y, test_size=0.2, random_state=42)

print("⚙️ Training hybrid model...")
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save all artifacts
artifacts = {
    "model": model,
    "vectorizer": tfidf,
    "scaler": scaler
}
joblib.dump(artifacts, "hybrid_phish_model.joblib")

print("💾 Model saved as 'hybrid_phish_model.joblib'")
