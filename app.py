import streamlit as st
import pandas as pd
from pathlib import Path
from io import StringIO

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 HelpDesk AI")

st.write(
    "Welcome to HelpDesk AI! This app uses machine learning "
    "to automatically categorize support requests into "
    "Technology, Billing, or Account Access."
)

st.divider()


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

DATA_PATH = Path(__file__).parent / "tickets.csv"

if not DATA_PATH.exists():
    st.error(
        "We couldn't find tickets.csv. "
        "Please place tickets.csv in the same folder as app.py."
    )
    st.stop()

try:
    csv_contents = DATA_PATH.read_text(encoding="utf-8")

    if not csv_contents.strip():
        st.error("Your CSV file is empty. Please check tickets.csv.")
        st.stop()

    df = pd.read_csv(StringIO(csv_contents))

except Exception:
    st.error(
        "There was a problem reading tickets.csv. "
        "Please check that it is a valid CSV file."
    )
    st.stop()


# --------------------------------------------------
# 3. VALIDATE DATASET
# --------------------------------------------------

required_columns = ["request", "category"]

expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

if not all(column in df.columns for column in required_columns):
    st.error(
        "Invalid dataset: Your CSV must contain "
        "'request' and 'category' columns."
    )
    st.stop()

if df[required_columns].isnull().any().any():
    st.error(
        "Invalid dataset: Some requests or categories are missing."
    )
    st.stop()

if df["request"].astype(str).str.strip().eq("").any():
    st.error("Invalid dataset: Some support requests are blank.")
    st.stop()

if df["category"].astype(str).str.strip().eq("").any():
    st.error("Invalid dataset: Some categories are blank.")
    st.stop()

if len(df) != 90:
    st.error(
        f"Invalid dataset: Expected exactly 90 requests, "
        f"but found {len(df)}."
    )
    st.stop()

actual_counts = df["category"].value_counts().to_dict()

if actual_counts != expected_counts:
    st.error(
        "Invalid dataset: Expected exactly 30 Technology, "
        "30 Billing, and 30 Account Access requests."
    )
    st.stop()


# --------------------------------------------------
# 4. TRAIN AND EVALUATE MODEL
# --------------------------------------------------

@st.cache_data
def train_and_evaluate(csv_text):

    data = pd.read_csv(StringIO(csv_text))

    X = data["request"]
    y = data["category"]

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create machine learning pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer()
        ),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate using testing data
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return (
        model,
        accuracy,
        len(X_train),
        len(X_test),
        data["category"].value_counts().to_dict()
    )


try:
    model, accuracy, training_size, testing_size, counts = (
        train_and_evaluate(csv_contents)
    )

except Exception as error:
    st.error(
        "The AI model could not be trained. "
        "Please check your dataset."
    )
    st.stop()


# --------------------------------------------------
# 5. DATASET AND MODEL PERFORMANCE
# --------------------------------------------------

st.header("📊 Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Requests", len(df))
col2.metric("Training Examples", training_size)
col3.metric("Testing Examples", testing_size)

st.subheader("Requests by Category")

for category, count in expected_counts.items():
    st.write(f"**{category}:** {count} requests")

st.divider()

st.header("🧠 Model Performance")

st.metric(
    "Test Accuracy",
    f"{accuracy * 100:.1f}%"
)

st.caption(
    "Accuracy measures how often the model correctly categorized "
    "fictional test requests it did not train on. It does not measure "
    "confidence in an individual prediction."
)

st.write(f"Number of test examples: **{testing_size}**")

st.divider()


# --------------------------------------------------
# 6. REQUEST CLASSIFICATION INTERFACE
# --------------------------------------------------

st.header("🔎 Classify a Support Request")

st.write(
    "Enter a support request below. The AI will predict "
    "which department should handle it."
)

user_request = st.text_area(
    "Enter your support request:",
    height=180,
    placeholder=(
        "Example: My computer keeps freezing "
        "whenever I open multiple applications."
    )
)

if st.button(
    "🚀 Classify Request",
    use_container_width=True
):

    if not user_request.strip():

        st.warning(
            "Please enter a support request before classifying."
        )

    else:

        prediction = model.predict([user_request.strip()])[0]

        st.subheader("Prediction Result")

        if prediction == "Technology":
            st.success("💻 Technology")

        elif prediction == "Billing":
            st.success("💳 Billing")

        elif prediction == "Account Access":
            st.success("🔐 Account Access")

        st.info(
            "This is an AI prediction, not a guaranteed answer. "
            "Please review the result before assigning the request."
        )


# --------------------------------------------------
# 7. EXAMPLE REQUESTS
# --------------------------------------------------

st.divider()

st.header("💡 Example Support Requests")

st.write("Try entering one of these examples:")

st.markdown(
    """
    **Example 1 — Technology**

    My laptop keeps freezing whenever I open multiple applications.

    **Example 2 — Billing**

    I was charged twice for the same monthly subscription.

    **Example 3 — Account Access**

    I forgot my password and cannot sign in to my account.
    """
)


# --------------------------------------------------
# 8. HOW IT WORKS
# --------------------------------------------------

st.divider()

st.header("⚙️ How It Works")

st.markdown(
    """
    **1. Dataset**

    The app loads 90 fictional support requests from tickets.csv.

    **2. Training**

    The dataset is divided into 80% training data and 20% testing data.

    **3. Text Processing**

    TF-IDF converts written support requests into numerical
    information that the machine learning model can understand.

    **4. Machine Learning**

    Logistic Regression learns patterns from the training
    examples and predicts a category for new requests.

    **5. Prediction**

    The app displays one of three categories:

    - 💻 Technology
    - 💳 Billing
    - 🔐 Account Access
    """
)


# --------------------------------------------------
# 9. IMPORTANT NOTICE
# --------------------------------------------------

st.divider()

st.warning(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may still receive a category."
)

st.caption(
    "Privacy: User requests are processed in the app and are not "
    "saved or sent to external services."
)

