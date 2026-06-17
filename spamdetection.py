from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


DATA_PATH = Path(__file__).with_name("spam.csv")


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data = data.drop_duplicates()
    data["Category"] = data["Category"].replace({"ham": "Not Spam", "spam": "Spam"})
    return data


@st.cache_resource
def train_model():
    data = load_data()
    messages = data["Message"]
    categories = data["Category"]

    mess_train, mess_test, cat_train, cat_test = train_test_split(
        messages,
        categories,
        test_size=0.2,
        random_state=42,
        stratify=categories,
    )

    vectorizer = CountVectorizer(stop_words="english")
    train_features = vectorizer.fit_transform(mess_train)

    model = MultinomialNB()
    model.fit(train_features, cat_train)

    test_features = vectorizer.transform(mess_test)
    accuracy = accuracy_score(cat_test, model.predict(test_features))
    return model, vectorizer, accuracy, len(data)


def predict_message(message):
    model, vectorizer, _, _ = train_model()
    features = vectorizer.transform([message])
    prediction = model.predict(features)[0]
    probabilities = dict(zip(model.classes_, model.predict_proba(features)[0]))
    confidence = probabilities[prediction]
    return prediction, confidence, probabilities


st.set_page_config(
    page_title="Email Spam Detection",
    page_icon=":email:",
    layout="centered",
)

st.markdown(
    """
    <style>
        .stApp {
            background: #f6f7fb;
        }

        .main .block-container {
            max-width: 860px;
            padding-top: 3rem;
            padding-bottom: 3rem;
        }

        [data-testid="stVerticalBlock"] > [style*="flex-direction: column;"] {
            gap: 1rem;
        }

        .eyebrow {
            color: #667085;
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 0;
            margin-bottom: 0.35rem;
            text-transform: uppercase;
        }

        h1 {
            color: #182230;
            font-size: 2.4rem;
            letter-spacing: 0;
            margin-bottom: 0.4rem;
        }

        .intro {
            color: #475467;
            font-size: 1.02rem;
            line-height: 1.6;
            margin-bottom: 1.5rem;
        }

        .metric-strip {
            display: grid;
            gap: 0.75rem;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            margin: 1rem 0 1.5rem;
        }

        .metric {
            background: #f8fafc;
            border: 1px solid #e4e7ee;
            border-radius: 8px;
            padding: 0.9rem 1rem;
        }

        .metric span {
            color: #667085;
            display: block;
            font-size: 0.82rem;
            margin-bottom: 0.2rem;
        }

        .metric strong {
            color: #101828;
            font-size: 1.25rem;
        }

        .result {
            border-radius: 8px;
            margin-top: 1.25rem;
            padding: 1rem 1.1rem;
        }

        .result strong {
            display: block;
            font-size: 1.25rem;
            margin-bottom: 0.25rem;
        }

        .spam {
            background: #fff1f3;
            border: 1px solid #ffccd5;
            color: #9f1239;
        }

        .not-spam {
            background: #ecfdf3;
            border: 1px solid #abefc6;
            color: #067647;
        }

        @media (max-width: 640px) {
            .main .block-container {
                padding: 1rem;
            }

            h1 {
                font-size: 1.9rem;
            }

            .metric-strip {
                grid-template-columns: 1fr;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

_, _, accuracy, sample_count = train_model()

with st.container(border=True):
    st.markdown('<div class="eyebrow">Machine learning classifier</div>', unsafe_allow_html=True)
    st.title("Email Spam Detection")
    st.markdown(
        '<p class="intro">Paste a message below to check whether it looks like spam. '
        "The model is trained from the included SMS spam dataset and returns a "
        "confidence score with each prediction.</p>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="metric-strip">
            <div class="metric">
                <span>Training samples</span>
                <strong>{sample_count:,}</strong>
            </div>
            <div class="metric">
                <span>Validation accuracy</span>
                <strong>{accuracy:.1%}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    message = st.text_area(
        "Message",
        placeholder="Example: Congratulations, you won a prize! Reply now to claim.",
        height=150,
    )

    check_clicked = st.button("Check message", type="primary", width="stretch")

    if check_clicked:
        cleaned_message = message.strip()
        if not cleaned_message:
            st.warning("Enter a message before checking it.")
        else:
            prediction, confidence, probabilities = predict_message(cleaned_message)
            result_class = "spam" if prediction == "Spam" else "not-spam"
            st.markdown(
                f"""
                <div class="result {result_class}">
                    <strong>{prediction}</strong>
                    Confidence: {confidence:.1%}
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(float(confidence), text=f"{prediction} confidence")

            with st.expander("Prediction details"):
                details = pd.DataFrame(
                    {
                        "Label": list(probabilities.keys()),
                        "Probability": [f"{value:.1%}" for value in probabilities.values()],
                    }
                )
                st.dataframe(details, hide_index=True, width="stretch")
