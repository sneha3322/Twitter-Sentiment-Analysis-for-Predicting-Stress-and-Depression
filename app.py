import streamlit as st

# Set page config
st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="🧠",
    layout="wide"
)

# Sidebar navigation
page = st.sidebar.selectbox("Choose a page", [
    "Data Overview",
    "Preprocessing",
    "Sentiment Analysis",
    "Model Training",
    "Live Prediction"
])

# Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os
from textblob import TextBlob, Word
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Conv1D, GlobalMaxPooling1D, Bidirectional, GRU
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import pickle

@st.cache_resource
def download_nltk_resources():
    nltk.download("stopwords")
    nltk.download("wordnet")
    nltk.download("punkt")

download_nltk_resources()

@st.cache_data
def load_data():
    try:
        df = pd.read_csv("Mental-Health-Twitter.csv")
        return df
    except FileNotFoundError:
        st.warning("File not found. Using sample data.")
        return pd.DataFrame({
            'post_text': [
                "I'm diagnosed with anxiety and depression.",
                "Relaxing Sunday vibes.",
                "Can't sleep due to stress.",
                "Cute bears in retro style.",
                "Packing lists are chaotic."
            ]
        })

df = load_data()

def preprocess_text(text_series):
    text_series = text_series.str.lower()
    text_series = text_series.apply(lambda x: re.sub(r'\d+', '', x))
    text_series = text_series.apply(lambda x: re.sub(r'[^\w\s]', '', x))
    sw = set(stopwords.words("english"))
    text_series = text_series.apply(lambda x: " ".join(word for word in x.split() if word not in sw))
    text_series = text_series.apply(lambda x: " ".join([Word(word).lemmatize() for word in x.split()]))
    return text_series

def analyze_sentiment(text_series):
    sentiments = [TextBlob(text).sentiment for text in text_series]
    return pd.DataFrame(sentiments)

def classify_emotion(p):
    if p <= -0.6:
        return "😞 Highly Depressed"
    elif -0.6 < p <= -0.2:
        return "😔 Moderately Depressed"
    elif -0.2 < p < 0.2:
        return "😐 Stable"
    elif 0.2 <= p < 0.6:
        return "🙂 Mild Stress"
    else:
        return "😄 Healthy"


if 'processed_text' not in df.columns:
    df['processed_text'] = preprocess_text(df['post_text'])

sentiment_df = analyze_sentiment(df['processed_text'])
df = pd.concat([df.reset_index(drop=True), sentiment_df], axis=1)
df["label"] = df["polarity"].apply(classify_emotion)

if page == "Data Overview":
    st.header("📊 Data Overview")

    st.markdown("This dataset is sourced from Twitter posts and contains information about individuals' mental health-related expressions. The aim is to classify emotional states such as stress, depression, and anxiety using sentiment analysis and machine learning models.")

    st.subheader("1️⃣ Raw Dataset Preview")
    st.dataframe(df.head())

    st.subheader("2️⃣ Dataset Information")
    buffer = df.info(buf=None)
    st.text("Total Rows: {}".format(df.shape[0]))
    st.text("Total Columns: {}".format(df.shape[1]))
    st.text("Column Types:")
    st.text(df.dtypes)

    st.subheader("3️⃣ Columns Description")
    st.markdown("""
    - **post_text**: Raw text data from social media.
    - **processed_text**: Cleaned and preprocessed version of post_text.
    - **polarity**: Sentiment polarity score (-1 to 1).
    - **subjectivity**: Subjectivity of text (0 to 1).
    - **label**: Emotion classification label (Severe, Moderate, Neutral, Mild, Low).
    """)

    st.subheader("4️⃣ Missing Values per Column")
    missing_values = df.isnull().sum()
    st.write(missing_values[missing_values > 0])

    fig_mv, ax_mv = plt.subplots()
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
    ax_mv.set_title("Missing Values Heatmap")
    st.pyplot(fig_mv)

    st.subheader("5️⃣ Emotion Label Distribution")
    fig_lbl, ax_lbl = plt.subplots()
    sns.countplot(data=df, x='label', order=df['label'].value_counts().index, palette='Set2')
    ax_lbl.set_title("Label Distribution")
    st.pyplot(fig_lbl)

    st.subheader("6️⃣ Post Length Distribution")
    df['post_length'] = df['post_text'].apply(len)
    fig_len, ax_len = plt.subplots()
    sns.histplot(df['post_length'], bins=30, kde=True, ax=ax_len, color='skyblue')
    ax_len.set_title("Distribution of Post Lengths")
    st.pyplot(fig_len)


elif page == "Preprocessing":
    st.header("🧹 Text Preprocessing")
    st.markdown("Preprocessing is essential to clean the raw text and make it suitable for machine learning models. Below are the preprocessing steps applied:")

    st.markdown("""
    #### ✨ Steps Applied:
    1. **Lowercasing** – Converts all text to lowercase to avoid case mismatch.
    2. **Removing Numbers** – Deletes numerical digits that add noise.
    3. **Removing Punctuation** – Cleans special characters like !, ?, .
    4. **Removing Stopwords** – Filters out commonly used words like “is”, “the”, etc.
    5. **Lemmatization** – Reduces words to their root form, e.g., “running” → “run”
    """)

    st.subheader("📌 Sample Before and After Cleaning")
    index = st.slider("Select a row to preview", min_value=0, max_value=len(df)-1, value=0)
    original = df['post_text'].iloc[index]
    processed = preprocess_text(pd.Series([original])).iloc[0]

    st.write("**Original Text:**")
    st.info(original)

    st.write("**Cleaned Text:**")
    st.success(processed)

    st.subheader("📊 Text Length Distribution Before & After Cleaning")
    df['original_length'] = df['post_text'].apply(len)
    df['cleaned_length'] = preprocess_text(df['post_text']).apply(len)

    fig_len, ax_len = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(df['original_length'], ax=ax_len[0], bins=30, color='coral')
    ax_len[0].set_title("Before Cleaning")

    sns.histplot(df['cleaned_length'], ax=ax_len[1], bins=30, color='seagreen')
    ax_len[1].set_title("After Cleaning")
    st.pyplot(fig_len)

    st.subheader("📈 Word Count Comparison")
    df['original_word_count'] = df['post_text'].apply(lambda x: len(x.split()))
    df['cleaned_word_count'] = preprocess_text(df['post_text']).apply(lambda x: len(x.split()))

    fig_wc, ax_wc = plt.subplots()
    sns.boxplot(data=df[['original_word_count', 'cleaned_word_count']], palette='Set1')
    ax_wc.set_title("Word Count Before vs After Cleaning")
    st.pyplot(fig_wc)


elif page == "Sentiment Analysis":
    st.header("📊 Sentiment & Emotion Analysis")

    st.markdown("""
    This section helps us analyze the **emotional state** of users based on their posts using **TextBlob**, which calculates:
    - **Polarity**: Ranges from -1 (negative) to +1 (positive)
    - **Subjectivity**: Ranges from 0 (objective) to 1 (subjective)

    Based on polarity scores, emotions are classified as:
    - `Severe`, `Moderate`, `Neutral`, `Mild`, `Low`
    """)

    st.subheader("🔍 Sample Sentiment Labels")
    st.dataframe(df[['post_text', 'polarity', 'subjectivity', 'label']].head(10))

    st.subheader("📈 Emotion Distribution")
    fig1, ax1 = plt.subplots()
    sns.countplot(x=df['label'], palette='coolwarm', order=df['label'].value_counts().index)
    ax1.set_title("Emotion Distribution")
    st.pyplot(fig1)

    st.subheader("📊 Polarity vs Subjectivity Scatter Plot")
    fig2, ax2 = plt.subplots()
    sns.scatterplot(data=df, x='polarity', y='subjectivity', hue='label', alpha=0.6)
    ax2.set_title("Polarity vs Subjectivity")
    st.pyplot(fig2)

    st.subheader("☁️ Word Cloud by Emotion")
    from wordcloud import WordCloud
    selected_emotion = st.selectbox("Select Emotion for Word Cloud", df['label'].unique())
    text = " ".join(df[df['label'] == selected_emotion]['processed_text'])
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    fig_wc, ax_wc = plt.subplots(figsize=(10, 4))
    ax_wc.imshow(wordcloud, interpolation='bilinear')
    ax_wc.axis("off")
    st.pyplot(fig_wc)

    st.subheader("📄 View Posts by Emotion")
    emotion_type = st.selectbox("Choose Emotion to Explore Posts:", df['label'].unique(), key='emotion_post')
    st.dataframe(df[df['label'] == emotion_type][['post_text', 'polarity', 'subjectivity']].head())

    st.subheader("📉 Average Polarity by Emotion")
    avg_polarity = df.groupby('label')['polarity'].mean().sort_values()
    fig_bar, ax_bar = plt.subplots()
    avg_polarity.plot(kind='barh', color='skyblue', ax=ax_bar)
    ax_bar.set_title("Average Polarity Score by Emotion")
    st.pyplot(fig_bar)


elif page == "Model Training":
    st.header("⚙️ Train & Evaluate Models")

    # Encode target labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['label'])

    # Tokenizer for DL models
    tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
    tokenizer.fit_on_texts(df['processed_text'])
    sequences = tokenizer.texts_to_sequences(df['processed_text'])
    padded = pad_sequences(sequences, maxlen=100)

    model_type = st.radio("Choose Model", ["LSTM", "CNN", "BiLSTM", "GRU", "Logistic Regression", "Random Forest", "XGBoost"])

    if st.button(f"Train {model_type} with Feature Extraction and Tuning"):
        with st.spinner(f"Training and tuning {model_type}..."):

            if model_type in ["LSTM", "CNN", "BiLSTM", "GRU"]:
                X_train, X_test, y_train, y_test = train_test_split(padded, y, test_size=0.2, random_state=42)

                model = Sequential()
                model.add(Embedding(5000, 64, input_length=100))

                if model_type == "LSTM":
                    model.add(LSTM(64))
                elif model_type == "CNN":
                    model.add(Conv1D(128, 5, activation='relu'))
                    model.add(GlobalMaxPooling1D())
                elif model_type == "BiLSTM":
                    model.add(Bidirectional(LSTM(64)))
                elif model_type == "GRU":
                    model.add(GRU(64))

                model.add(Dropout(0.3))
                model.add(Dense(64, activation='relu'))
                model.add(Dense(len(label_encoder.classes_), activation='softmax'))

                model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

                history = model.fit(X_train, y_train, epochs=5, batch_size=32, validation_data=(X_test, y_test), verbose=0)

                model.save(f"{model_type.lower()}_model.h5")

                # Save tokenizer and label encoder
                with open("tokenizer.pkl", "wb") as handle:
                    pickle.dump(tokenizer, handle)
                with open("label_encoder.npy", "wb") as f:
                    np.save(f, label_encoder.classes_)

                # Evaluate
                loss, acc = model.evaluate(X_test, y_test)
                st.success(f"{model_type} Accuracy: {acc*100:.2f}%")

                st.subheader("📊 Training Performance")
                fig, ax = plt.subplots(1, 2, figsize=(14, 4))
                ax[0].plot(history.history['accuracy'], label='Train Accuracy')
                ax[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
                ax[0].legend()
                ax[0].set_title("Accuracy Over Epochs")

                ax[1].plot(history.history['loss'], label='Train Loss')
                ax[1].plot(history.history['val_loss'], label='Validation Loss')
                ax[1].legend()
                ax[1].set_title("Loss Over Epochs")
                st.pyplot(fig)

            else:
                # Use TF-IDF for ML models
                from sklearn.feature_extraction.text import TfidfVectorizer
                from sklearn.model_selection import GridSearchCV

                tfidf = TfidfVectorizer(max_features=5000)
                X_tfidf = tfidf.fit_transform(df['processed_text'])

                X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42)

                # Define model and param grid
                if model_type == "Logistic Regression":
                    model = LogisticRegression()
                    param_grid = {'C': [0.01, 0.1, 1, 10]}
                elif model_type == "Random Forest":
                    model = RandomForestClassifier()
                    param_grid = {'n_estimators': [50, 100, 200]}
                elif model_type == "XGBoost":
                    model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
                    param_grid = {'n_estimators': [50, 100], 'max_depth': [3, 5]}

                grid = GridSearchCV(model, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
                grid.fit(X_train, y_train)

                best_model = grid.best_estimator_
                preds = best_model.predict(X_test)

                acc = accuracy_score(y_test, preds)
                st.success(f"{model_type} Accuracy (Tuned): {acc * 100:.2f}%")
                st.write("🔍 Best Hyperparameters:", grid.best_params_)

                # Save model, tfidf and encoder
                with open(f"{model_type.lower()}_model.pkl", "wb") as f:
                    pickle.dump(best_model, f)
                with open("tfidf_vectorizer.pkl", "wb") as f:
                    pickle.dump(tfidf, f)
                with open("label_encoder.npy", "wb") as f:
                    np.save(f, label_encoder.classes_)

                # Classification Report
                from sklearn.metrics import classification_report, confusion_matrix
                report_df = pd.DataFrame(classification_report(y_test, preds, output_dict=True, target_names=label_encoder.classes_)).transpose()
                st.subheader("Classification Report")
                st.dataframe(report_df)

                # Confusion Matrix
                st.subheader("Confusion Matrix")
                cm = confusion_matrix(y_test, preds)
                fig_cm, ax_cm = plt.subplots()
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
                ax_cm.set_xlabel("Predicted")
                ax_cm.set_ylabel("Actual")
                st.pyplot(fig_cm)


elif page == "Live Prediction":
    st.header("📊 Live Stress & Depression Sentiment Prediction")
    st.markdown("Analyze mental health signals from user input using trained ML/DL models.")

    user_text = st.text_area("💬 Enter a tweet or sentence:", placeholder="e.g. I feel overwhelmed and anxious lately...")

    selected_model = st.radio("🔍 Choose a model for prediction:", 
                              ["LSTM", "CNN", "BiLSTM", "GRU", "Logistic Regression", "Random Forest", "XGBoost"],
                              horizontal=True)

    if st.button("🔎 Predict Emotion"):
        if not user_text.strip():
            st.warning("⚠️ Please enter some text first.")
            st.stop()

        cleaned = preprocess_text(pd.Series([user_text]))[0]
        sentiment = TextBlob(cleaned).sentiment
        emotion = classify_emotion(sentiment.polarity)

        try:
            if selected_model in ["LSTM", "CNN", "BiLSTM", "GRU"]:
                with open("tokenizer.pkl", "rb") as handle:
                    tokenizer = pickle.load(handle)
                seq = tokenizer.texts_to_sequences([cleaned])
                input_data = pad_sequences(seq, maxlen=100)

                model = load_model(f"{selected_model.lower()}_model.h5")
                prediction = model.predict(input_data)
                predicted_class = np.argmax(prediction)
                prob = prediction[0]
            else:
                # Load TF-IDF vectorizer for ML models
                with open("tfidf_vectorizer.pkl", "rb") as f:
                    tfidf = pickle.load(f)
                input_data = tfidf.transform([cleaned])

                with open(f"{selected_model.lower()}_model.pkl", "rb") as f:
                    model = pickle.load(f)
                prediction = model.predict_proba(input_data)[0]
                predicted_class = np.argmax(prediction)
                prob = prediction

            class_labels = np.load("label_encoder.npy", allow_pickle=True)
            predicted_label = class_labels[predicted_class]

            st.success("✅ Prediction Complete")

            # Display results in 3 columns
            col1, col2, col3 = st.columns(3)
            col1.metric("🧠 Predicted Emotion", predicted_label)
            col2.metric("🌀 Polarity", round(sentiment.polarity, 4))
            col3.metric("📌 Subjectivity", round(sentiment.subjectivity, 4))

            # Probability bar chart
            st.subheader("📈 Prediction Confidence")
            prob_df = pd.DataFrame({'Label': class_labels, 'Probability': prob})
            fig_prob = plt.figure(figsize=(8,3))
            sns.barplot(x='Label', y='Probability', data=prob_df, palette='coolwarm')
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig_prob)

            st.markdown("🔎 _Note: Polarity is used for rule-based classification (Severe to Low), whereas the model uses vectorized text for training._")

        except Exception as e:
            st.error("❌ Error during prediction.")
            st.exception(e)


st.sidebar.markdown("---")
st.sidebar.markdown("### 📘 About the Application")
st.sidebar.markdown("""
**Mental Health Sentiment Analyzer** is a real-time web application that detects  
early signs of **stress, depression, and emotional distress** from social media posts  
using advanced **Natural Language Processing (NLP)** and **Machine/Deep Learning** techniques.

Developed with a focus on real-world mental health challenges 👩‍💻
""")
