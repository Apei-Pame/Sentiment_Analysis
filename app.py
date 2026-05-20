import pickle
import numpy as np
import gradio as gr

from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.datasets import imdb

from preprocess import clean_text

# =========================================================
# FIX FOR KERAS / TENSORFLOW VERSION COMPATIBILITY
# =========================================================

original_init = Layer.__init__

def patched_init(self, *args, **kwargs):
    kwargs.pop("quantization_config", None)
    original_init(self, *args, **kwargs)

Layer.__init__ = patched_init

# =========================================================
# LOAD MODELS
# =========================================================

with open('models/lr_model.pkl', 'rb') as f:
    lr_model = pickle.load(f)

with open('models/nb_model.pkl', 'rb') as f:
    nb_model = pickle.load(f)

with open('models/svm_model.pkl', 'rb') as f:
    svm_model = pickle.load(f)

with open('models/tfidf_vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)

# Load LSTM Model
lstm_model = load_model(
    'models/lstm_model.h5',
    compile=False
)

# Load IMDB Word Index
word_index = imdb.get_word_index()

# =========================================================
# PREDICTION FUNCTION
# =========================================================

def predict_sentiment(text_input, input_type):

    cleaned = clean_text(text_input)

    # TF-IDF Features
    features = tfidf.transform([cleaned])

    # Logistic Regression
    lr_pred = lr_model.predict(features)[0]
    lr_prob = max(lr_model.predict_proba(features)[0]) * 100

    # Naive Bayes
    nb_pred = nb_model.predict(features)[0]
    nb_prob = max(nb_model.predict_proba(features)[0]) * 100

    # SVM
    svm_pred = svm_model.predict(features)[0]
    svm_prob = max(svm_model.predict_proba(features)[0]) * 100

    # =====================================================
    # LSTM MODEL
    # =====================================================

    words = cleaned.split()

    encoded = [
        word_index.get(word, 0) + 3
        for word in words
    ]

    encoded = [
        i if i < 10000 else 0
        for i in encoded
    ]

    padded = pad_sequences(
        [encoded],
        maxlen=200
    )

    lstm_prob = float(
        lstm_model.predict(
            padded,
            verbose=0
        )[0][0]
    ) * 100

    lstm_pred = 1 if lstm_prob >= 50 else 0

    # =====================================================
    # MAJORITY VOTING
    # =====================================================

    all_predictions = [
        lr_pred,
        nb_pred,
        svm_pred,
        lstm_pred
    ]

    final_pred = 1 if sum(all_predictions) >= 2 else 0

    final_label = (
        "🟢 Positive 😊"
        if final_pred == 1
        else "🔴 Negative 😞"
    )

    icon = (
        "🎬"
        if input_type == "Movie Review"
        else "🐦"
    )

    # =====================================================
    # FORMAT LABEL
    # =====================================================

    def format_label(prediction, probability):

        sentiment = (
            "🟢 Positive"
            if prediction == 1
            else "🔴 Negative"
        )

        return f"{sentiment} ({probability:.1f}% confident)"

    # =====================================================
    # MARKDOWN OUTPUT
    # =====================================================

    result = f"""
# 📊 Sentiment Analysis Result

### {icon} Input Type
**{input_type}**

---

### 📝 Your Text

> {text_input[:250]}

---

# 🤖 Model Predictions

| Model | Prediction |
|---|---|
| Logistic Regression | {format_label(lr_pred, lr_prob)} |
| Naive Bayes | {format_label(nb_pred, nb_prob)} |
| SVM | {format_label(svm_pred, svm_prob)} |
| LSTM Deep Learning | {format_label(lstm_pred, lstm_prob)} |

---

# 🏆 Final Verdict

## {final_label}
"""

    return result

# =========================================================
# CUSTOM CSS
# =========================================================

custom_css = """
body {
    background: linear-gradient(135deg, #0f172a, #1e293b);
}

.gradio-container {
    font-family: 'Segoe UI', sans-serif;
}

#main-title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: white;
    margin-top: 10px;
}

#subtitle {
    text-align: center;
    color: #cbd5e1;
    margin-bottom: 30px;
    font-size: 18px;
}

textarea {
    font-size: 16px !important;
}

button {
    border-radius: 14px !important;
    font-size: 18px !important;
    font-weight: bold !important;
    transition: 0.3s;
}

button:hover {
    transform: scale(1.03);
}

.block {
    border-radius: 20px !important;
}
"""

# =========================================================
# BEAUTIFUL APP LAYOUT
# =========================================================

with gr.Blocks(
    css=custom_css,
    theme=gr.themes.Base()
) as app:

    # =====================================================
    # HEADER
    # =====================================================

    gr.HTML("""
    <div id="main-title">
        🎬🐦 AI Sentiment Analyzer
    </div>

    <div id="subtitle">
        Machine Learning + Deep Learning Sentiment Detection Dashboard
    </div>
    """)

    # =====================================================
    # MAIN DASHBOARD
    # =====================================================

    with gr.Row():

        # =================================================
        # LEFT SIDE INPUT PANEL
        # =================================================

        with gr.Column(scale=1):

            gr.HTML('<div class="glass">')

            gr.Markdown("## ✍️ Enter Your Text")

            text_input = gr.Textbox(
                lines=12,
                placeholder="""
Write your movie review or tweet here...

Examples:
• This movie was incredible!
• Worst day ever 😤
• Amazing gameplay and graphics!
                """,
                show_label=False
            )

            input_type = gr.Radio(
                choices=[
                    "🎬 Movie Review",
                    "🐦 Tweet"
                ],
                value="🎬 Movie Review",
                label="Choose Input Type"
            )

            analyze_btn = gr.Button(
                "🚀 Analyze Sentiment",
                variant="primary"
            )

            gr.HTML('</div>')

        # =================================================
        # RIGHT SIDE OUTPUT PANEL
        # =================================================

        with gr.Column(scale=1):

            gr.HTML('<div class="glass output-panel">')

            gr.Markdown("## 📊 AI Prediction Results")

            output = gr.Markdown(
                value="""
# 👋 Welcome

Your prediction results will appear here.

### Models Used:
- Logistic Regression
- Naive Bayes
- SVM
- LSTM Deep Learning
                """
            )

            gr.HTML('</div>')

    # =====================================================
    # EXAMPLES SECTION
    # =====================================================

    example_dropdown =gr.Dropdown(
        choices=[
            "🎬 Amazing movie review",
            "🎬 Bad movie review",
            "🐦 Positive tweet",
            "🐦 Negative tweet"
        ],
        label="⚡ Quick Examples",
        value=None
    )

    example_map = {
        "🎬 Amazing movie review": 
        "I absolutely loved this film! The acting was superb and the story was captivating.",

        "🎬 Bad movie review": 
        "This movie was a complete waste of time. Terrible plot and bad acting.",

        "🐦 Positive tweet": 
        "Had an amazing day at the beach! #fun #sunshine",

        "🐦 Negative tweet": 
        "Feeling so down today... everything seems to be going wrong. 😞"
    }

    def load_example(choice):
        if choice is not None:
            return "", "🎬 Movie Review"

        text = example_map[choice]

        if "Tweet" in choice:
            input_type = "🐦 Tweet"
        else:
            input_type = "🎬 Movie Review"

        return text, input_type
    
    example_dropdown.change(
        fn=load_example,
        inputs=example_dropdown,
        outputs=[text_input, input_type]    
    )   

    # =====================================================
    # BUTTON FUNCTION
    # =====================================================

    analyze_btn.click(
        fn=predict_sentiment,
        inputs=[text_input, input_type],
        outputs=output
    )

# =========================================================
# RUN APP
# =========================================================

if __name__ == "__main__":
    app.launch(share=True)