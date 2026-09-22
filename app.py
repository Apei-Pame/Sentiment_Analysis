import pickle
import numpy as np
import gradio as gr

from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.datasets import imdb

from preprocess import clean_text


# =========================================================
# KERAS / TENSORFLOW VERSION COMPATIBILITY
# =========================================================

original_init = Layer.__init__


def patched_init(self, *args, **kwargs):
    kwargs.pop("quantization_config", None)
    original_init(self, *args, **kwargs)


Layer.__init__ = patched_init


# =========================================================
# LOAD MODELS
# =========================================================

print("Loading models...")

with open("models/lr_model.pkl", "rb") as f:
    lr_model = pickle.load(f)

with open("models/nb_model.pkl", "rb") as f:
    nb_model = pickle.load(f)

with open("models/svm_model.pkl", "rb") as f:
    svm_model = pickle.load(f)

with open("models/tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

lstm_model = load_model(
    "models/lstm_model.h5",
    compile=False
)

word_index = imdb.get_word_index()

print("All models loaded successfully.")


# =========================================================
# EXAMPLE DATA
# =========================================================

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


# =========================================================
# PREDICTION FUNCTION
# =========================================================

def predict_sentiment(text_input, input_type):

    # -----------------------------------------------------
    # INPUT VALIDATION
    # -----------------------------------------------------

    if not text_input or not text_input.strip():

        empty_card = """
        <div class="result-empty">
            <div class="empty-icon">✏️</div>

            <div class="empty-title">
                No text entered
            </div>

            <div class="empty-sub">
                Please type or paste some text above,
                then click <strong>Analyze Sentiment</strong>.
            </div>
        </div>
        """

        return empty_card, "", "", "", "", ""


    # -----------------------------------------------------
    # TEXT PREPROCESSING
    # -----------------------------------------------------

    cleaned = clean_text(text_input)


    # -----------------------------------------------------
    # TF-IDF FEATURES
    # -----------------------------------------------------

    features = tfidf.transform([cleaned])


    # -----------------------------------------------------
    # LOGISTIC REGRESSION
    # -----------------------------------------------------

    lr_pred = lr_model.predict(features)[0]

    lr_prob = (
        max(lr_model.predict_proba(features)[0])
        * 100
    )


    # -----------------------------------------------------
    # NAIVE BAYES
    # -----------------------------------------------------

    nb_pred = nb_model.predict(features)[0]

    nb_prob = (
        max(nb_model.predict_proba(features)[0])
        * 100
    )


    # -----------------------------------------------------
    # SVM
    # -----------------------------------------------------

    svm_pred = svm_model.predict(features)[0]

    svm_prob = (
        max(svm_model.predict_proba(features)[0])
        * 100
    )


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

    final_pred = (
        1
        if sum(all_predictions) >= 2
        else 0
    )

    positive_count = sum(all_predictions)
    negative_count = 4 - positive_count


    # =====================================================
    # MODEL CARD GENERATOR
    # =====================================================

    def model_card_html(
        name,
        icon,
        prediction,
        probability
    ):

        sentiment_class = (
            "positive"
            if prediction == 1
            else "negative"
        )

        sentiment_label = (
            "Positive"
            if prediction == 1
            else "Negative"
        )

        sentiment_icon = (
            "▲"
            if prediction == 1
            else "▼"
        )

        prob_bar_color = (
            "var(--sentiment-positive)"
            if prediction == 1
            else "var(--sentiment-negative)"
        )

        return f"""
        <div class="model-card {sentiment_class}">

            <div class="model-card-icon">
                {icon}
            </div>

            <div class="model-card-name">
                {name}
            </div>

            <div class="model-card-sentiment {sentiment_class}">
                {sentiment_icon}
                {sentiment_label}
            </div>

            <div class="model-card-prob-track">

                <div
                    class="model-card-prob-fill"
                    style="
                        width:{probability:.1f}%;
                        background:{prob_bar_color};
                    "
                ></div>

            </div>

            <div class="model-card-prob-label">
                {probability:.1f}%
            </div>

        </div>
        """


    # =====================================================
    # BUILD MODEL RESULTS
    # =====================================================

    lr_card = model_card_html(
        "Logistic Regression",
        "📈",
        lr_pred,
        lr_prob
    )

    nb_card = model_card_html(
        "Naive Bayes",
        "📊",
        nb_pred,
        nb_prob
    )

    svm_card = model_card_html(
        "SVM",
        "🎯",
        svm_pred,
        svm_prob
    )

    lstm_card = model_card_html(
        "LSTM",
        "🧠",
        lstm_pred,
        lstm_prob
    )


    models_html = f"""
    <div class="models-grid">

        {lr_card}
        {nb_card}
        {svm_card}
        {lstm_card}

    </div>
    """


    # =====================================================
    # FINAL VERDICT
    # =====================================================

    if final_pred == 1:

        verdict_class = "positive"
        verdict_emoji = "😊"
        verdict_label = "Positive"
        verdict_icon = "🟢"

    else:

        verdict_class = "negative"
        verdict_emoji = "😞"
        verdict_label = "Negative"
        verdict_icon = "🔴"


    consensus_text = (
        f"{positive_count}/4 models predicted positive, "
        f"{negative_count}/4 predicted negative"
    )


    verdict_html = f"""
    <div class="verdict-card {verdict_class}">

        <div class="verdict-badge">
            FINAL VERDICT
        </div>

        <div class="verdict-main">

            <span class="verdict-icon">
                {verdict_icon}
            </span>

            <span class="verdict-label">
                {verdict_label}
            </span>

            <span class="verdict-emoji">
                {verdict_emoji}
            </span>

        </div>

        <div class="verdict-consensus">
            {consensus_text}
        </div>

    </div>
    """


    # =====================================================
    # INPUT ECHO
    # =====================================================

    type_icon = (
        "🎬"
        if "Movie" in input_type
        else "🐦"
    )

    type_label = (
        "Movie Review"
        if "Movie" in input_type
        else "Tweet"
    )

    preview = (
        text_input[:200]
        + ("..." if len(text_input) > 200 else "")
    )


    input_echo_html = f"""
    <div class="input-echo">

        <span class="input-echo-type">
            {type_icon} {type_label}
        </span>

        <span class="input-echo-text">
            "{preview}"
        </span>

    </div>
    """


    # =====================================================
    # RETURN RESULTS
    # =====================================================

    return (
        input_echo_html,
        models_html,
        verdict_html,
        "",
        "",
        ""
    )


# =========================================================
# EXAMPLE HANDLER
# =========================================================

def fill_example(key):

    text = example_map[key]

    if "Tweet" in key:
        return text, "🐦 Tweet"

    return text, "🎬 Movie Review"


# =========================================================
# CUSTOM CSS
# =========================================================

custom_css = """

/* =====================================================
   DESIGN VARIABLES
   ===================================================== */

:root {

    --bg-primary: #0f172a;
    --bg-secondary: #1e293b;
    --bg-card: #1e293b;
    --bg-card-hover: #253349;
    --bg-input: #0f172a;

    --border-color: #334155;

    --border-radius: 14px;
    --border-radius-sm: 10px;

    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --text-muted: #64748b;

    --accent: #6366f1;
    --accent-hover: #818cf8;

    --accent-glow:
        rgba(99, 102, 241, 0.25);

    --sentiment-positive: #22c55e;

    --sentiment-positive-bg:
        rgba(34, 197, 94, 0.10);

    --sentiment-negative: #ef4444;

    --sentiment-negative-bg:
        rgba(239, 68, 68, 0.10);

    --shadow-sm:
        0 1px 3px rgba(0,0,0,0.3);

    --shadow-md:
        0 4px 12px rgba(0,0,0,0.35);

    --shadow-lg:
        0 8px 30px rgba(0,0,0,0.40);

    --transition:
        all 0.25s cubic-bezier(.4,0,.2,1);
}


/* =====================================================
   BASE
   ===================================================== */

body,
.gradio-container {

    background:
        var(--bg-primary) !important;

    color:
        var(--text-primary) !important;

    font-family:
        'Inter',
        'Segoe UI',
        system-ui,
        -apple-system,
        sans-serif !important;
}


.gradio-container {

    max-width:
        820px !important;

    margin:
        0 auto !important;

    padding:
        24px 16px !important;
}


/* =====================================================
   HEADER
   ===================================================== */

.app-header {

    text-align: center;

    padding:
        36px 20px 28px;

    margin-bottom:
        8px;
}


.app-header-title {

    font-size:
        34px;

    font-weight:
        800;

    color:
        var(--text-primary);

    letter-spacing:
        -0.5px;

    margin:
        0 0 8px;

    line-height:
        1.2;
}


.app-header-sub {

    font-size:
        15px;

    color:
        var(--text-secondary);

    font-weight:
        400;

    margin:
        0;

    line-height:
        1.5;
}


.header-badges {

    display:
        flex;

    gap:
        8px;

    justify-content:
        center;

    margin-top:
        14px;

    flex-wrap:
        wrap;
}


.header-badge {

    display:
        inline-flex;

    align-items:
        center;

    gap:
        5px;

    font-size:
        12px;

    font-weight:
        600;

    color:
        var(--text-secondary);

    background:
        var(--bg-secondary);

    border:
        1px solid var(--border-color);

    border-radius:
        20px;

    padding:
        4px 12px;
}


/* =====================================================
   CARDS
   ===================================================== */

.card {

    background:
        var(--bg-card);

    border:
        1px solid var(--border-color);

    border-radius:
        var(--border-radius);

    padding:
        28px;

    margin-bottom:
        16px;

    box-shadow:
        var(--shadow-sm);

    transition:
        var(--transition);
}


.card:hover {

    border-color:
        #475569;
}


.card-title {

    font-size:
        15px;

    font-weight:
        700;

    color:
        var(--text-secondary);

    text-transform:
        uppercase;

    letter-spacing:
        0.8px;

    margin:
        0 0 18px;

    display:
        flex;

    align-items:
        center;

    gap:
        8px;
}


/* =====================================================
   TEXTAREA
   ===================================================== */

.gradio-container textarea {

    background:
        var(--bg-input) !important;

    border:
        1px solid var(--border-color) !important;

    border-radius:
        var(--border-radius-sm) !important;

    color:
        var(--text-primary) !important;

    font-size:
        15px !important;

    padding:
        14px !important;

    transition:
        var(--transition) !important;

    line-height:
        1.6 !important;
}


.gradio-container textarea:focus {

    border-color:
        var(--accent) !important;

    box-shadow:
        0 0 0 3px var(--accent-glow) !important;

    outline:
        none !important;
}


.gradio-container textarea::placeholder {

    color:
        var(--text-muted) !important;
}


/* =====================================================
   RADIO
   ===================================================== */

.gradio-container input[type="radio"] + label,
.gradio-container .radio-group label {

    border-radius:
        var(--border-radius-sm) !important;

    font-weight:
        500 !important;

    transition:
        var(--transition) !important;
}


/* =====================================================
   BUTTONS
   ===================================================== */

.gradio-container button.primary {

    background:
        var(--accent) !important;

    border:
        none !important;

    border-radius:
        var(--border-radius-sm) !important;

    color:
        white !important;

    font-size:
        16px !important;

    font-weight:
        700 !important;

    padding:
        12px 28px !important;

    transition:
        var(--transition) !important;

    box-shadow:
        0 2px 8px var(--accent-glow) !important;

    letter-spacing:
        0.3px;

    cursor:
        pointer !important;
}


.gradio-container button.primary:hover {

    background:
        var(--accent-hover) !important;

    box-shadow:
        0 4px 16px var(--accent-glow) !important;

    transform:
        translateY(-1px) !important;
}


.gradio-container button.primary:active {

    transform:
        translateY(0) !important;
}


.gradio-container button.secondary {

    background:
        var(--bg-input) !important;

    border:
        1px solid var(--border-color) !important;

    border-radius:
        var(--border-radius-sm) !important;

    color:
        var(--text-secondary) !important;

    font-size:
        13px !important;

    font-weight:
        500 !important;

    padding:
        8px 14px !important;

    transition:
        var(--transition) !important;

    cursor:
        pointer !important;
}


.gradio-container button.secondary:hover {

    border-color:
        var(--accent) !important;

    color:
        var(--text-primary) !important;

    background:
        var(--bg-card-hover) !important;
}


/* =====================================================
   MODEL GRID
   ===================================================== */

.models-grid {

    display:
        grid;

    grid-template-columns:
        repeat(4, 1fr);

    gap:
        12px;
}


.model-card {

    background:
        var(--bg-input);

    border:
        1px solid var(--border-color);

    border-radius:
        var(--border-radius-sm);

    padding:
        18px 14px;

    text-align:
        center;

    transition:
        var(--transition);
}


.model-card:hover {

    border-color:
        #475569;

    transform:
        translateY(-2px);

    box-shadow:
        var(--shadow-md);
}


.model-card.positive {

    border-bottom:
        3px solid var(--sentiment-positive);
}


.model-card.negative {

    border-bottom:
        3px solid var(--sentiment-negative);
}


.model-card-icon {

    font-size:
        24px;

    margin-bottom:
        6px;
}


.model-card-name {

    font-size:
        12px;

    font-weight:
        600;

    color:
        var(--text-secondary);

    margin-bottom:
        10px;

    line-height:
        1.3;

    min-height:
        2em;
}


.model-card-sentiment {

    font-size:
        13px;

    font-weight:
        700;

    margin-bottom:
        10px;

    padding:
        3px 8px;

    border-radius:
        6px;

    display:
        inline-block;
}


.model-card-sentiment.positive {

    color:
        var(--sentiment-positive);

    background:
        var(--sentiment-positive-bg);
}


.model-card-sentiment.negative {

    color:
        var(--sentiment-negative);

    background:
        var(--sentiment-negative-bg);
}


.model-card-prob-track {

    height:
        6px;

    background:
        rgba(255,255,255,0.06);

    border-radius:
        3px;

    overflow:
        hidden;

    margin-bottom:
        6px;
}


.model-card-prob-fill {

    height:
        100%;

    border-radius:
        3px;

    transition:
        width 0.6s cubic-bezier(.4,0,.2,1);
}


.model-card-prob-label {

    font-size:
        20px;

    font-weight:
        800;

    color:
        var(--text-primary);
}


/* =====================================================
   VERDICT
   ===================================================== */

.verdict-card {

    text-align:
        center;

    padding:
        28px 20px;

    border-radius:
        var(--border-radius);

    margin-top:
        16px;
}


.verdict-card.positive {

    background:
        var(--sentiment-positive-bg);

    border:
        1px solid rgba(34,197,94,0.25);
}


.verdict-card.negative {

    background:
        var(--sentiment-negative-bg);

    border:
        1px solid rgba(239,68,68,0.25);
}


.verdict-badge {

    font-size:
        11px;

    font-weight:
        700;

    letter-spacing:
        1.5px;

    color:
        var(--text-muted);

    margin-bottom:
        10px;
}


.verdict-main {

    font-size:
        32px;

    font-weight:
        800;

    display:
        flex;

    align-items:
        center;

    justify-content:
        center;

    gap:
        12px;

    margin-bottom:
        8px;
}


.verdict-icon {

    font-size:
        28px;
}


.verdict-label {

    color:
        var(--text-primary);
}


.verdict-emoji {

    font-size:
        32px;
}


.verdict-consensus {

    font-size:
        13px;

    color:
        var(--text-secondary);

    font-weight:
        500;
}


/* =====================================================
   INPUT ECHO
   ===================================================== */

.input-echo {

    display:
        flex;

    align-items:
        baseline;

    gap:
        10px;

    padding:
        12px 16px;

    background:
        var(--bg-input);

    border:
        1px solid var(--border-color);

    border-radius:
        var(--border-radius-sm);

    margin-bottom:
        4px;

    flex-wrap:
        wrap;
}


.input-echo-type {

    font-size:
        12px;

    font-weight:
        700;

    color:
        var(--accent);

    text-transform:
        uppercase;

    letter-spacing:
        0.5px;

    white-space:
        nowrap;
}


.input-echo-text {

    font-size:
        13px;

    color:
        var(--text-secondary);

    font-style:
        italic;

    line-height:
        1.5;

    word-break:
        break-word;
}


/* =====================================================
   EMPTY STATE
   ===================================================== */

.result-empty {

    text-align:
        center;

    padding:
        48px 20px;
}


.empty-icon {

    font-size:
        40px;

    margin-bottom:
        12px;
}


.empty-title {

    font-size:
        18px;

    font-weight:
        700;

    color:
        var(--text-primary);

    margin-bottom:
        6px;
}


.empty-sub {

    font-size:
        14px;

    color:
        var(--text-secondary);

    line-height:
        1.6;
}


/* =====================================================
   WELCOME
   ===================================================== */

.welcome-state {

    text-align:
        center;

    padding:
        40px 20px;
}


.welcome-icon {

    font-size:
        44px;

    margin-bottom:
        12px;
}


.welcome-title {

    font-size:
        20px;

    font-weight:
        700;

    color:
        var(--text-primary);

    margin-bottom:
        6px;
}


.welcome-sub {

    font-size:
        14px;

    color:
        var(--text-secondary);

    margin-bottom:
        20px;

    line-height:
        1.6;
}


.welcome-models {

    display:
        flex;

    gap:
        8px;

    justify-content:
        center;

    flex-wrap:
        wrap;
}


.welcome-model-tag {

    font-size:
        12px;

    font-weight:
        600;

    color:
        var(--text-muted);

    background:
        var(--bg-input);

    border:
        1px solid var(--border-color);

    border-radius:
        6px;

    padding:
        4px 10px;
}


/* =====================================================
   INFO
   ===================================================== */

.info-section {

    background:
        var(--bg-card);

    border:
        1px solid var(--border-color);

    border-radius:
        var(--border-radius);

    padding:
        20px 24px;

    margin-top:
        8px;
}


.info-title {

    font-size:
        13px;

    font-weight:
        700;

    color:
        var(--text-secondary);

    margin:
        0 0 10px;

    display:
        flex;

    align-items:
        center;

    gap:
        6px;
}


.info-text {

    font-size:
        13px;

    color:
        var(--text-muted);

    line-height:
        1.7;

    margin:
        0;
}


.info-steps {

    display:
        flex;

    align-items:
        center;

    gap:
        6px;

    flex-wrap:
        wrap;

    margin-top:
        8px;
}


.info-step {

    font-size:
        12px;

    font-weight:
        600;

    color:
        var(--text-secondary);

    background:
        var(--bg-input);

    border-radius:
        6px;

    padding:
        4px 10px;
}


.info-arrow {

    color:
        var(--text-muted);

    font-size:
        12px;
}


/* =====================================================
   LABELS
   ===================================================== */

.gradio-container label {

    color:
        var(--text-secondary) !important;

    font-weight:
        600 !important;

    font-size:
        13px !important;
}


/* =====================================================
   RESPONSIVE DESIGN
   ===================================================== */

@media (max-width: 700px) {

    .gradio-container {

        padding:
            12px !important;
    }


    .app-header {

        padding:
            24px 12px 20px;
    }


    .app-header-title {

        font-size:
            27px;
    }


    .app-header-sub {

        font-size:
            13px;
    }


    .card {

        padding:
            20px 16px;
    }


    .models-grid {

        grid-template-columns:
            repeat(2, 1fr);

        gap:
            10px;
    }


    .model-card {

        padding:
            15px 10px;
    }


    .verdict-main {

        font-size:
            26px;
    }


    .verdict-emoji {

        font-size:
            26px;
    }


    .info-section {

        padding:
            18px 16px;
    }
}


@media (max-width: 420px) {

    .models-grid {

        grid-template-columns:
            1fr 1fr;
    }


    .model-card-name {

        font-size:
            11px;
    }


    .model-card-prob-label {

        font-size:
            18px;
    }


    .verdict-main {

        gap:
            7px;

        font-size:
            23px;
    }
}


/* =====================================================
   SCROLLBAR
   ===================================================== */

::-webkit-scrollbar {

    width:
        6px;
}


::-webkit-scrollbar-track {

    background:
        var(--bg-primary);
}


::-webkit-scrollbar-thumb {

    background:
        var(--border-color);

    border-radius:
        3px;
}

"""


# =========================================================
# WELCOME STATE
# =========================================================

welcome_html = """

<div class="welcome-state">

    <div class="welcome-icon">
        🧠
    </div>

    <div class="welcome-title">
        Ready to Analyze
    </div>

    <div class="welcome-sub">

        Enter text above and click
        <strong>Analyze Sentiment</strong>
        to get predictions from 4 models.

    </div>

    <div class="welcome-models">

        <span class="welcome-model-tag">
            📈 Logistic Regression
        </span>

        <span class="welcome-model-tag">
            📊 Naive Bayes
        </span>

        <span class="welcome-model-tag">
            🎯 SVM
        </span>

        <span class="welcome-model-tag">
            🧠 LSTM
        </span>

    </div>

</div>

"""


# =========================================================
# GRADIO APP
# =========================================================

with gr.Blocks(
    css=custom_css,
    theme=gr.themes.Soft(
        primary_hue="indigo",
        neutral_hue="slate"
    ),
    title="AI Sentiment Analyzer"
) as app:


    # =====================================================
    # HEADER
    # =====================================================

    gr.HTML("""

    <div class="app-header">

        <h1 class="app-header-title">
            🧠 AI Sentiment Analyzer
        </h1>

        <p class="app-header-sub">

            Analyze the sentiment of movie reviews
            and tweets using an ensemble of
            Machine Learning & Deep Learning models.

        </p>

        <div class="header-badges">

            <span class="header-badge">
                📈 Logistic Regression
            </span>

            <span class="header-badge">
                📊 Naive Bayes
            </span>

            <span class="header-badge">
                🎯 SVM
            </span>

            <span class="header-badge">
                🧠 LSTM
            </span>

        </div>

    </div>

    """)


    # =====================================================
    # INPUT CARD
    # =====================================================

    with gr.Column(elem_classes="card"):

        gr.HTML("""
        <div class="card-title">
            ✍️ Input
        </div>
        """)


        input_type = gr.Radio(

            choices=[
                "🎬 Movie Review",
                "🐦 Tweet"
            ],

            value="🎬 Movie Review",

            label="Input Type",

            interactive=True
        )


        text_input = gr.Textbox(

            lines=6,

            max_lines=12,

            placeholder=
                "Type or paste your movie review or tweet here…",

            show_label=False
        )


        gr.HTML("""
        <div class="card-title"
             style="margin-top:4px;">
            ⚡ Quick Examples
        </div>
        """)


        with gr.Row():

            ex_btn_1 = gr.Button(
                "🎬 Amazing movie",
                variant="secondary",
                size="sm"
            )

            ex_btn_2 = gr.Button(
                "🎬 Bad movie",
                variant="secondary",
                size="sm"
            )

            ex_btn_3 = gr.Button(
                "🐦 Positive tweet",
                variant="secondary",
                size="sm"
            )

            ex_btn_4 = gr.Button(
                "🐦 Negative tweet",
                variant="secondary",
                size="sm"
            )


        analyze_btn = gr.Button(

            "🚀 Analyze Sentiment",

            variant="primary",

            size="lg"
        )


    # =====================================================
    # RESULTS CARD
    # =====================================================

    with gr.Column(elem_classes="card"):

        gr.HTML("""
        <div class="card-title">
            📊 Results
        </div>
        """)


        result_echo = gr.HTML(
            value=welcome_html
        )


        result_models = gr.HTML(
            value=""
        )


        result_verdict = gr.HTML(
            value=""
        )


        # Hidden outputs
        _h1 = gr.HTML(
            value="",
            visible=False
        )

        _h2 = gr.HTML(
            value="",
            visible=False
        )

        _h3 = gr.HTML(
            value="",
            visible=False
        )


    # =====================================================
    # INFORMATION SECTION
    # =====================================================

    gr.HTML("""

    <div class="info-section">

        <div class="info-title">
            ℹ️ How it works
        </div>

        <p class="info-text">

            Your text is analyzed by four independent
            models. Each model predicts
            <strong>Positive</strong> or
            <strong>Negative</strong> sentiment
            with a confidence score.

            The final verdict is decided by
            <strong>majority voting</strong> —
            whichever sentiment gets 2 or more
            votes wins.

        </p>

        <div class="info-steps">

            <span class="info-step">
                Text Preprocessing
            </span>

            <span class="info-arrow">
                →
            </span>

            <span class="info-step">
                TF-IDF + LSTM Encoding
            </span>

            <span class="info-arrow">
                →
            </span>

            <span class="info-step">
                4 Model Predictions
            </span>

            <span class="info-arrow">
                →
            </span>

            <span class="info-step">
                Majority Vote
            </span>

        </div>

    </div>

    """)


    # =====================================================
    # EXAMPLE BUTTON HANDLERS
    # =====================================================

    ex_btn_1.click(

        fn=lambda:
            fill_example(
                "🎬 Amazing movie review"
            ),

        inputs=[],

        outputs=[
            text_input,
            input_type
        ]
    )


    ex_btn_2.click(

        fn=lambda:
            fill_example(
                "🎬 Bad movie review"
            ),

        inputs=[],

        outputs=[
            text_input,
            input_type
        ]
    )


    ex_btn_3.click(

        fn=lambda:
            fill_example(
                "🐦 Positive tweet"
            ),

        inputs=[],

        outputs=[
            text_input,
            input_type
        ]
    )


    ex_btn_4.click(

        fn=lambda:
            fill_example(
                "🐦 Negative tweet"
            ),

        inputs=[],

        outputs=[
            text_input,
            input_type
        ]
    )


    # =====================================================
    # ANALYZE BUTTON
    # =====================================================

    analyze_btn.click(

        fn=predict_sentiment,

        inputs=[
            text_input,
            input_type
        ],

        outputs=[
            result_echo,
            result_models,
            result_verdict,
            _h1,
            _h2,
            _h3
        ]
    )


# =========================================================
# LAUNCH APPLICATION
# =========================================================

if __name__ == "__main__":

    print("\n========================================")
    print("   AI SENTIMENT ANALYZER")
    print("========================================")
    print("Starting Gradio application...")
    print("========================================\n")

    app.launch(
        share=True
    )