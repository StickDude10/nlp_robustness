import json
import unicodedata
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from run_classical_comparison import perturb_text
from run_demo import SEED, clean_splits, load_data

st.set_page_config(
    page_title="Multilingual NLP Robustness Demo",
    page_icon="🧪",
    layout="wide",
)
st.title("Multilingual Sentiment Robustness Demo")
st.caption(
    "English • Hindi • Marathi | Live Probe: Classical (+ saved mBERT/MuRIL checkpoints when present) | "
    "Offline Benchmark: 5 Models × 3 Languages × 5 Perturbations (212 Conditions)"
)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_ORDER = ["logreg", "svm", "bilstm", "mbert", "muril"]
MODEL_LABELS = {
    "logreg": "Logistic Regression",
    "svm": "LinearSVC (SVM)",
    "bilstm": "BiLSTM (Converged)",
    "mbert": "mBERT (bert-base-multilingual-cased)",
    "muril": "MuRIL (google/muril-base-cased)",
}
MODEL_SHORT = {
    "logreg": "LogReg",
    "svm": "LinearSVC",
    "bilstm": "BiLSTM",
    "mbert": "mBERT",
    "muril": "MuRIL",
}
MODEL_COLORS = {
    "LogReg": "#2b6cb0",
    "LinearSVC": "#dd6b20",
    "BiLSTM": "#2f855a",
    "mBERT": "#c53030",
    "MuRIL": "#6b46c1",
}
PERT_LABELS = {
    "spelling": "Spelling Deletion",
    "repetition": "Character Repetition",
    "code_mixing": "Code-Mixing",
    "informal": "Informal Shorthand",
    "romanization": "Romanization (Unidecode)",
    "romanization_phonetic": "Phonetic Romanization (Schwa-Aware + Emojis)",
}

EXAMPLES_BY_SETTING = {
    "English": {
        "spelling": [
            "I really enjoyed this wonderful movie because the characters were brilliant and heartwarming.",
            "The government announced terrible budget cuts that disappointed hardworking people everywhere.",
            "Customer service responded quickly and resolved my complicated delivery problem without trouble.",
        ],
        "repetition": [
            "I really love this wonderful movie, the story was great and super exciting!",
            "This terrible product broke immediately and left everyone feeling angry and disappointed.",
            "Thank you for the amazing presentation today, your teamwork made everything possible.",
        ],
        "code_mixing": [
            "People say the government work is very good and the country is happy.",
            "I love good movies and hate terrible stories because happy endings are very great.",
            "The new work policy is bad and very sad for people across the country.",
        ],
        "informal": [
            "Thanks because you really helped your people before tonight with this great message.",
            "Please check your message tonight because people really love your great work!",
            "You always send your message before tonight, thanks because you are really great.",
        ],
        "romanization": [
            "Romanization is applicable only to Hindi and Marathi. Select another perturbation for English.",
        ],
        "romanization_phonetic": [
            "Romanization is applicable only to Hindi and Marathi. Select another perturbation for English.",
        ],
    },
    "Hindi": {
        "spelling": [
            "यह प्रेरणादायक फिल्म अत्यंत सकारात्मक और सराहनीय थी, दर्शकों को कहानी बेहद पसंद आई।",
            "सरकार की संवेदनशील योजनाओं और जिम्मेदारियों से मेहनती नागरिकों को वास्तविक लाभ मिला है।",
            "आज का सांस्कृतिक कार्यक्रम बहुत ही प्रभावशाली, मनोरंजक और अविस्मरणीय अनुभव रहा।",
        ],
        "repetition": [
            "यह फिल्म बहुत अच्छी थी और मुझे बहुत पसंद आई, सब कुछ शानदार था।",
            "इतनी भयानक सेवा देखकर मन बहुत दुखी हुआ और पूरा दिन खराब हो गया।",
            "सभी लोगों ने मिलकर देश के लिए बहुत अच्छा और सराहनीय काम किया है।",
        ],
        "code_mixing": [
            "लोग कहते हैं कि सरकार का काम बहुत अच्छा है और देश खुश है।",
            "मुझे अच्छी फिल्में पसंद हैं और बुरे और भयानक नाटकों से नफरत है।",
            "यह निर्णय बहुत बुरा है और इससे देश के लोग बहुत दुखी हैं।",
        ],
        "informal": [
            "वह बहुत अच्छा काम करता है और लोगों के लिए हमेशा तैयार रहता है।",
            "सरकार क्यों नहीं समझती कि लोग बहुत मेहनत करते हैं और मदद के लिए पूछ रहे हैं।",
            "मैंने यह काम देश के लोगों के लिए किया है और यह बहुत जरूरी है।",
        ],
        "romanization": [
            "यह फिल्म बहुत अच्छी थी और मुझे इसकी कहानी बहुत पसंद आई।",
            "देश के लोगों ने मिलकर सरकार के काम की जमकर सराहना की है।",
            "लगातार खराब मौसम और देरी के कारण सभी यात्री बहुत परेशान और दुखी थे।",
        ],
        "romanization_phonetic": [
            "संभव है कि यह फिल्म बहुत अच्छा काम करे और दर्शकों को पसंद आए 😀",
            "सरकार की योजनाओं से लोगों को वास्तविक लाभ मिला है 👍",
            "खराब मौसम और देरी के कारण सभी यात्री बहुत परेशान और दुखी थे 😞",
        ],
    },
    "Marathi": {
        "spelling": [
            "हा मराठी चित्रपट अत्यंत सकारात्मक आणि अविस्मरणीय होता, प्रेक्षकांना कथा खूप आवडली.",
            "सरकारच्या संवेदनशील निर्णयांमुळे राज्यातील सर्वसामान्य नागरिकांमध्ये मोठी नाराजी पसरली आहे.",
            "आजचा सांस्कृतिक कार्यक्रम अतिशय प्रभावशाली, मनोरंजक आणि प्रेरणादायी ठरला.",
        ],
        "repetition": [
            "हा चित्रपट खूप छान होता आणि मला खूप आवडला, अभिनय मस्त होता.",
            "अत्यंत वाईट सेवा आणि उशीर यामुळे प्रवासी खूप वैतागले आणि दुःखी झाले.",
            "सर्व लोकांनी एकत्र येऊन देशासाठी खूप चांगले काम केले आहे.",
        ],
        "code_mixing": [
            "सरकार आणि लोक एकत्र काम करत आहेत पण हा निर्णय खूप चांगला आहे.",
            "हा चित्रपट खूप मस्त आहे आणि मला खूप आवडते पण शेवट थोडा वाईट आहे.",
            "तुम्ही खूप चांगले काम केले आहे म्हणून सर्वांना खूप आनंद झाला आहे.",
        ],
        "informal": [
            "मी खूप काम करतो आणि लोक मदत करतात पण सरकार काही करत नाही.",
            "तुम्ही आता काय करत आहात आणि ते खूप चांगले काम आहे का?",
            "मला हे गाणे खूप आवडते पण ते जुने होते आणि आता नाहीये.",
        ],
        "romanization": [
            "हा चित्रपट खूप छान होता आणि मला खूप आवडला.",
            "देशातील सर्व लोकांना या चांगल्या कामाबद्दल हार्दिक शुभेच्छा आणि खूप प्रेम.",
            "वेळेवर मदत न मिळाल्यामुळे सामान्य नागरिक खूप दुःखी आणि नाराज आहेत.",
        ],
        "romanization_phonetic": [
            "तुम्ही खूप छान काम केले आहे आणि मला हे खूप आवडले 👍",
            "देशातील सर्व लोकांना या चांगल्या कामाबद्दल हार्दिक शुभेच्छा 😀",
            "वेळेवर मदत न मिळाल्यामुळे सामान्य नागरिक खूप दुःखी आणि नाराज आहेत 😞",
        ],
    },
}

PERTURBATION_HELP = {
    "spelling": "Deletes 1 grapheme from selected words with at least 5 graphemes (20% / 45% / 75%).",
    "repetition": "Duplicates 1 grapheme in selected words with at least 2 graphemes (20% / 45% / 75%).",
    "code_mixing": "Replaces selected lexicon words with bilingual equivalents (25% / 60% / 100%).",
    "informal": "Replaces selected lexicon words with informal or colloquial variants (25% / 60% / 100%).",
    "romanization": "Transliterates selected Devanagari tokens via Unidecode (Hindi & Marathi only; strips emojis).",
    "romanization_phonetic": "Schwa-aware phonetic Romanization preserving emojis, punctuation, and anusvara (Hindi & Marathi only).",
}

CHART_INFO = [
    (
        "comparison_clean_macro_f1.png",
        "Clean-Test Macro-F1 Across Models & Languages",
        "Transformers lead clean performance on all three datasets (mBERT 0.657 English; MuRIL 0.729 Hindi, 0.748 Marathi).",
    ),
    (
        "comparison_unidecode_vs_phonetic.png",
        "Unidecode Artifacts vs. Phonetic Schwa-Aware Romanization (Level 3)",
        "Fixing Unidecode artifacts and preserving emojis recovers MuRIL by +0.302 on Hindi (0.290 → 0.591) and +0.108 on Marathi (0.523 → 0.631).",
    ),
    (
        "comparison_romanization_drop.png",
        "Severe (Level-3) Romanization Drop on Hindi & Marathi",
        "Unidecode Romanization causes sharp Macro-F1 losses across all five architectures, including mBERT and MuRIL.",
    ),
    (
        "comparison_other_perturbations.png",
        "Level-3 Degradation Across Non-Script Perturbations",
        "Word-level BiLSTM drops sharply under character repetition across all languages, while MuRIL absorbs Marathi code-mixing.",
    ),
    (
        "comparison_multiseed_ci.png",
        "5-Seed (42–46) Mean & 95% Confidence Intervals",
        "Confirms statistically significant drops for LR, SVM, and BiLSTM on English edits and BiLSTM on Hindi/Marathi.",
    ),
    (
        "comparison_romanization_collapse.png",
        "Predicted Class Collapse Under Severe Romanization",
        "Hindi Romanization pushes LR (99.2%), mBERT (90.3%), and MuRIL (89.9%) to neutral, while BiLSTM collapses to negative (97.7%).",
    ),
    (
        "comparison_flip_rates.png",
        "Clean-Correct to Perturbed-Wrong Break Rate (Level 3)",
        "Shows the percentage of cleanly correct predictions broken under Level-3 perturbations across models.",
    ),
    (
        "comparison_lexicon_expansion.png",
        "Limitation #5 Ablation: Original vs. Frequency-Expanded Lexicons",
        "Raising English informal coverage from 19.7% to 81.1% reveals 2.4x–3.7x larger drops across LR, SVM, and mBERT.",
    ),
    (
        "comparison_word_vs_charword_bilstm.png",
        "Limitation #2 Ablation: Word BiLSTM vs. Char-CNN + Word BiLSTM",
        "Subword Char-CNN boosts Hindi clean Macro-F1 (+0.042) and Hindi repetition resilience (+0.271), while Marathi shows train-size trade-offs.",
    ),
    (
        "comparison_human_eval.png",
        "Blinded Human Evaluation (n = 90: English, Hindi, Marathi)",
        "90% of perturbed tweets score >= 4/5 on semantic preservation (4.29/5 mean), while blinded sentiment agreement jumps from 41.7% (Unidecode) to 87.5% (Phonetic Romanization).",
    ),
    (
        "comparison_transformer_multiseed_ci.png",
        "Transformer 3-Seed (42–44) Mean & 95% CIs (mBERT & MuRIL)",
        "Confirms consistent mBERT English drops (p <= 0.0005), MuRIL Marathi code-mixing invariance (p = 0.527), and MuRIL Hindi Phonetic recovery (0.623 vs. 0.260 mBERT).",
    ),
]


@st.cache_data(show_spinner="Loading cleaned training split…")
def load_cleaned_train(language: str) -> pd.DataFrame:
    splits = load_data(DATA_DIR)[language]
    cleaned, _ = clean_splits(splits)
    return cleaned["train"]


@st.cache_resource(show_spinner="Training the selected classical model…")
def train_language_model(language: str, model_name: str):
    train = load_cleaned_train(language)
    vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        max_features=3000,
        sublinear_tf=True,
    )
    X = vec.fit_transform(train.text.astype(str))
    if model_name == "Logistic Regression":
        model = OneVsRestClassifier(
            LogisticRegression(
                max_iter=300,
                class_weight="balanced",
                solver="liblinear",
                random_state=SEED,
            )
        )
    elif model_name == "SVM":
        model = LinearSVC(class_weight="balanced", random_state=SEED)
    else:
        raise ValueError(f"Unsupported classical model: {model_name}")
    model.fit(X, train.label.astype(str))
    return vec, model, len(train)


def get_checkpoint_path(language: str, tag: str) -> Path:
    folder = "transformer" if tag == "mbert" else "muril"
    return OUTPUT_DIR / folder / f"{tag}_{language.lower()}_checkpoint"


@st.cache_resource(show_spinner="Loading saved transformer checkpoint…")
def load_transformer_checkpoint(ckpt_path_str: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path_str)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_path_str).to(device)
    model.eval()
    return tokenizer, model, device


def classify_classical(vec, model, sentence: str):
    X = vec.transform([sentence])
    label = str(model.predict(X)[0])
    raw_scores = model.decision_function(X)
    classes = [str(c) for c in model.classes_]
    if getattr(raw_scores, "ndim", 1) == 2:
        score_row = raw_scores[0]
        class_scores = {cls: float(val) for cls, val in zip(classes, score_row)}
        top_score = float(score_row.max())
    else:
        val = float(raw_scores[0])
        class_scores = {classes[0]: -val, classes[-1]: val}
        top_score = abs(val)
    return label, top_score, class_scores, "raw classifier decision margin (not a probability)"


def classify_transformer(ckpt_path: Path, sentence: str):
    import torch

    tokenizer, model, device = load_transformer_checkpoint(str(ckpt_path))
    enc = tokenizer([sentence], truncation=True, max_length=128, return_tensors="pt")
    with torch.inference_mode():
        logits = model(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
        ).logits[0]
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
    id2label = model.config.id2label
    class_probs = {str(id2label[i]): float(probs[i]) for i in range(len(probs))}
    best_idx = int(probs.argmax())
    return str(id2label[best_idx]), float(probs[best_idx]), class_probs, "softmax class probability (uncalibrated)"


@st.cache_data(show_spinner=False)
def load_offline_artifacts():
    artifacts = {}
    files = {
        "results": "model_comparison_results.csv",
        "clean": "model_comparison_clean_summary.csv",
        "severe": "model_comparison_severe_summary.csv",
        "coverage": "perturbation_coverage.csv",
        "multiseed": "multiseed_summary.csv",
        "flips": "prediction_flip_rates.csv",
        "per_class": "per_class_f1_summary.csv",
        "hindi_script": "hindi_script_breakdown.csv",
        "qualitative": "qualitative_error_examples.csv",
        "phonetic_cmp": "phonetic_romanization_comparison.csv",
        "phonetic_collapse": "phonetic_romanization_collapse.csv",
        "phonetic_ms": "phonetic_romanization_multiseed.csv",
        "lexicon_exp": "lexicon_expansion_comparison.csv",
        "charword": "char_word_bilstm_comparison.csv",
        "human_lang": "human_eval_by_language.csv",
        "human_pert": "human_eval_by_perturbation.csv",
        "tr_ms": "transformer_multiseed_summary.csv",
    }
    for key, fname in files.items():
        path = OUTPUT_DIR / fname
        if path.exists():
            artifacts[key] = pd.read_csv(path)
    meta_path = OUTPUT_DIR / "comparative_experiment_metadata.json"
    if meta_path.exists():
        artifacts["meta"] = json.loads(meta_path.read_text(encoding="utf-8"))
    return artifacts


def format_df(df: pd.DataFrame, decimals: int = 3) -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include="float").columns:
        if "pct" in col or "percent" in col:
            out[col] = out[col].round(1)
        elif "pvalue" in col:
            out[col] = out[col].map(lambda v: "" if pd.isna(v) else f"{v:.2e}" if v < 1e-3 else f"{v:.4f}")
        else:
            out[col] = out[col].round(decimals)
    return out


def make_live_score_chart(score_cmp: pd.DataFrame) -> alt.Chart:
    melted = score_cmp.melt(
        id_vars=["Class"],
        value_vars=["Clean Score", "Perturbed Score"],
        var_name="Condition",
        value_name="Score",
    )
    return (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Class:N", title="Sentiment Class", axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Condition:N"),
            y=alt.Y("Score:Q", title="Model Score / Probability"),
            color=alt.Color(
                "Condition:N",
                scale=alt.Scale(
                    domain=["Clean Score", "Perturbed Score"],
                    range=["#2b6cb0", "#dd6b20"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Class:N", "Condition:N", alt.Tooltip("Score:Q", format=".4f")],
        )
        .properties(height=230)
    )


def make_severity_progression_chart(
    results_df: pd.DataFrame, pert_name: str, bench_lang: str, active_models: list[str]
) -> alt.Chart | None:
    clean_rows = results_df[results_df["perturbation"] == "clean"].copy()
    clean_rows["severity"] = 0
    pert_rows = results_df[results_df["perturbation"] == pert_name].copy()
    if pert_rows.empty:
        return None
    # Restrict clean baselines to languages where the perturbation exists (e.g., Hindi/Marathi for romanization)
    valid_langs = pert_rows["language"].unique().tolist()
    clean_rows = clean_rows[clean_rows["language"].isin(valid_langs)]
    combined = pd.concat([clean_rows, pert_rows], ignore_index=True)
    if bench_lang != "All Languages":
        combined = combined[combined["language"] == bench_lang]
    combined = combined[combined["model"].isin(active_models)]
    if combined.empty:
        return None

    combined["Model"] = combined["model"].map(MODEL_SHORT)
    domain_models = [MODEL_SHORT[m] for m in MODEL_ORDER if m in active_models]
    range_colors = [MODEL_COLORS[name] for name in domain_models]

    base = (
        alt.Chart(combined)
        .mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2.5)
        .encode(
            x=alt.X(
                "severity:O",
                title="Severity Level (0 = Clean)",
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y("macro_f1:Q", title="Macro-F1", scale=alt.Scale(domain=[0, 0.85])),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(domain=domain_models, range=range_colors),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                "language:N",
                "Model:N",
                alt.Tooltip("severity:Q", title="Level"),
                alt.Tooltip("macro_f1:Q", title="Macro-F1", format=".3f"),
                alt.Tooltip("accuracy:Q", title="Accuracy", format=".3f"),
            ],
        )
    )
    if bench_lang == "All Languages" and combined["language"].nunique() > 1:
        return base.properties(width=250, height=280).facet(
            column=alt.Column("language:N", title=None, sort=["English", "Hindi", "Marathi"])
        )
    return base.properties(height=310)


def make_level3_impact_chart(
    sev_df: pd.DataFrame,
    flips_df: pd.DataFrame,
    metric_choice: str,
    bench_lang: str,
    active_models: list[str],
) -> alt.Chart | None:
    if metric_choice == "Clean-Correct Broken (%)":
        src = flips_df[flips_df["severity"] == 3].copy()
        y_col = "clean_correct_broken_percent"
        y_title = "Clean-Correct Broken (%)"
        fmt = ".1f"
    else:
        src = sev_df.copy()
        y_col = "absolute_macro_f1_drop"
        y_title = "Macro-F1 Drop (Clean - L3)"
        fmt = ".3f"

    if bench_lang != "All Languages":
        src = src[src["language"] == bench_lang]
    src = src[src["model"].isin(active_models)].copy()
    if src.empty:
        return None

    src["Model"] = src["model"].map(MODEL_SHORT)
    src["Perturbation"] = src["perturbation"].map(
        {
            "spelling": "Spelling",
            "repetition": "Repetition",
            "code_mixing": "Code-Mix",
            "informal": "Informal",
            "romanization": "Romanization",
        }
    )
    domain_models = [MODEL_SHORT[m] for m in MODEL_ORDER if m in active_models]
    range_colors = [MODEL_COLORS[name] for name in domain_models]

    base = (
        alt.Chart(src)
        .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X(
                "Perturbation:N",
                title=None,
                sort=["Spelling", "Repetition", "Code-Mix", "Informal", "Romanization"],
                axis=alt.Axis(labelAngle=-18),
            ),
            xOffset=alt.XOffset("Model:N", sort=domain_models),
            y=alt.Y(f"{y_col}:Q", title=y_title),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(domain=domain_models, range=range_colors),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                "language:N",
                "Perturbation:N",
                "Model:N",
                alt.Tooltip(f"{y_col}:Q", title=y_title, format=fmt),
            ],
        )
    )
    if bench_lang == "All Languages" and src["language"].nunique() > 1:
        return base.properties(width=250, height=280).facet(
            column=alt.Column("language:N", title=None, sort=["English", "Hindi", "Marathi"])
        )
    return base.properties(height=310)


def make_class_collapse_chart(
    pc_df: pd.DataFrame, lang: str, pert_name: str, active_models: list[str]
) -> alt.Chart | None:
    sub = pc_df[
        (pc_df["language"] == lang)
        & (pc_df["model"].isin(active_models))
        & ((pc_df["perturbation"] == "clean") | ((pc_df["perturbation"] == pert_name) & (pc_df["severity"] == 3)))
    ].copy()
    if sub.empty:
        return None
    sub["Condition"] = sub["perturbation"].map(lambda p: "Clean" if p == "clean" else "Level 3")
    sub["Model"] = sub["model"].map(MODEL_SHORT)
    melted = sub.melt(
        id_vars=["Model", "Condition", "model"],
        value_vars=["pred_pct_negative", "pred_pct_neutral", "pred_pct_positive"],
        var_name="Class",
        value_name="SharePct",
    )
    melted["Class"] = melted["Class"].map(
        {
            "pred_pct_negative": "negative",
            "pred_pct_neutral": "neutral",
            "pred_pct_positive": "positive",
        }
    )
    model_order_short = [MODEL_SHORT[m] for m in MODEL_ORDER if m in melted["model"].unique()]
    return (
        alt.Chart(melted)
        .mark_bar()
        .encode(
            x=alt.X("Condition:N", title=None, sort=["Clean", "Level 3"], axis=alt.Axis(labelAngle=0)),
            y=alt.Y("SharePct:Q", title="Predicted Class Share (%)", stack="zero", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color(
                "Class:N",
                scale=alt.Scale(
                    domain=["negative", "neutral", "positive"],
                    range=["#c53030", "#dd6b20", "#2f855a"],
                ),
                legend=alt.Legend(orient="top", title="Predicted Class"),
            ),
            column=alt.Column("Model:N", title=None, sort=model_order_short),
            tooltip=["Model:N", "Condition:N", "Class:N", alt.Tooltip("SharePct:Q", format=".1f")],
        )
        .properties(width=125, height=270)
    )


def build_model_summary_text(model_key: str, clean_df: pd.DataFrame, sev_df: pd.DataFrame, pc_df: pd.DataFrame, fl_df: pd.DataFrame) -> str:
    c_sub = clean_df[clean_df["model"] == model_key].set_index("language")["macro_f1"].to_dict()
    s_sub = sev_df[sev_df["model"] == model_key]
    clean_str = ", ".join(f"{lang} `{c_sub[lang]:.3f}`" for lang in ["English", "Hindi", "Marathi"] if lang in c_sub)

    worst_line = ""
    if not s_sub.empty:
        worst = s_sub.sort_values("absolute_macro_f1_drop", ascending=False).iloc[0]
        worst_line = (
            f"Largest Level-3 drop: **{worst['language']} {worst['perturbation']}** "
            f"(`-{worst['absolute_macro_f1_drop']:.3f}`, `{worst['relative_drop_percent']:.1f}%` relative)."
        )

    notes = {
        "logreg": (
            "Uses character TF–IDF (2–4 n-grams, 3,000 features) with balanced One-vs-Rest weights. "
            "Subword n-grams absorb English character edits better than word-level models, "
            "but full Devanagari-to-Latin script switching invalidates learned n-grams and triggers "
            "severe neutral-class collapse on Hindi (`99.2%` neutral predictions)."
        ),
        "svm": (
            "Uses the same character TF–IDF features with class-balanced `LinearSVC`. "
            "Achieves strong clean Hindi (`0.681`) and Marathi (`0.675`) baselines and degrades less than LR "
            "on Hindi Romanization (`0.345` vs. `0.519` drop), while showing noticeable sensitivity to "
            "Marathi lexicon code-mixing (`0.041` drop)."
        ),
        "bilstm": (
            "Scratch-trained word-level BiLSTM (`emb_dim=64`, `hidden=64/dir`, `pack_padded_sequence`, "
            "`regex` NFC tokenizer preserving Devanagari combining marks, val Macro-F1 early stopping). "
            "Most vulnerable to character repetition across all three languages (`0.107` Eng, `0.300` Hin, "
            "`0.251` Mar) because single-character edits turn words into `<unk>`, and collapses toward "
            "`negative` (`97.7%` Hin / `96.8%` Mar) under severe Romanization."
        ),
        "mbert": (
            "`bert-base-multilingual-cased` fine-tuned for 2 epochs per language on RTX 3060 GPU. "
            "Leads clean English (`0.657`) and outperforms classical baselines on clean Hindi (`0.703`) "
            "and Marathi (`0.699`), yet still suffers neutral-class collapse under Hindi `Unidecode` "
            "Romanization (`90.3%` neutral, `0.468` drop) and fractures under English character edits."
        ),
        "muril": (
            "`google/muril-base-cased` (pretrained on 17 Indian languages with translated & transliterated text) "
            "fine-tuned on Hindi and Marathi. Achieves the highest clean scores (`0.729` Hin, `0.748` Mar), "
            "stays nearly invariant to Marathi code-mixing (`0.003` drop) and informal variants (`-0.003`), "
            "and preserves higher absolute F1 under Romanization than mBERT—though `Unidecode` artifacts "
            "still cause large drops (`0.439` Hin, `0.225` Mar) and repetition hurts (`0.063` Hin, `0.088` Mar)."
        ),
    }
    return f"**Clean Macro-F1:** {clean_str}. {worst_line}\n\n{notes.get(model_key, '')}"


with st.sidebar:
    st.header("Live Probe Settings")
    language = st.selectbox("Language", list(EXAMPLES_BY_SETTING))

    live_models = ["Logistic Regression", "SVM"]
    for tag, label in [("mbert", "mBERT (saved checkpoint)"), ("muril", "MuRIL (saved checkpoint)")]:
        if get_checkpoint_path(language, tag).exists():
            live_models.append(label)

    model_name = st.selectbox("Live model", live_models)
    kind = st.selectbox("Perturbation", list(PERTURBATION_HELP))
    severity = st.radio(
        "Severity",
        [1, 2, 3],
        format_func=lambda v: {1: "Mild (1)", 2: "Moderate (2)", 3: "Severe (3)"}[v],
    )
    st.caption(PERTURBATION_HELP[kind])
    st.divider()
    st.caption(
        "Live tab runs Logistic Regression & LinearSVC (plus saved mBERT/MuRIL checkpoints when present locally). "
        "Offline Benchmark tab presents all 212 verified conditions across 5 models and 3 languages."
    )

tab_live, tab_bench = st.tabs(
    ["Live Single-Example Probe", "Verified Offline Results (212 Conditions)"]
)

with tab_live:
    st.info(
        "Single-sentence probing demonstrates how individual inputs behave under perturbation. "
        "It is **not** a substitute for the 212-condition aggregate evaluation in the second tab."
    )
    current_examples = EXAMPLES_BY_SETTING[language][kind]
    setting_key = (language, kind, severity)
    if st.session_state.get("active_setting") != setting_key:
        st.session_state["active_setting"] = setting_key
        idx = (severity - 1) % len(current_examples)
        st.session_state["example_idx"] = idx
        st.session_state["live_sentence"] = current_examples[idx]

    def cycle_sample_text():
        examples = EXAMPLES_BY_SETTING[language][kind]
        next_idx = (st.session_state.get("example_idx", 0) + 1) % len(examples)
        st.session_state["example_idx"] = next_idx
        st.session_state["live_sentence"] = examples[next_idx]

    sentence = st.text_area(
        "Enter a sentence or social-media post (updates automatically when settings change)",
        height=110,
        key="live_sentence",
    )

    btn_col1, btn_col2 = st.columns([2, 1])
    with btn_col2:
        st.button(
            "Change sample text",
            on_click=cycle_sample_text,
            disabled=len(current_examples) <= 1,
            width="stretch",
        )

    if language == "English" and kind in ("romanization", "romanization_phonetic"):
        st.warning("Romanization is applicable only to Hindi and Marathi. Select another perturbation for English.")
    elif not sentence.strip():
        st.warning("Enter non-empty text to run a comparison.")
    elif btn_col1.button("Compare clean and perturbed text", type="primary", width="stretch"):
        try:
            clean_input = unicodedata.normalize("NFC", sentence).strip()
            changed = perturb_text(clean_input, kind, severity, language, SEED)

            if model_name.startswith("mBERT"):
                ckpt = get_checkpoint_path(language, "mbert")
                original_label, original_score, original_scores, score_desc = classify_transformer(ckpt, clean_input)
                changed_label, changed_score, changed_scores, _ = classify_transformer(ckpt, changed)
                source_note = f"Loaded fine-tuned checkpoint from `{ckpt.relative_to(BASE_DIR)}`."
            elif model_name.startswith("MuRIL"):
                ckpt = get_checkpoint_path(language, "muril")
                original_label, original_score, original_scores, score_desc = classify_transformer(ckpt, clean_input)
                changed_label, changed_score, changed_scores, _ = classify_transformer(ckpt, changed)
                source_note = f"Loaded fine-tuned checkpoint from `{ckpt.relative_to(BASE_DIR)}`."
            else:
                vec, model, n_train = train_language_model(language, model_name)
                original_label, original_score, original_scores, score_desc = classify_classical(vec, model, clean_input)
                changed_label, changed_score, changed_scores, _ = classify_classical(vec, model, changed)
                source_note = f"Trained on {n_train:,} cleaned {language} training examples (val/test splits excluded)."

            if changed == clean_input:
                st.warning(
                    "The selected perturbation did not modify any tokens in this input "
                    "(e.g., no matching lexicon entries, no words ≥ 5 graphemes for spelling, "
                    "or no Devanagari tokens for Romanization). Try another sentence, perturbation, or higher severity."
                )

            orig_words = clean_input.split()
            pert_words = changed.split()
            n_changed_tokens = sum(a != b for a, b in zip(orig_words, pert_words)) + abs(len(orig_words) - len(pert_words))

            col_a, col_b = st.columns(2)
            with col_a:
                st.subheader("Original input")
                st.info(clean_input)
                st.metric("Predicted sentiment", original_label)
                st.caption(f"Top score: `{original_score:.3f}` ({score_desc})")
            with col_b:
                st.subheader("Perturbed input")
                if changed != clean_input:
                    st.warning(changed)
                else:
                    st.info(changed)
                st.metric(
                    "Predicted sentiment",
                    changed_label,
                    delta="Label changed" if changed_label != original_label else "Label unchanged",
                    delta_color="inverse" if changed_label != original_label else "off",
                )
                st.caption(
                    f"Top score: `{changed_score:.3f}` ({score_desc}) • "
                    f"Tokens changed: `{n_changed_tokens}/{max(1, len(orig_words))}`"
                )

            score_cmp = pd.DataFrame(
                {
                    "Class": list(original_scores.keys()),
                    "Clean Score": [round(original_scores[k], 4) for k in original_scores],
                    "Perturbed Score": [round(changed_scores[k], 4) for k in original_scores],
                    "Shift (Perturbed - Clean)": [
                        round(changed_scores[k] - original_scores[k], 4) for k in original_scores
                    ],
                }
            )
            st.markdown("**Per-Class Score Comparison**")
            sc_left, sc_right = st.columns([1.05, 1])
            with sc_left:
                st.dataframe(score_cmp, width="stretch", hide_index=True)
            with sc_right:
                st.altair_chart(make_live_score_chart(score_cmp), width="stretch")

            if changed != clean_input:
                if changed_label != original_label:
                    st.error("Prediction flipped under perturbation.")
                else:
                    st.success("Prediction remained invariant under perturbation.")

            st.caption(f"{source_note} Research demonstration only — scores are uncalibrated.")
        except FileNotFoundError as exc:
            st.error(f"Missing dataset or checkpoint file: {exc}")
            st.info("Verify that `data/` contains all required TweetEval, HindiMD, and MahaSent-GT files.")
        except Exception as exc:
            st.error(f"Demo could not run: {exc}")
            st.info("Verify the `data/` files and installed dependencies.")

with tab_bench:
    artifacts = load_offline_artifacts()
    if {"clean", "severe", "coverage"}.issubset(artifacts.keys()):
        clean_df = artifacts["clean"]
        sev_df = artifacts["severe"]
        cov_df = artifacts["coverage"]
        meta = artifacts.get("meta", {})

        # Overview KPI strip
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Executed Models", f"{clean_df['model'].nunique()}")
        k2.metric("Total Conditions", f"{meta.get('total_results', 212)}")
        k3.metric("Clean / Perturbed", f"{meta.get('clean_baselines', 14)} / {meta.get('perturbed_conditions', 198)}")
        k4.metric("Evaluated Languages", f"{clean_df['language'].nunique()}")

        # Per-Model Textual Summaries
        st.subheader("Model-by-Model Findings Summary")
        pc_all = artifacts.get("per_class", pd.DataFrame())
        fl_all = artifacts.get("flips", pd.DataFrame())
        model_tabs = st.tabs([MODEL_LABELS[m] for m in MODEL_ORDER])
        for m_tab, m_key in zip(model_tabs, MODEL_ORDER):
            with m_tab:
                st.markdown(build_model_summary_text(m_key, clean_df, sev_df, pc_all, fl_all))

        st.divider()
        st.subheader("Interactive Benchmark Tables & Table Summaries")

        f_col1, f_col2 = st.columns([1, 2])
        with f_col1:
            bench_lang = st.selectbox(
                "Filter by language",
                ["All Languages", "English", "Hindi", "Marathi"],
                index=0,
                key="bench_lang_filter",
            )
        with f_col2:
            selected_models = st.multiselect(
                "Filter by model",
                options=MODEL_ORDER,
                default=MODEL_ORDER,
                format_func=lambda m: f"{m} — {MODEL_LABELS[m]}",
                key="bench_model_filter",
            )

        lang_label = bench_lang
        active_models = selected_models if selected_models else MODEL_ORDER

        def filter_df(df: pd.DataFrame) -> pd.DataFrame:
            out = df
            if "language" in out.columns and bench_lang != "All Languages":
                out = out[out["language"] == bench_lang]
            if "model" in out.columns:
                out = out[out["model"].isin(active_models)]
            return out

        # Interactive Visual Explorer
        st.markdown("**Interactive Robustness Visual Explorer**")
        vtab_prog, vtab_drop, vtab_collapse = st.tabs(
            [
                "Severity Progression (Level 0 → 3)",
                "Level-3 Impact & Break Rates",
                "Predicted Class Collapse",
            ]
        )
        with vtab_prog:
            if "results" in artifacts:
                prog_opts = (
                    ["spelling", "repetition", "code_mixing", "informal"]
                    if bench_lang == "English"
                    else ["romanization", "repetition", "spelling", "code_mixing", "informal"]
                )
                sel_pert_prog = st.selectbox(
                    "Perturbation for severity progression",
                    prog_opts,
                    format_func=lambda p: PERT_LABELS.get(p, p),
                    key="viz_prog_pert",
                )
                prog_chart = make_severity_progression_chart(
                    artifacts["results"], sel_pert_prog, bench_lang, active_models
                )
                if prog_chart is not None:
                    st.altair_chart(prog_chart, width="stretch")
                    st.caption(
                        f"Tracks Macro-F1 from Clean (`Level 0`) through mild (`1`), moderate (`2`), and severe (`3`) "
                        f"**{PERT_LABELS.get(sel_pert_prog, sel_pert_prog)}** across the active language and model filters."
                    )
        with vtab_drop:
            if not fl_all.empty:
                impact_metric = st.radio(
                    "Comparison metric",
                    ["Macro-F1 Drop (Clean - Level 3)", "Clean-Correct Broken (%)"],
                    horizontal=True,
                    key="viz_impact_metric",
                )
                impact_chart = make_level3_impact_chart(
                    sev_df, fl_all, impact_metric, bench_lang, active_models
                )
                if impact_chart is not None:
                    st.altair_chart(impact_chart, width="stretch")
                    st.caption(
                        "Side-by-side comparison of Level-3 degradation (`Macro-F1 Drop`) or the share of cleanly correct "
                        "predictions broken under Level-3 stress (`Clean-Correct Broken %`)."
                    )
        with vtab_collapse:
            if not pc_all.empty:
                c_col1, c_col2 = st.columns(2)
                with c_col1:
                    default_lang_idx = ["Hindi", "Marathi", "English"].index(bench_lang) if bench_lang in ("Hindi", "Marathi", "English") else 0
                    collapse_lang = st.selectbox(
                        "Language",
                        ["Hindi", "Marathi", "English"],
                        index=default_lang_idx,
                        key="viz_collapse_lang",
                    )
                with c_col2:
                    c_pert_opts = (
                        ["spelling", "repetition", "code_mixing", "informal"]
                        if collapse_lang == "English"
                        else ["romanization", "repetition", "spelling", "code_mixing", "informal"]
                    )
                    collapse_pert = st.selectbox(
                        "Level-3 Perturbation",
                        c_pert_opts,
                        format_func=lambda p: PERT_LABELS.get(p, p),
                        key="viz_collapse_pert",
                    )
                collapse_chart = make_class_collapse_chart(
                    pc_all, collapse_lang, collapse_pert, active_models
                )
                if collapse_chart is not None:
                    st.altair_chart(collapse_chart, width="stretch")
                    st.caption(
                        "Reveals minority/majority class collapse: stacked shares show how each model's predicted class "
                        "distribution shifts from Clean to Level 3."
                    )

        # 1. Clean Baseline & Coverage
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**1. Clean Baseline Summary — {lang_label}**")
            clean_sub = filter_df(clean_df)
            st.dataframe(format_df(clean_sub), width="stretch", hide_index=True)
            if not clean_sub.empty:
                leaders = []
                for lang, grp in clean_sub.groupby("language"):
                    best = grp.sort_values("macro_f1", ascending=False).iloc[0]
                    leaders.append(f"{lang}: `{best['model']}` (`{best['macro_f1']:.3f}`)")
                st.caption(
                    "**Summary:** Clean Macro-F1 leaders in current selection — "
                    + "; ".join(leaders)
                    + ". *Do not compare clean scores across languages because TweetEval, HindiMD, and MahaSent-GT differ in domain and annotation.*"
                )
        with c2:
            st.markdown(f"**2. Perturbation Coverage (All Severities) — {lang_label}**")
            cov_sub = cov_df if bench_lang == "All Languages" else cov_df[cov_df["language"] == bench_lang]
            st.dataframe(format_df(cov_sub), width="stretch", hide_index=True)
            st.caption(
                "**Summary:** Share of test tweets modified by each perturbation. At Level 3, Romanization modifies `99.6%` (Hindi) and `100.0%` (Marathi), "
                "repetition modifies `99.6%–100.0%`, while manual English informal (`19.7%`) and code-mixing (`41.3%`) have lower coverage—small score shifts there must not be read as harmless."
            )

        # 2. Severe Degradation
        st.markdown(f"**3. Severe (Level 3) Degradation — {lang_label}**")
        sev_sub = filter_df(sev_df)
        st.dataframe(format_df(sev_sub), width="stretch", hide_index=True)
        if not sev_sub.empty:
            top_drop = sev_sub.sort_values("absolute_macro_f1_drop", ascending=False).iloc[0]
            st.caption(
                f"**Summary:** Degradation = `clean Macro-F1 - perturbed Macro-F1` (positive = drop). "
                f"Across the current filter, the largest drop is `{top_drop['model']}` on **{top_drop['language']} {top_drop['perturbation']}** "
                f"(`{top_drop['clean_macro_f1']:.3f}` → `{top_drop['perturbed_macro_f1']:.3f}`, drop `{top_drop['absolute_macro_f1_drop']:.3f}` / `{top_drop['relative_drop_percent']:.1f}%`)."
            )

        # 3. 5-Seed Statistical Uncertainty
        if "multiseed" in artifacts:
            st.markdown(f"**4. 5-Seed Statistical Uncertainty (Seeds 42–46, LR, SVM & BiLSTM) — {lang_label}**")
            ms_df = artifacts["multiseed"]
            ms_sub = filter_df(ms_df[(ms_df["perturbation"] == "clean") | (ms_df["severity"] == 3)])
            st.dataframe(format_df(ms_sub, decimals=4), width="stretch", hide_index=True)
            st.caption(
                "**Summary:** Mean Macro-F1, 95% confidence intervals ($t_{0.975,4}=2.776$), and paired $t$-test $p$-values across seeds `42–46`. "
                "English spelling and repetition drops are statistically significant for LR, SVM, and BiLSTM (`p < 5e-4`), as are BiLSTM Hindi/Marathi spelling, repetition, and Romanization drops (`p <= 0.013`); small single-seed classical gains (e.g., Hindi LR spelling, `p = 0.366`) are noise."
            )

        # 4. Prediction Flip & Break Rates
        if "flips" in artifacts:
            st.markdown(f"**5. Level-3 Prediction Flip & Break Rates — {lang_label}**")
            fl_sub = filter_df(artifacts["flips"][artifacts["flips"]["severity"] == 3])
            st.dataframe(format_df(fl_sub), width="stretch", hide_index=True)
            st.caption(
                "**Summary:** `flip_rate_percent` measures all label changes relative to clean predictions; "
                "`clean_correct_broken_percent` measures how many cleanly correct predictions fail under Level-3 stress "
                "(reaching `44.2%–71.3%` under severe Romanization and `35.4%` for BiLSTM / `23.5%` for mBERT under English repetition)."
            )

        # 5. Per-Class F1 & Predicted Share
        if "per_class" in artifacts:
            st.markdown(f"**6. Per-Class F1 & Predicted Share (Clean vs. Level 3) — {lang_label}**")
            pc_sub = filter_df(
                artifacts["per_class"][(artifacts["per_class"]["perturbation"] == "clean") | (artifacts["per_class"]["severity"] == 3)]
            )
            st.dataframe(format_df(pc_sub), width="stretch", hide_index=True)
            st.caption(
                "**Summary:** Exposes class collapse hidden by aggregate accuracy. Under Hindi severe Romanization, LR (`99.2%`), mBERT (`90.3%`), "
                "and MuRIL (`89.9%`) collapse predictions into `neutral` (collapsing positive/negative F1), whereas word-level BiLSTM collapses into `negative` (`97.7%` Hin / `96.8%` Mar)."
            )

        # 6. Hindi Script Breakdown
        if "hindi_script" in artifacts and bench_lang in ("All Languages", "Hindi"):
            st.markdown("**7. Hindi Test Script-Composition Breakdown (Devanagari-Only vs. Naturally Mixed Latin)**")
            hb_sub = filter_df(artifacts["hindi_script"])
            st.dataframe(format_df(hb_sub), width="stretch", hide_index=True)
            st.caption(
                "**Summary:** `1,416` of `1,827` HindiMD test tweets (`77.5%`) naturally contain Latin tokens alongside Devanagari, while `411` (`22.5%`) are Devanagari-only. "
                "Every model scores higher cleanly on naturally mixed tweets (up to `0.740` MuRIL) than Devanagari-only (`0.678`), yet all collapse under synthetic full Romanization."
            )

        # 7. Qualitative Error Examples
        if "qualitative" in artifacts:
            with st.expander("8. Qualitative Failure Examples (Clean-Correct → Severe Perturbed-Wrong)"):
                ql_sub = filter_df(artifacts["qualitative"])
                st.dataframe(ql_sub, width="stretch", hide_index=True)
                st.caption(
                    "**Summary:** Concrete test tweets that each model classified correctly when clean but misclassified at Level 3, "
                    "illustrating `Unidecode` consonant-cluster strings (e.g., `sNbhv`), character-repetition OOV breaks, and Marathi negation code-mixing."
                )

        # 8. Unidecode vs. Phonetic Romanization Follow-Up (Addressing Limitation #4)
        if "phonetic_cmp" in artifacts and bench_lang in ("All Languages", "Hindi", "Marathi"):
            st.divider()
            st.markdown("**9. Unidecode vs. Phonetic Schwa-Aware Romanization (All 5 Models)**")
            ph_df = filter_df(artifacts["phonetic_cmp"])
            ph_l3 = ph_df[ph_df["severity"] == 3].copy()
            if not ph_l3.empty:
                melted_ph = ph_l3.melt(
                    id_vars=["model", "language"],
                    value_vars=["clean_macro_f1", "phonetic_macro_f1", "unidecode_macro_f1"],
                    var_name="Condition",
                    value_name="MacroF1",
                )
                melted_ph["Model"] = melted_ph["model"].map(MODEL_SHORT)
                melted_ph["Condition"] = melted_ph["Condition"].map(
                    {
                        "clean_macro_f1": "Clean Baseline",
                        "phonetic_macro_f1": "Phonetic Romanization (L3)",
                        "unidecode_macro_f1": "Unidecode Romanization (L3)",
                    }
                )
                ph_chart_base = (
                    alt.Chart(melted_ph)
                    .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
                    .encode(
                        x=alt.X(
                            "Model:N",
                            title=None,
                            sort=[MODEL_SHORT[m] for m in MODEL_ORDER if m in active_models],
                            axis=alt.Axis(labelAngle=0),
                        ),
                        xOffset=alt.XOffset(
                            "Condition:N",
                            sort=["Clean Baseline", "Phonetic Romanization (L3)", "Unidecode Romanization (L3)"],
                        ),
                        y=alt.Y("MacroF1:Q", title="Macro-F1", scale=alt.Scale(domain=[0, 0.85])),
                        color=alt.Color(
                            "Condition:N",
                            scale=alt.Scale(
                                domain=["Clean Baseline", "Phonetic Romanization (L3)", "Unidecode Romanization (L3)"],
                                range=["#4a5568", "#2f855a", "#c53030"],
                            ),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=["language:N", "Model:N", "Condition:N", alt.Tooltip("MacroF1:Q", format=".3f")],
                    )
                )
                if bench_lang == "All Languages" and melted_ph["language"].nunique() > 1:
                    ph_chart = ph_chart_base.properties(width=320, height=280).facet(
                        column=alt.Column("language:N", title=None, sort=["Hindi", "Marathi"])
                    )
                else:
                    ph_chart = ph_chart_base.properties(height=300)
                st.altair_chart(ph_chart, width="stretch")

            st.dataframe(format_df(ph_df[ph_df["severity"] == 3]), width="stretch", hide_index=True)
            st.caption(
                "**Summary:** Replaces `Unidecode` with a schwa-aware, emoji-preserving phonetic transliterator (`संभव` → `sambhav`, `सरकार` → `sarkar`). "
                "`MuRIL` recovers dramatically (`+0.302` on Hindi to `0.591`, break rate `65.9%` → `31.9%`; `+0.108` on Marathi to `0.631`), "
                "proving much of MuRIL's prior drop came from `Unidecode` consonant-cluster artifacts. Conversely, models lacking transliteration pretraining (`LR`, `SVM`, `BiLSTM`, `mBERT`) still collapse (`0.161–0.258` Hindi)."
            )

        # 9. Lexicon Expansion Follow-Up (Addressing Limitation #5)
        if "lexicon_exp" in artifacts:
            st.divider()
            st.markdown("**10. Corpus-Frequency Expanded Lexicon Ablation (`code_mixing` & `informal`, Level 3)**")
            lex_sub = filter_df(artifacts["lexicon_exp"])
            st.dataframe(format_df(lex_sub), width="stretch", hide_index=True)
            st.caption(
                "**Summary:** Expands manual lexicons using high-frequency cleaned training words (English informal `19.7%` → `81.1%` coverage; "
                "code-mixing `41.3%` → `70.6%`; Hindi `73.1%`/`95.6%` → `90.7%`/`98.4%`; Marathi `80.5%`/`77.6%` → `87.0%`/`85.3%`). "
                "Higher coverage exposes larger drops in English informal (`LR` `0.009` → `0.021`, `mBERT` `0.005` → `0.017`) and Hindi BiLSTM informal (`0.033`), "
                "while `MuRIL` remains near-invariant on Marathi code-mixing (`0.008` drop) and informal (`-0.004`)."
            )

        # 10. Subword Char-CNN + Word BiLSTM Follow-Up (Addressing Limitation #2)
        if "charword" in artifacts:
            st.divider()
            st.markdown("**11. Subword-Aware Char-CNN + Word BiLSTM vs. Word-Only BiLSTM**")
            cw_all = artifacts["charword"]
            cw_sub = cw_all if bench_lang == "All Languages" else cw_all[cw_all["language"] == bench_lang]
            cw_l3 = cw_sub[cw_sub["severity"].isin([0, 3])]
            st.dataframe(format_df(cw_l3), width="stretch", hide_index=True)
            st.caption(
                "**Summary:** Adds multi-kernel 1D Char-CNN features (`kernels 2,3,4`) to the word BiLSTM. "
                "Clean Macro-F1 improves on English (`0.574` → `0.606`) and Hindi (`0.600` → `0.642`), and Hindi repetition resilience "
                "jumps `+0.271` (`0.299` → `0.570`), yet Marathi clean/code-mixed scores drop (`0.638` → `0.603`) due to smaller clean Devanagari-only training variety."
            )

        # 11. Blinded Human Evaluation Results
        if "human_lang" in artifacts and "human_pert" in artifacts:
            st.divider()
            st.markdown("**12. Blinded Native-Speaker Human Evaluation (`n = 90` Paired Items)**")
            hl_col, hp_col = st.columns(2)
            with hl_col:
                hl_df = artifacts["human_lang"]
                if bench_lang != "All Languages":
                    hl_df = hl_df[hl_df["language"].isin([bench_lang, "All Languages"])]
                st.dataframe(format_df(hl_df), width="stretch", hide_index=True)
            with hp_col:
                st.dataframe(format_df(artifacts["human_pert"]), width="stretch", hide_index=True)
            st.caption(
                "**Summary:** Blinded scoring across `90` Level-3 items (`30` English, `30` Hindi, `30` Marathi) confirms high semantic preservation "
                "(`4.29 / 5` mean; `90.0%` $\\ge 4$) and `71.1%` blinded human–gold sentiment match (`0.711` Macro-F1, $\\kappa=0.55$). Critically, "
                "blinded human sentiment match on `Unidecode` Romanization drops to `41.7%` ($\\kappa=0.18$), whereas `Phonetic` Romanization reaches "
                "`87.5%` ($\\kappa=0.79$)—matching MuRIL's recovery (`0.290` → `0.591` Hindi)."
            )

        # 12. Transformer 3-Seed Uncertainty (Seeds 42-44, mBERT & MuRIL)
        if "tr_ms" in artifacts:
            st.divider()
            st.markdown(f"**13. Transformer 3-Seed Uncertainty (Seeds 42–44, mBERT & MuRIL) — {lang_label}**")
            tr_df = filter_df(artifacts["tr_ms"])
            tr_sub = tr_df[(tr_df["perturbation"] == "clean") | (tr_df["severity"] == 3)]
            st.dataframe(format_df(tr_sub, decimals=4), width="stretch", hide_index=True)
            st.caption(
                "**Summary:** Clean 3-seed baselines (`mBERT`: Eng `0.655`, Hin `0.701`, Mar `0.716`; `MuRIL`: Hin `0.725`, Mar `0.755`). "
                "`mBERT` English spelling (`0.050 ± 0.005`, `p = 0.0005`) and repetition (`0.071 ± 0.006`, `p = 0.0004`) drops are tightly significant, "
                "`MuRIL` Marathi `code_mixing` (`0.003 ± 0.014`, `p = 0.527`) is statistically invariant across seeds, and `MuRIL` consistently recovers under "
                "Hindi Phonetic Romanization (`0.623 ± 0.074` vs. `mBERT` `0.260 ± 0.154`)."
            )

        existing_charts = [(OUTPUT_DIR / fname, title, desc) for fname, title, desc in CHART_INFO if (OUTPUT_DIR / fname).exists()]
        if existing_charts:
            st.divider()
            st.markdown("**Cross-Language Experiment Visualizations (All Models & Languages)**")
            cols = st.columns(2)
            for idx, (img_path, chart_title, chart_desc) in enumerate(existing_charts):
                with cols[idx % 2]:
                    st.markdown(f"**{chart_title}**")
                    st.image(str(img_path), width="stretch")
                    st.caption(chart_desc)
    else:
        st.warning("Verified summary CSVs were not found in `outputs/`. Run the experiment scripts first.")

with st.expander("Methodology Notes & Scope"):
    st.markdown(
        """
        - **Executed models:** One-vs-Rest Logistic Regression (`liblinear`, balanced), class-balanced `LinearSVC`, word-level BiLSTM (`pack_padded_sequence`, `regex` NFC tokenizer, validation early stopping), `mBERT` (`bert-base-multilingual-cased`), and `MuRIL` (`google/muril-base-cased` on Hindi & Marathi).
        - **Multi-seed uncertainty:** 5-seed (`42–46`) 95% CIs and paired $t$-tests cover `logreg`, `svm`, and `bilstm`; 3-seed (`42–44`) 95% CIs cover `mbert` and `muril` across all languages (including Phonetic Romanization Level 3).
        - **Romanization ablation (`run_phonetic_romanization_comparison.py`):** While the 212-condition baseline uses `Unidecode` (which strips emojis and outputs consonant-cluster strings like `sNbhv`), our phonetic schwa-aware ablation shows `MuRIL` recovers from `0.290` to `0.591` on Hindi (`+0.302`) and `0.523` to `0.631` on Marathi (`+0.108`), whereas non-transliteration models (`LR`, `SVM`, `BiLSTM`, `mBERT`) still collapse (`0.161–0.258` Hindi).
        - **Lexicon & Subword BiLSTM ablations (`run_lexicon_expansion_comparison.py`, `run_char_word_bilstm.py`):** Corpus-frequency lexicon expansion boosts English `informal` coverage (`19.7%` → `81.1%`) and confirms `MuRIL` invariance on Marathi (`0.008` drop); `Char-CNN + Word BiLSTM` cuts Hindi character-repetition degradation by `+0.271`.
        - **Blinded human validation (`n = 90`, `analyze_human_eval.py`):** Scoring [human_eval_scored.csv](outputs/human_eval_scored.csv) yields `4.29 / 5` semantic preservation (`90.0%` $\\ge 4$), `71.1%` gold-label match (`0.711` Macro-F1, $\\kappa=0.55$), and `87.5%` agreement on Phonetic Romanization ($\\kappa=0.79$) vs. `41.7%` on Unidecode ($\\kappa=0.18$).
        - **Dataset comparability:** TweetEval (English), HindiMD (Hindi), and MahaSent-GT (Marathi) differ in domain, size, and annotation; cross-language clean scores must not be ranked.
        """
    )
