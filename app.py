import unicodedata
from pathlib import Path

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
st.caption("English • Hindi • Marathi | Live: Logistic Regression & LinearSVC | Offline Study: + BiLSTM, mBERT & MuRIL")

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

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
    },
}

PERTURBATION_HELP = {
    "spelling": "Deletes 1 grapheme from selected words with at least 5 graphemes.",
    "repetition": "Duplicates 1 grapheme in selected words with at least 2 graphemes.",
    "code_mixing": "Replaces selected lexicon words with bilingual equivalents.",
    "informal": "Replaces selected lexicon words with informal or colloquial variants.",
    "romanization": "Transliterates selected Devanagari tokens to Latin script via Unidecode (Hindi & Marathi only).",
}


@st.cache_data(show_spinner="Loading cleaned training split…")
def load_cleaned_train(language: str) -> pd.DataFrame:
    splits = load_data(DATA_DIR)[language]
    cleaned, _ = clean_splits(splits)
    return cleaned["train"]


@st.cache_resource(show_spinner="Training the selected language model…")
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
        raise ValueError(f"Unsupported live model: {model_name}")
    model.fit(X, train.label.astype(str))
    return vec, model, len(train)


def classify(vec, model, sentence: str):
    X = vec.transform([sentence])
    label = str(model.predict(X)[0])
    raw_scores = model.decision_function(X)
    classes = [str(c) for c in model.classes_]
    if getattr(raw_scores, "ndim", 1) == 2:
        score_row = raw_scores[0]
        class_margins = {cls: float(val) for cls, val in zip(classes, score_row)}
        top_margin = float(score_row.max())
    else:
        val = float(raw_scores[0])
        class_margins = {classes[0]: -val, classes[-1]: val}
        top_margin = abs(val)
    return label, top_margin, class_margins


with st.sidebar:
    st.header("Experiment settings")
    language = st.selectbox("Language", list(EXAMPLES_BY_SETTING))
    model_name = st.selectbox("Live model", ["Logistic Regression", "SVM"])
    kind = st.selectbox("Perturbation", list(PERTURBATION_HELP))
    severity = st.radio(
        "Severity",
        [1, 2, 3],
        format_func=lambda v: {1: "Mild (1)", 2: "Moderate (2)", 3: "Severe (3)"}[v],
    )
    st.caption(PERTURBATION_HELP[kind])
    st.divider()
    st.caption(
        "Model coverage: Logistic Regression & LinearSVC run live here. "
        "Converged BiLSTM, mBERT (`bert-base-multilingual-cased`), and MuRIL (`google/muril-base-cased`, Hindi & Marathi) "
        "are included in the offline benchmark tab."
    )

tab_live, tab_bench = st.tabs(["Live Single-Example Probe", "Verified Offline Results (212 Conditions)"])

with tab_live:
    st.info(
        "Single-sentence probing demonstrates model behavior on one input at a time. "
        "It is **not** a substitute for the 212-condition aggregate evaluation shown in the second tab."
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

    if language == "English" and kind == "romanization":
        st.warning("Romanization is applicable only to Hindi and Marathi. Select another perturbation for English.")
    elif not sentence.strip():
        st.warning("Enter non-empty text to run a comparison.")
    elif btn_col1.button("Compare clean and perturbed text", type="primary", width="stretch"):
        try:
            vec, model, n_train = train_language_model(language, model_name)
            clean_input = unicodedata.normalize("NFC", sentence).strip()
            changed = perturb_text(clean_input, kind, severity, language, SEED)

            original_label, original_margin, original_margins = classify(vec, model, clean_input)
            changed_label, changed_margin, changed_margins = classify(vec, model, changed)

            if changed == clean_input:
                st.warning(
                    "The selected perturbation did not modify any tokens in this input "
                    "(e.g., no matching lexicon entries, no words ≥ 5 graphemes for spelling, "
                    "or no Devanagari tokens for Romanization). Try another sentence, perturbation, or higher severity."
                )

            col_a, col_b = st.columns(2)
            with col_a:
                st.subheader("Original input")
                st.write(clean_input)
                st.metric("Predicted sentiment", original_label)
                st.caption(f"Top decision margin: {original_margin:.3f} (raw classifier score, not a probability)")
                st.caption(
                    "Per-class margins: "
                    + ", ".join(f"{cls}: {val:+.3f}" for cls, val in original_margins.items())
                )
            with col_b:
                st.subheader("Perturbed input")
                st.write(changed)
                st.metric(
                    "Predicted sentiment",
                    changed_label,
                    delta="Label changed" if changed_label != original_label else "Label unchanged",
                    delta_color="inverse" if changed_label != original_label else "off",
                )
                st.caption(f"Top decision margin: {changed_margin:.3f} (raw classifier score, not a probability)")
                st.caption(
                    "Per-class margins: "
                    + ", ".join(f"{cls}: {val:+.3f}" for cls, val in changed_margins.items())
                )

            if changed != clean_input:
                if changed_label != original_label:
                    st.error("Prediction changed under perturbation.")
                else:
                    st.success("Prediction stayed the same under perturbation.")

            st.caption(
                f"Trained on {n_train:,} cleaned {language} training examples (val/test splits excluded). "
                "Research demonstration only — not a calibrated classifier."
            )
        except FileNotFoundError as exc:
            st.error(f"Missing dataset file: {exc}")
            st.info("Verify that the `data/` directory contains all required TweetEval, HindiMD, and MahaSent-GT files.")
        except Exception as exc:
            st.error(f"Demo could not run: {exc}")
            st.info("Verify the `data/` files and install packages from `requirements.txt`.")

with tab_bench:
    st.subheader("Aggregate Comparative Results (Macro-F1)")
    st.caption(
        "Read directly from verified `outputs/*.csv` files generated across 5 executed models × 3 languages "
        "(14 clean baselines + 198 perturbed conditions = 212 total conditions; MuRIL evaluated on Hindi & Marathi)."
    )
    clean_csv = OUTPUT_DIR / "model_comparison_clean_summary.csv"
    severe_csv = OUTPUT_DIR / "model_comparison_severe_summary.csv"
    cov_csv = OUTPUT_DIR / "perturbation_coverage.csv"

    if clean_csv.exists() and severe_csv.exists() and cov_csv.exists():
        bench_lang = st.selectbox(
            "Filter benchmark tables by language",
            ["All Languages", "English", "Hindi", "Marathi"],
            index=0,
            key="bench_lang_filter",
        )
        lang_label = "All Languages" if bench_lang == "All Languages" else bench_lang

        def filter_lang(df: pd.DataFrame) -> pd.DataFrame:
            return df if bench_lang == "All Languages" else df[df["language"] == bench_lang]

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Clean Baseline Summary — {lang_label}**")
            clean_df = pd.read_csv(clean_csv)
            st.dataframe(filter_lang(clean_df), width="stretch", hide_index=True)
        with c2:
            st.markdown(f"**Perturbation Coverage (All Severities) — {lang_label}**")
            cov_df = pd.read_csv(cov_csv)
            st.dataframe(
                filter_lang(cov_df),
                width="stretch",
                hide_index=True,
            )

        st.markdown(f"**Severe (Level 3) Degradation — {lang_label}**")
        sev_df = pd.read_csv(severe_csv)
        st.dataframe(
            filter_lang(sev_df),
            width="stretch",
            hide_index=True,
        )

        ms_csv = OUTPUT_DIR / "multiseed_summary.csv"
        if ms_csv.exists():
            st.markdown(f"**5-Seed Statistical Uncertainty (Seeds 42–46, LR, SVM & BiLSTM) — {lang_label}**")
            ms_df = pd.read_csv(ms_csv)
            ms_sub = filter_lang(ms_df[(ms_df["perturbation"] == "clean") | (ms_df["severity"] == 3)])
            st.dataframe(ms_sub, width="stretch", hide_index=True)

        flip_csv = OUTPUT_DIR / "prediction_flip_rates.csv"
        if flip_csv.exists():
            st.markdown(f"**Level-3 Prediction Flip & Break Rates — {lang_label}**")
            fl_df = pd.read_csv(flip_csv)
            st.dataframe(
                filter_lang(fl_df[fl_df["severity"] == 3]),
                width="stretch",
                hide_index=True,
            )

        pc_csv = OUTPUT_DIR / "per_class_f1_summary.csv"
        if pc_csv.exists():
            st.markdown(f"**Per-Class F1 & Predicted Share (Clean vs. Level 3) — {lang_label}**")
            pc_df = pd.read_csv(pc_csv)
            pc_sub = filter_lang(pc_df[(pc_df["perturbation"] == "clean") | (pc_df["severity"] == 3)])
            st.dataframe(pc_sub, width="stretch", hide_index=True)

        hb_csv = OUTPUT_DIR / "hindi_script_breakdown.csv"
        if hb_csv.exists() and bench_lang in ("All Languages", "Hindi"):
            st.markdown("**Hindi Test Script-Composition Breakdown (Devanagari-Only vs. Naturally Mixed Latin)**")
            hb_df = pd.read_csv(hb_csv)
            st.dataframe(hb_df, width="stretch", hide_index=True)

        chart_paths = [
            OUTPUT_DIR / "comparison_clean_macro_f1.png",
            OUTPUT_DIR / "comparison_romanization_drop.png",
            OUTPUT_DIR / "comparison_other_perturbations.png",
            OUTPUT_DIR / "comparison_multiseed_ci.png",
            OUTPUT_DIR / "comparison_romanization_collapse.png",
            OUTPUT_DIR / "comparison_flip_rates.png",
        ]
        existing_charts = [p for p in chart_paths if p.exists()]
        if existing_charts:
            st.divider()
            st.markdown("**Cross-Language Experiment Visualizations (All Languages)**")
            st.caption("These pre-rendered summary figures compare all evaluated languages and models together.")
            cols = st.columns(2)
            for idx, img_path in enumerate(existing_charts):
                cols[idx % 2].image(str(img_path), width="stretch")
    else:
        st.warning("Verified summary CSVs were not found in `outputs/`. Run the experiment scripts first.")

with st.expander("Method and limitations"):
    st.markdown(
        """
        - **Executed models:** One-vs-Rest Logistic Regression (`liblinear`, balanced) and class-balanced `LinearSVC` with character TF-IDF (2–4 character n-grams, max 3,000 features, sublinear TF), plus a scratch-trained word-level BiLSTM (`pack_padded_sequence` + validation early stopping), full-split `mBERT` (`bert-base-multilingual-cased`), and full-split `MuRIL` (`google/muril-base-cased` on Hindi & Marathi) in offline scripts.
        - **Transformer execution:** `mBERT` (English, Hindi, Marathi) and `MuRIL` (Hindi, Marathi) were fine-tuned for 2 epochs (`batch_size=32`, `max_length=128`, `lr=2e-5`, validation Macro-F1 checkpointing) on an NVIDIA RTX 3060 GPU.
        - **Multi-seed uncertainty:** 5-seed (42–46) 95% CI and paired t-tests cover Logistic Regression, LinearSVC, and BiLSTM; mBERT and MuRIL use seed 42.
        - **Perturbations:** Synthetic grapheme deletion (`spelling`), grapheme duplication (`repetition`), lexical `code_mixing`, `informal` substitutions, and `romanization` (Unidecode proxy for Hindi and Marathi only).
        - **Romanization limitation:** Unidecode is an automatic transliteration proxy, not native-speaker-validated Romanization.
        - **Severity levels:** Level 0 is clean; 1 mild, 2 moderate, 3 severe.
        - **Decision margins:** The displayed margins are raw classifier decision-function scores, **not** probabilities or calibrated confidence values.
        - **Dataset comparability:** TweetEval (English), HindiMD (Hindi), and MahaSent-GT (Marathi) differ in source, domain, size, and annotation; cross-language clean scores must not be ranked as language difficulty.
        """
    )
