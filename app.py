import json
import logging

import altair as alt
import pandas as pd
import streamlit as st

from sentiment import ARTIFACTS, DATASET, LABELS, ROOT, load_roberta, predict_review


st.set_page_config(page_title="SentinelCX | Review sentiment", page_icon="◈", layout="wide")
st.html(ROOT / ".streamlit" / "dashboard.css")

LOGGER = logging.getLogger(__name__)
# The fourth categorical swatch tracks the text color in each Streamlit theme.
CHART_COLOR_DOMAIN = [*LABELS, "Annotation"]
ANNOTATION_COLOR = alt.Color("annotation:N", scale=alt.Scale(domain=CHART_COLOR_DOMAIN), legend=None)
METRICS = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro F1",
    "weighted_f1": "Weighted F1",
    "balanced_accuracy": "Balanced accuracy",
}
EXAMPLES = {
    "Positive": "Setup took five minutes, the battery lasts all day, and the build feels sturdy.",
    "Mixed": "The display is sharp and delivery was quick, but the battery barely lasts through lunch.",
    "Negative": "The charger stopped working after two days and the replacement never arrived.",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_label(name):
    return {"roberta": "Flipkart fine-tuned", "baseline": "CardiffNLP baseline"}.get(name, name)


def get_reports():
    paths = sorted(
        (path for path in ARTIFACTS.glob("*/metrics.json") if not path.parent.name.startswith(".")),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    reports = [read_json(path) for path in paths]
    return sorted(reports, key=lambda report: (report["mode"] != "fine-tuned", -report["training_rows"]))


@st.cache_resource(show_spinner="Loading RoBERTa…")
def get_model(checkpoint):
    tokenizer, model = load_roberta(checkpoint)
    return tokenizer, model.eval()


def show_confusion_matrix(test):
    st.subheader("Confusion matrix")
    units = st.segmented_control(
        "Confusion matrix units", ["Counts", "Row share"], default="Counts", label_visibility="collapsed",
    )
    counts = test["confusion_matrix"]
    rows = []
    for index, actual in enumerate(LABELS):
        support = sum(counts[index])
        for column, predicted in enumerate(LABELS):
            count = counts[index][column]
            share = count / support if support else 0.0
            rows.append({
                "Actual": actual, "Predicted": predicted,
                "Reviews": count, "Share": share,
                "Cell label": f"{share:.1%}" if units == "Row share" else f"{count:,}",
            })
    data = pd.DataFrame(rows)
    color_field = "Share" if units == "Row share" else "Reviews"
    maximum = 1 if units == "Row share" else max(int(data[color_field].max()), 1)
    grid = alt.Chart(data).encode(
        x=alt.X("Predicted:N", sort=list(LABELS), axis=alt.Axis(labelAngle=0, labelPadding=8),
                scale=alt.Scale(paddingInner=0.06)),
        y=alt.Y("Actual:N", sort=list(LABELS), axis=alt.Axis(labelPadding=8),
                scale=alt.Scale(paddingInner=0.06)),
        tooltip=["Actual:N", "Predicted:N", alt.Tooltip("Reviews:Q", format=","), alt.Tooltip("Share:Q", format=".1%")],
    )
    rectangles = grid.mark_rect(cornerRadius=5, color="#8b72dc").encode(
        opacity=alt.Opacity(
            f"{color_field}:Q",
            scale=alt.Scale(domain=[0, maximum], range=[0.10, 0.60]),
            legend=None,
        ),
    )
    labels = grid.transform_calculate(annotation="'Annotation'").mark_text(fontSize=14, fontWeight=600).encode(
        text="Cell label:N", color=ANNOTATION_COLOR,
    )
    st.altair_chart((rectangles + labels).properties(height=206, background="transparent"), width="stretch")


def show_per_class(test):
    st.subheader("F1 by sentiment")
    classes = test["per_class"]
    data = pd.DataFrame([
        {"Sentiment": label, "F1": scores["f1"], "Precision": scores["precision"],
         "Recall": scores["recall"], "Reviews": scores["support"]}
        for label, scores in classes.items()
    ])
    bars = alt.Chart(data).encode(
        y=alt.Y("Sentiment:N", sort=list(LABELS), axis=alt.Axis(title=None)),
        x=alt.X("F1:Q", scale=alt.Scale(domain=[0, 1.08]), axis=alt.Axis(title=None, format=".0%", values=[0, 0.25, 0.5, 0.75, 1])),
        tooltip=[
            "Sentiment:N", alt.Tooltip("F1:Q", format=".1%"), alt.Tooltip("Precision:Q", format=".1%"),
            alt.Tooltip("Recall:Q", format=".1%"), alt.Tooltip("Reviews:Q", format=","),
        ],
    )
    chart = bars.mark_bar(size=21, cornerRadiusEnd=5).encode(
        color=alt.Color("Sentiment:N", scale=alt.Scale(domain=CHART_COLOR_DOMAIN), legend=None),
    )
    value_labels = bars.transform_calculate(annotation="'Annotation'").mark_text(
        align="left", dx=6, fontSize=13, fontWeight=600,
    ).encode(
        text=alt.Text("F1:Q", format=".1%"), color=ANNOTATION_COLOR,
    )
    st.altair_chart((chart + value_labels).properties(height=211, background="transparent"), width="stretch")
    weakest = min(classes, key=lambda label: classes[label]["recall"])
    recall = classes[weakest]["recall"]
    st.caption(f"{weakest} had the lowest recall at {recall:.1%}.")


def show_class_table(test):
    rows = [
        {"Sentiment": label, "Precision": f"{scores['precision']:.1%}", "Recall": f"{scores['recall']:.1%}",
         "F1": f"{scores['f1']:.1%}", "Specificity": f"{scores['specificity']:.1%}", "Reviews": scores["support"],
         "TP": scores["tp"], "FP": scores["fp"], "FN": scores["fn"], "TN": scores["tn"]}
        for label, scores in test["per_class"].items()
    ]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("TP and TN count matches for the selected class and matches outside that class, respectively.")


def show_evaluation(report, comparable):
    test = report["test"]
    baseline = next(
        (item["test"] for item in comparable if item["mode"] == "pretrained"), None,
    )
    st.subheader("Held-out performance")
    st.caption("Actual sentiment labels are derived from customer star ratings.")
    columns = st.columns(4)
    for column, (key, title) in zip(columns, METRICS.items()):
        delta = None
        if baseline and report["mode"] == "fine-tuned":
            change = (test[key] - baseline[key]) * 100
            delta = f"{change:+.2f} pp vs. baseline"
        column.metric(title, f"{test[key]:.2%}", delta=delta, border=True)

    matrix_column, class_column = st.columns([1.1, 1])
    with matrix_column, st.container(border=True, key="matrix"):
        show_confusion_matrix(test)
    with class_column, st.container(border=True, key="f1"):
        show_per_class(test)

    with st.expander("Per-class precision, recall and counts"):
        show_class_table(test)

    with st.container(border=True, key="comparison"):
        st.subheader("Benchmark comparison")
        majority = report["majority_baseline"]
        runs = [(f"Always predict {majority['label'].lower()}", majority)]
        runs.extend((run_label(item["run"]), item["test"]) for item in comparable)
        st.dataframe([
            {"Benchmark": name, **{title: f"{scores[key]:.2%}" for key, title in METRICS.items()}}
            for name, scores in runs
        ], hide_index=True, width="stretch")


def show_prediction(reports):
    st.subheader("Review analysis")
    checkpoints = {
        report["run"]: ARTIFACTS / report["run"] / "model"
        for report in reports if report["mode"] == "fine-tuned"
        and (ARTIFACTS / report["run"] / "model" / "config.json").is_file()
    }
    checkpoints["baseline"] = None
    model_name = st.selectbox("Inference model", list(checkpoints), format_func=run_label, key="inference_model")
    editor, result_panel = st.columns([1.2, 1])

    with editor, st.container(border=True, key="review-editor"):
        for (name, sample), column in zip(EXAMPLES.items(), st.columns(3)):
            if column.button(f"{name} example", width="stretch"):
                st.session_state.review_text = sample
        with st.form("review", border=False):
            review = st.text_area(
                "Customer review", placeholder="Paste a review or load an example above.",
                key="review_text", height=164, max_chars=8_000,
            )
            submitted = st.form_submit_button("Analyze sentiment", type="primary", width="stretch")
        if submitted:
            st.session_state.pop("review_result", None)
            if not review.strip():
                st.warning("Enter a customer review to analyze.")
            else:
                try:
                    scores = predict_review(review, *get_model(checkpoints[model_name]))
                except (OSError, ValueError, RuntimeError):
                    LOGGER.exception("Review inference failed for model %s", model_name)
                    st.error("The review could not be analyzed. Check the text or try again in a moment.")
                else:
                    st.session_state.review_result = (model_name, review, scores)

    with result_panel, st.container(border=True, key="review-result"):
        st.subheader("Prediction")
        result = st.session_state.get("review_result")
        if not result or result[:2] != (model_name, review):
            st.caption("Analyze a review to see its sentiment and class probabilities.")
            return
        _, _, scores = result
        label = max(scores, key=scores.get)
        sentiment, probability = st.columns(2)
        sentiment.metric("Sentiment", label)
        probability.metric("Top probability", f"{scores[label]:.1%}")
        for name in LABELS:
            st.progress(scores[name], text=f"{name} · {scores[name]:.1%}")
        st.caption(f"Inference model · {run_label(model_name)}")


def show_dataset():
    manifest_path = DATASET.with_suffix(".json")
    if not manifest_path.is_file():
        st.info("Generate the curated dataset with python prepare_data.py.")
        return

    manifest = read_json(manifest_path)
    st.subheader("Flipkart review dataset")
    st.caption("Products belong to a single split. Ratings of 1–2 map to negative, 3 to neutral, and 4–5 to positive.")
    tiles = st.columns(3)
    tiles[0].metric("Curated reviews", f"{manifest['rows']:,}", border=True)
    tiles[1].metric("Products", f"{sum(split['products'] for split in manifest['splits'].values()):,}", border=True)
    tiles[2].metric("Held out for test", f"{manifest['splits']['test']['rows']:,}", border=True)
    splits = {"train": "Train", "validation": "Validation", "test": "Test"}
    rows = pd.DataFrame([
        {"Split": splits[name], "Products": summary["products"], "Total": summary["rows"], **summary["labels"]}
        for name, summary in manifest["splits"].items()
    ])
    with st.container(border=True, key="data-splits"):
        st.subheader("Sentiment by split")
        long = rows.melt(id_vars="Split", value_vars=list(LABELS), var_name="Sentiment", value_name="Reviews")
        chart = alt.Chart(long).mark_bar(cornerRadiusEnd=4, size=22).encode(
            y=alt.Y("Split:N", sort=list(splits.values()), axis=alt.Axis(title=None)),
            x=alt.X("Reviews:Q", axis=alt.Axis(format="~s")),
            color=alt.Color("Sentiment:N", scale=alt.Scale(domain=list(LABELS)),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Split:N", "Sentiment:N", alt.Tooltip("Reviews:Q", format=",")],
        ).properties(height=145, background="transparent")
        st.altair_chart(chart, width="stretch")
        st.dataframe(rows, hide_index=True, width="stretch")
    if DATASET.is_file():
        st.download_button("Download curated reviews", DATASET.read_bytes(), DATASET.name, "text/csv")


reports = get_reports()
with st.sidebar:
    st.title("SentinelCX")
    selected = st.selectbox(
        "Benchmark run", [report["run"] for report in reports], format_func=run_label,
        index=0 if reports else None, placeholder="No evaluated runs", key="benchmark_run",
    )
    current = next((report for report in reports if report["run"] == selected), None)
    if current and current["mode"] == "fine-tuned":
        st.caption(f"Fine-tuned on {current['training_rows']:,} Flipkart reviews.")
    st.caption("Choose Light, Dark, or System from the ⋮ menu.")

snapshot = ""
if current:
    snapshot = f"""
        <div class="scx-snapshot">
            <strong>{current['test']['rows']:,}</strong>
            <span>Held-out reviews</span>
        </div>
    """
st.html(f"""
    <header class="scx-hero">
        <div>
            <h1>Customer review sentiment</h1>
            <p>RoBERTa benchmarks and live review analysis</p>
        </div>
        {snapshot}
    </header>
""")

evaluation_tab, prediction_tab, dataset_tab = st.tabs(["Model performance", "Analyze a review", "Dataset"])
with evaluation_tab:
    if current:
        comparable = [report for report in reports if report["dataset_sha256"] == current["dataset_sha256"]]
        show_evaluation(current, comparable)
    else:
        st.info("Run the training notebook to generate held-out model metrics.")

with prediction_tab:
    show_prediction(reports)

with dataset_tab:
    show_dataset()
