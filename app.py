import json

import altair as alt
import pandas as pd
import streamlit as st

from sentiment import ARTIFACTS, DATASET, LABELS, load_roberta, predict_review


st.set_page_config(page_title="SentinelCX | Review sentiment", layout="wide")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Loading RoBERTa…")
def get_model(source):
    tokenizer, model = load_roberta(source)
    return tokenizer, model.eval()


def show_evaluation(report, comparable):
    test = report["test"]
    st.caption(f"{test['rows']:,} held-out reviews · Labels derived from star ratings")
    tiles = st.columns(4)
    for tile, (label, key) in zip(tiles, (
        ("Accuracy", "accuracy"), ("Macro F1", "macro_f1"),
        ("Weighted F1", "weighted_f1"), ("Balanced accuracy", "balanced_accuracy"),
    )):
        tile.metric(label, f"{test[key]:.1%}", border=True)

    matrix_area, detail_area = st.columns([2, 3])
    with matrix_area:
        st.subheader("Confusion matrix")
        matrix = pd.DataFrame([
            {"Actual": actual, "Predicted": predicted, "Reviews": test["confusion_matrix"][i][j]}
            for i, actual in enumerate(LABELS) for j, predicted in enumerate(LABELS)
        ])
        grid = alt.Chart(matrix).encode(
            x=alt.X("Predicted:N", sort=list(LABELS), axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Actual:N", sort=list(LABELS)),
        )
        st.altair_chart((
            grid.mark_rect(cornerRadius=3).encode(color=alt.Color("Reviews:Q", scale=alt.Scale(scheme="tealblues")))
            + grid.mark_text(fontSize=14).encode(
                text=alt.Text("Reviews:Q", format=","),
                color=alt.condition(alt.datum.Reviews > matrix["Reviews"].max() * 0.55, alt.value("white"), alt.value("#10232d")),
            )
        ).properties(height=230), width="stretch")

    with detail_area:
        st.subheader("Performance by sentiment")
        details = pd.DataFrame.from_dict(test["per_class"], orient="index").rename_axis("Sentiment")
        for column in ("precision", "recall", "f1", "specificity"):
            details[column] = details[column].map(lambda score: f"{score:.1%}")
        details = details.rename(columns={
            "precision": "Precision", "recall": "Recall", "f1": "F1", "specificity": "Specificity",
            "support": "Reviews", "tp": "TP", "fp": "FP", "fn": "FN", "tn": "TN",
        })
        st.dataframe(details, width="stretch")
        st.caption("TP counts correctly identified reviews for that sentiment. TN counts reviews whose actual and predicted labels are both outside that sentiment.")

    st.subheader("Model comparison")
    majority = report["majority_baseline"]
    rows = [(f"Always predict {majority['label'].lower()}", majority)]
    rows.extend((item["run"], item["test"]) for item in comparable)
    st.dataframe([
        {"Run": run, "Accuracy": f"{scores['accuracy']:.1%}", "Macro F1": f"{scores['macro_f1']:.1%}"}
        for run, scores in rows
    ], hide_index=True, width="stretch")


with st.sidebar:
    st.title("SentinelCX")
    paths = sorted(ARTIFACTS.glob("*/metrics.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    reports = [read_json(path) for path in paths if not path.parent.name.startswith(".")]
    reports.sort(key=lambda report: (report["mode"] != "fine-tuned", -report["training_rows"]))
    run_names = [report["run"] for report in reports]
    selected = st.selectbox("Model run", run_names, index=0 if run_names else None, placeholder="No evaluated runs")
    current = next((report for report in reports if report["run"] == selected), None)
    if current:
        if current["mode"] == "fine-tuned":
            st.caption(f"RoBERTa fine-tuned on {current['training_rows']:,} Flipkart reviews")
        else:
            st.caption("Pretrained CardiffNLP RoBERTa")

st.title("Customer review sentiment")
evaluation_tab, prediction_tab, dataset_tab = st.tabs(["Model performance", "Analyze a review", "Dataset"])

with evaluation_tab:
    if current:
        comparable = [report for report in reports if report["dataset_sha256"] == current["dataset_sha256"]]
        show_evaluation(current, comparable)
    else:
        st.info("Run the training notebook to generate held-out model metrics.")

with prediction_tab:
    checkpoint = None
    if current and current["mode"] == "fine-tuned":
        checkpoint = ARTIFACTS / current["run"] / "model"
    has_checkpoint = checkpoint is None or checkpoint.is_dir()
    if not has_checkpoint:
        st.info("Choose the baseline run for live predictions, or add the exported model for this run.")
    with st.form("review"):
        review = st.text_area("Customer review", placeholder="Paste a product review…", height=145, max_chars=8_000)
        submitted = st.form_submit_button("Analyze sentiment", type="primary", disabled=not has_checkpoint)
    if submitted:
        if not review.strip():
            st.warning("Enter a customer review to analyze.")
        else:
            try:
                probabilities = predict_review(review, *get_model(checkpoint))
            except (OSError, ValueError, RuntimeError) as error:
                st.error(f"Unable to analyze the review. {error}")
            else:
                label = max(probabilities, key=probabilities.get)
                st.metric("Predicted sentiment", label)
                st.caption("Model probabilities")
                for sentiment, probability in probabilities.items():
                    st.progress(probability, text=f"{sentiment} · {probability:.1%}")
    if current is None:
        st.caption("Review analysis uses the pretrained CardiffNLP model until an evaluated run is available.")

with dataset_tab:
    manifest_path = DATASET.with_suffix(".json")
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        st.subheader(f"{manifest['rows']:,} curated Flipkart reviews")
        st.caption("Products are held together in one split. Ratings of 1–2 map to negative, 3 to neutral, and 4–5 to positive.")
        splits = {"train": "Train", "validation": "Validation", "test": "Test"}
        rows = [{"Split": splits[split], "Products": summary["products"], "Total": summary["rows"], **summary["labels"]}
                for split, summary in manifest["splits"].items()]
        st.dataframe(rows, hide_index=True, width="stretch")
        if DATASET.is_file():
            st.download_button("Download curated reviews", DATASET.read_bytes(), DATASET.name, "text/csv")
    else:
        st.info("Generate the curated dataset with `python prepare_data.py`.")
