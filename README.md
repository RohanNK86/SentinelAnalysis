# SentinelAnalysis

SentinelAnalysis fine-tunes RoBERTa for customer review sentiment and displays evaluation and predictions in Streamlit. The [fine-tuned run](artifacts/roberta/metrics.json) reached 86.25% accuracy and 70.39% macro F1 on 5,018 held-out reviews. The [pretrained baseline](artifacts/baseline/metrics.json) was evaluated on the same split.

## Prepare the review data

Place the original `flipkart_product.csv` in the project directory and run `python prepare_data.py` to generate the 50,000-row `flipkart_product_50k.csv`. The [dataset manifest](flipkart_product_50k.json) records the filtering and split counts. Keep the review CSVs and exported model weights in your local checkout.

Training uses the review body from `Summary`. Product names identify groups and keep the same normalized product out of multiple splits. The filter removes invalid ratings, very short or low-information reviews, repeated review text, and repeated text with conflicting sentiment labels. It favors reviews with more distinct words, with targets of 12,000 negative, 6,000 neutral and 32,000 positive examples. These targets change the original class mix. Labels are proxies from star ratings, so measured agreement can differ from agreement with a human reading of the text.

## Retrain and evaluate

Create and activate a Python virtual environment in the project directory before installing dependencies.

On Windows with an NVIDIA driver compatible with CUDA 12.6, install the GPU build first.

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
```

Install the training dependencies with `python -m pip install -r requirements-training.txt`.

Open [train_roberta.ipynb](train_roberta.ipynb) from the project directory and set `RUN_TRAINING = True` for a new run. The notebook also displays existing metrics and tests a review. You can run the same workflow from a terminal.

```powershell
python train.py --baseline --output artifacts/baseline-recheck
python train.py --output artifacts/retrain
python -m streamlit run app.py
```

The default configuration updates the classifier and the final two RoBERTa encoder layers. Use `--trainable-layers 12` to update the full network, or `--batch-size 4 --eval-batch-size 8 --gradient-accumulation 8` to reduce GPU memory use. `--initial-model artifacts/roberta/model` starts from those exported weights. Each run uses a fresh output directory and writes `metrics.json`. Fine-tuned runs also export a Transformers model and tokenizer under `model/`.

## Streamlit dashboard

For serving only, install `requirements.txt` and run `python -m streamlit run app.py`. The dashboard includes a confusion matrix with counts and row shares, per-class scores, review examples, and dataset splits. Macro F1 gives each class equal weight. Prediction probabilities are based on the model's softmax output.

Open the **⋮** menu and select **Light**, **Dark**, or **System**. The charts, tables, and input controls follow the active theme.

Benchmark selection controls the performance view. Under **Analyze a review**, the inference selector lists the publicly available CardiffNLP model and any local checkpoints. The app can show the published fine-tuned benchmark on Community Cloud while using CardiffNLP for live predictions.

## Continuous integration and delivery

GitHub Actions installs the serving dependencies on Python 3.12 and tests the dashboard on branch pushes and pull requests. The checks use the committed benchmark reports and exercise the review UI offline. Run the checks locally with `python -m unittest discover -s tests -v`.

In Streamlit Community Cloud, deploy `app.py` from `RohanNK86/SentinelAnalysis` on `main` with Python 3.12. Use a pull request to review changes and wait for **Dashboard CI** to pass before merging. Community Cloud automatically picks up updates to the app's configured branch. This repo uses `main` for production delivery.
