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

Install the project dependencies with `python -m pip install -r requirements.txt`.

Open [train_roberta.ipynb](train_roberta.ipynb) from the project directory and set `RUN_TRAINING = True` for a new run. The notebook also displays existing metrics and tests a review. You can run the same workflow from a terminal.

```powershell
python train.py --baseline --output artifacts/baseline-recheck
python train.py --output artifacts/retrain
python -m streamlit run app.py
```

The default configuration updates the classifier and the final two RoBERTa encoder layers. Use `--trainable-layers 12` to update the full network, or `--batch-size 4 --eval-batch-size 8 --gradient-accumulation 8` to reduce GPU memory use. `--initial-model artifacts/roberta/model` starts from those exported weights. Each run uses a fresh output directory and writes `metrics.json`. Fine-tuned runs also export a Transformers model and tokenizer under `model/`.

Streamlit shows held-out metrics, a confusion matrix, per-class true positives and negatives, and live review predictions. The majority baseline always predicts the most common class in the training split. Macro F1 gives each class equal weight. Review prediction probabilities are based on the model's softmax output.

The published benchmark reports are available immediately in Streamlit. Select `baseline` to try the publicly available CardiffNLP model. To try the fine-tuned model, run training locally or place the exported checkpoint under `artifacts/roberta/model`.
