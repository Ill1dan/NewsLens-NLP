# NewsLens NLP

NewsLens NLP classifies English news articles into BBC news categories and
provides additional linguistic analysis through a Gradio web interface.

## Features

- Classifies articles as `business`, `entertainment`, `politics`, `sport`, or
	`tech`.
- Displays the predicted category and model scores.
- Reports sentence, token, and average sentence-length statistics.
- Counts nouns, verbs, adjectives, adverbs, and proper nouns.
- Extracts named entities such as people, organizations, places, and dates.
- Shows the cleaned text and the selected model's evaluation information.

## Dataset

The project uses the BBC News text dataset in `data/raw/bbc-text.csv`. The raw
dataset contains 2,225 articles in five categories. Exploratory analysis found
99 duplicate article texts; preprocessing removes those duplicates, leaving
2,126 articles for modeling.

The categories are:

- Business
- Entertainment
- Politics
- Sport
- Tech

The classification workflow uses an 80/20 stratified train/test split with
1,700 training articles and 426 test articles.

## Project Structure

```text
NewsLens NLP/
├── app.py                              # Gradio application and inference
├── requirements.txt                    # Python dependencies
├── data/
│   ├── raw/bbc-text.csv                # Original dataset
│   └── processed/                      # Cleaned and analyzed datasets
├── models/
│   ├── best_model.pth                  # Saved PyTorch model weights
│   ├── best_model_metadata.json        # Model configuration and metrics
│   └── best_vectorizer.pkl             # Saved TF-IDF vectorizer
├── notebooks/
│   ├── 01_eda.ipynb                    # Exploratory data analysis
│   ├── 02_preprocessing.ipynb          # Text cleaning
│   ├── 03_linguistic_analysis.ipynb   # Linguistic features
│   ├── 04_feature_extraction.ipynb    # BoW and TF-IDF features
│   └── 05_classification.ipynb        # Model training and evaluation
├── results/
│   ├── figures/                        # Evaluation plots
│   └── metrics/                        # Classification metrics
└── src/
		├── preprocessing.py                # Reusable preprocessing pipeline
		└── linguistic.py                   # spaCy linguistic analysis
```

## Preprocessing

Each article passes through the following pipeline:

1. Convert text to lowercase.
2. Remove URLs and HTML tags.
3. Remove numeric characters and punctuation.
4. Normalize whitespace.
5. Tokenize with NLTK.
6. Remove English stopwords.
7. Lemmatize tokens with WordNet.
8. Join the remaining tokens into cleaned text.

The processed dataset is saved as
`data/processed/bbc-text-processed.csv`.

## Linguistic NLP

spaCy's `en_core_web_sm` model is used to analyze the original article text.
The application reports sentence and token counts, average sentence length,
part-of-speech counts, total named entities, and entity details. Entity counts
include `PERSON`, `ORG`, `GPE`, and `DATE` labels.

## Model Comparison

Models were evaluated with weighted accuracy, precision, recall, and F1 on the
426-article test set. The comparison below uses the values saved in
`results/metrics/classification_results.csv`.

| Model | Features | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| PyTorch MLP | TF-IDF | 97.65% | 97.71% | 97.65% | 97.66% |
| Linear SVM | TF-IDF + Bigrams | 97.65% | 97.66% | 97.65% | 97.65% |
| Logistic Regression | TF-IDF | 97.42% | 97.47% | 97.42% | 97.43% |
| Multinomial Naive Bayes | BoW | 97.18% | 97.21% | 97.18% | 97.19% |
| Multinomial Naive Bayes | TF-IDF | 97.18% | 97.28% | 97.18% | 97.18% |
| Linear SVM | TF-IDF | 96.95% | 96.97% | 96.95% | 96.95% |
| PyTorch Linear Classifier | TF-IDF | 96.24% | 96.45% | 96.24% | 96.25% |

### Best Model

The selected model is a PyTorch MLP using 5,000 TF-IDF features and five output
classes. The saved metadata reports:

- Accuracy: 97.89%
- Precision: 97.91%
- Recall: 97.89%
- F1: 97.89%

The small difference from the comparison table reflects a separate saved model
evaluation run. The application loads the configuration from
`models/best_model_metadata.json` and the weights from `models/best_model.pth`.

## CUDA Usage

PyTorch automatically selects CUDA when it is available:

```python
device = torch.device(
		"cuda" if torch.cuda.is_available() else "cpu"
)
```

The saved model is moved to the selected device for inference. If CUDA is not
available, the application falls back to CPU automatically. CUDA is optional;
the application does not require a GPU to run.

## Screenshots and Results

### Model Comparison

![Model comparison](results/figures/model_comparison.png)

### Best Model Confusion Matrix

![PyTorch MLP confusion matrix](results/figures/best_model_confusion_matrix.png)

These figures show the saved evaluation results. A Gradio interface screenshot
can be added here after launching the application locally.

## Installation

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download the spaCy English model:

```powershell
python -m spacy download en_core_web_sm
```

Download the required NLTK data resources:

```python
import nltk

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")
```

## Run the Application

From the project root, with the virtual environment activated, run:

```powershell
python app.py
```

Gradio will print a local URL in the terminal. Open that URL in a browser,
paste an English news article, and select **Analyze Article**.
