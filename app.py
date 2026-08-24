import os
import json
import joblib
import torch
import torch.nn as nn
import gradio as gr

from src.preprocessing import preprocess_text
from src.linguistic import analyze_linguistics

# Load best-model metadata
with open(
    "models/best_model_metadata.json",
    "r"
) as f:
    metadata = json.load(f)


print(metadata)


model_name = metadata["model_name"]
model_type = metadata["model_type"]
features = metadata["features"]
classes = metadata["classes"]


print("Best Model :", model_name)
print("Features   :", features)
print("Framework  :", model_type)


vectorizer = joblib.load(
    "models/best_vectorizer.pkl"
)

print(type(vectorizer))



# Define PyTorch architectures
class LinearTextClassifier(nn.Module):
    def __init__(
        self,
        input_dim,
        num_classes
    ):
        super().__init__()

        self.linear = nn.Linear(
            input_dim,
            num_classes
        )

    def forward(self, x):
        return self.linear(x)

class MLPTextClassifier(nn.Module):
    def __init__(
        self,
        input_dim,
        num_classes
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# Load the  best model
device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)


if model_type == "sklearn":

    model = joblib.load(
        "models/best_model.pkl"
    )

elif model_type == "pytorch":

    input_dim = metadata["input_dim"]
    num_classes = metadata["num_classes"]

    if model_name == "PyTorch MLP":

        model = MLPTextClassifier(
            input_dim,
            num_classes
        ).to(device)

    elif model_name == "PyTorch Linear Classifier":

        model = LinearTextClassifier(
            input_dim,
            num_classes
        ).to(device)

    else:
        raise ValueError(
            f"Unknown PyTorch model: {model_name}"
        )

    state_dict = torch.load(
        "models/best_model.pth",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        state_dict
    )

    model.eval()

else:
    raise ValueError(
        f"Unknown model type: {model_type}"
    )

print(
    "Loaded:",
    model_name
)


# Prediction function
def predict_category(text):
    cleaned_text = preprocess_text(text)

    features = vectorizer.transform(
        [cleaned_text]
    )

    if model_type == "sklearn":

        prediction = model.predict(
            features
        )[0]

        result = {
            "category": prediction,
            "cleaned_text": cleaned_text
        }

        if hasattr(
            model,
            "decision_function"
        ):

            scores = model.decision_function(
                features
            )[0]

            result["category_scores"] = {
                category: round(
                    float(score),
                    3
                )
                for category, score
                in zip(
                    model.classes_,
                    scores
                )
            }

        elif hasattr(
            model,
            "predict_proba"
        ):

            probabilities = model.predict_proba(
                features
            )[0]

            result["category_probabilities"] = {
                category: round(
                    float(probability) * 100,
                    2
                )
                for category, probability
                in zip(
                    model.classes_,
                    probabilities
                )
            }

        return result

    elif model_type == "pytorch":

        features_tensor = torch.tensor(
            features.toarray(),
            dtype=torch.float32
        ).to(device)

        with torch.no_grad():

            outputs = model(
                features_tensor
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predicted_index = torch.argmax(
                probabilities,
                dim=1
            ).item()

            confidence = probabilities[
                0,
                predicted_index
            ].item()

        prediction = classes[
            predicted_index
        ]

        category_probabilities = {
            category: round(
                probability * 100,
                2
            )
            for category, probability
            in zip(
                classes,
                probabilities[0].cpu().tolist()
            )
        }

        return {
            "category": prediction,
            "confidence": round(
                confidence * 100,
                2
            ),
            "category_probabilities": category_probabilities,
            "cleaned_text": cleaned_text
        }

# Combine classifier + linguistic NLP
def analyze_article(text):
    if not text.strip():
        return {
            "error":
                "Please enter a news article."
        }

    prediction = predict_category(
        text
    )

    linguistic_analysis = (
        analyze_linguistics(text)
    )

    return {
        "model_information": {
            "model":
                model_name,

            "features":
                features,

            "framework":
                model_type,

            "test_f1":
                round(
                    metadata["f1"] * 100,
                    2
                )
        },

        "prediction":
            prediction,

        "linguistic_analysis":
            linguistic_analysis
    }

def analyze_for_ui(text):
    if not text.strip():
        return (
            "No article entered.",
            {},
            "",
            "",
            "",
            ""
        )

    result = analyze_article(text)

    prediction = result["prediction"]
    linguistic = result["linguistic_analysis"]
    model_info = result["model_information"]

    # Prediction
    category = prediction["category"].title()
    predicted_category_output = category

    if "category_probabilities" in prediction:

        probability_output = {
            label.title(): score / 100
            for label, score
            in prediction["category_probabilities"].items()
        }

    elif "category_scores" in prediction:

        # Convert SVM decision scores only for visualization.
        # These are not calibrated probabilities.
        scores = prediction["category_scores"]

        score_values = torch.tensor(
            list(scores.values()),
            dtype=torch.float32
        )

        display_scores = torch.softmax(
            score_values,
            dim=0
        ).tolist()

        probability_output = {
            label.title(): score
            for label, score
            in zip(
                scores.keys(),
                display_scores
            )
        }

    else:
        probability_output = {
            category: 1.0
        }

    # Linguistic statistics
    linguistic_output = (
        f"Sentences: {linguistic['sentence_count']}\n"
        f"Tokens: {linguistic['token_count']}\n"
        f"Average Sentence Length: "
        f"{linguistic['avg_sentence_length']}\n\n"

        f"Nouns: {linguistic['noun_count']}\n"
        f"Verbs: {linguistic['verb_count']}\n"
        f"Adjectives: {linguistic['adjective_count']}\n"
        f"Adverbs: {linguistic['adverb_count']}\n"
        f"Proper Nouns: {linguistic['proper_noun_count']}"
    )

    # Named entities
    if linguistic["entities"]:
        entity_output = "\n".join(
            f"{entity['text']} → {entity['label']}"
            for entity in linguistic["entities"]
        )
    else:
        entity_output = "No named entities detected."

    # Model info
    model_output = (
        f"Model: {model_info['model']}\n"
        f"Features: {model_info['features']}\n"
        f"Framework: {model_info['framework']}\n"
        f"Test F1: {model_info['test_f1']:.2f}%"
    )

    cleaned_text = prediction["cleaned_text"]

    return (
        predicted_category_output,
        probability_output,
        linguistic_output,
        entity_output,
        cleaned_text,
        model_output
    )

with gr.Blocks(
    title="NewsLens NLP"
) as demo:

    gr.Markdown(
        """
        # NewsLens NLP
        ### News Classification + Linguistic Analysis

        Paste an English news article below.

        The system will:
        - preprocess the article
        - predict its BBC news category
        - perform POS analysis
        - detect named entities
        - display linguistic statistics
        """
    )

    article_input = gr.Textbox(
        label="News Article",
        placeholder="Paste a news article here...",
        lines=12
    )

    analyze_button = gr.Button(
        "Analyze Article",
        variant="primary"
    )

    gr.Markdown("## Classification")

    predicted_category_output = gr.Textbox(
        label="Predicted Category"
    )

    probability_output = gr.Label(
        label="Category Scores",
        num_top_classes=5
    )

    gr.Markdown("## Linguistic Analysis")

    with gr.Row():

        linguistic_output = gr.Textbox(
            label="Linguistic Statistics",
            lines=10
        )

        entity_output = gr.Textbox(
            label="Named Entities",
            lines=10
        )

    with gr.Accordion(
        "Processed Text",
        open=False
    ):

        cleaned_output = gr.Textbox(
            label="Cleaned Text",
            lines=8
        )

    with gr.Accordion(
        "Model Information",
        open=False
    ):

        model_output = gr.Textbox(
            label="Model",
            lines=5
        )

    analyze_button.click(
        fn=analyze_for_ui,
        inputs=article_input,
        outputs=[
            predicted_category_output,
            probability_output,
            linguistic_output,
            entity_output,
            cleaned_output,
            model_output
        ]
    )


if __name__ == "__main__":
    demo.launch()