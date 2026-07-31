# RNN for Sentiment Analysis

This project builds a Recurrent Neural Network using PyTorch to classify IMDB movie reviews as positive or negative.

## Project Overview

The notebook performs text preprocessing, converts reviews into TF-IDF features, trains an RNN model, and evaluates sentiment classification accuracy on a test split.

## Tech Stack

- Python
- Pandas
- NLTK
- scikit-learn
- PyTorch
- Jupyter Notebook

## Dataset

This project uses the IMDB Movie Reviews dataset, commonly available as `IMDB Dataset.csv`.

The dataset is not included in this repository because it is large. To run the notebook, download the dataset and place it in the project root with this exact filename:

```text
IMDB Dataset.csv
```

Expected columns:

```text
review,sentiment
```

## Workflow

- Load IMDB reviews
- Remove duplicates
- Clean review text
- Remove URLs, punctuation, HTML tags, and stopwords
- Apply stemming
- Encode sentiment labels
- Convert text to TF-IDF vectors
- Train a PyTorch RNN classifier
- Evaluate test accuracy
- Predict sentiment for a custom review

## Model

The model uses:

- `nn.RNN` recurrent layer
- Fully connected output layer
- Sigmoid activation for binary classification
- Binary cross-entropy loss
- Adam optimizer

## Results

The model achieved approximately 85% test accuracy.

## Visual Results

![Training loss curve](images/training_loss_curve.png)

![Sample prediction](images/sample_prediction.png)

## How to Run

1. Clone this repository.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Download `IMDB Dataset.csv` and place it in the project root.
4. Open the notebook:

```bash
jupyter notebook RNN_for_sentiment_analysis.ipynb
```

5. Run all cells.

## Project Files

- `RNN_for_sentiment_analysis.ipynb` - main notebook for preprocessing, training, evaluation, and prediction
- `requirements.txt` - Python dependencies
- `.gitignore` - excludes dataset files, checkpoints, environments, and model artifacts
- `images/` - optional folder for result screenshots or plots

## Future Improvements

- Add training loss and accuracy plots
- Save and reload the trained model
- Replace TF-IDF with word embeddings
- Try LSTM or GRU for better sequence modeling
- Add confusion matrix and classification report
