# Hate Speech Detection

A text classification model that reads a tweet and predicts whether it is hate speech, offensive language, or neither.

## Dataset

The model uses the Davidson hate speech dataset (`labeled_data.csv`), which contains about 24,783 tweets, each labeled as one of three classes:

- 0: hate speech
- 1: offensive language
- 2: neither

The dataset is imbalanced. Most tweets fall under offensive language, and only a small portion are labeled hate speech.

## Approach

1. Clean the tweets by removing links, mentions, hashtags, numbers, and symbols.
2. Lowercase the text and remove extra spaces.
3. Lemmatize the text and remove stopwords using spaCy.
4. Split the data into training and test sets before tokenizing, to avoid the tokenizer seeing test data.
5. Balance the training data using two methods:
   - Synonym based text augmentation on the hate speech class
   - Class weights during training
6. Convert text to padded sequences using a Keras tokenizer.
7. Train an LSTM model with two stacked LSTM layers and dropout for regularization.
8. Evaluate using a confusion matrix and a classification report, since accuracy alone hides how the model performs on the rare hate speech class.

## Results

| Class | Precision | Recall | F1 score |
|---|---|---|---|
| Hate speech | 0.30 | 0.63 | 0.40 |
| Offensive language | 0.96 | 0.87 | 0.91 |
| Neither | 0.83 | 0.89 | 0.86 |

Overall accuracy: 86%
Macro F1 score: 0.73

The model catches most hate speech tweets, but still gives some false positives on that class. This is a reasonable tradeoff for a moderation system, where missing real hate speech is more costly than an extra manual review.

## How to run

1. Clone this repository
2. Download the `en_core_web_sm` spaCy model:
   ```
   python -m spacy download en_core_web_sm
   ```
4. Place `labeled_data.csv` in the project folder
5. Open and run `hate_speech_detection.ipynb`

## Project structure

```
hate-speech-detection-lstm/
├── hate_speech_detection.ipynb
├── labeled_data.csv
└── README.md
```

## Notes

This project is for learning and experimentation. The model should not be used as the sole decision maker in any real moderation system without further testing and human review.
