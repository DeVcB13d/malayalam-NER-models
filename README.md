# Malayalam NER Models

This project provides a Hidden Markov Model (HMM) for Named Entity Recognition (NER) in Malayalam.

## Project Structure

- `malayalam_ner/`: Contains the core Python package.
  - `hmm.py`: Implementation of the HMM model.
  - `utils.py`: Utility functions for data loading and processing.
- `train.py`: Script to train and evaluate the HMM model.
- `predict.py`: Script to predict NER tags for a given sentence.
- `requirements.txt`: Lists the Python dependencies for this project.

## Setup

1. **Clone the repository:**
   ```bash
   git clone <repository_url>
   cd malayalam-NER-models
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training

To train the HMM model, run the `train.py` script:

```bash
python train.py
```

This will:
1. Download the `ai4bharat/naamapadam` dataset for Malayalam.
2. Train the HMM model on the training set.
3. Evaluate the model on the test set and print a classification report.
4. Save the trained model to `hmm_model.pkl`.
5. Save a confusion matrix plot to `confusion_matrix.png`.

### Prediction

To predict NER tags for a sentence, use the `predict.py` script. You can provide a sentence as a command-line argument. If no sentence is provided, it will use a default example sentence.

**Example with a custom sentence:**

```bash
python predict.py "നിവിൻ പോളി നായകനായ പുതിയ ചിത്രം"
```

**Example with the default sentence:**
```bash
python predict.py
```

The script will load the trained `hmm_model.pkl` and print the tokens with their predicted NER tags.