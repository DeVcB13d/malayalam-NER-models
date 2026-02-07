from collections import defaultdict
import ast
import pandas as pd
from datasets import load_dataset

def threshold_data(sequences, threshold):
    word_counts = defaultdict(int)
    for sequence in sequences:
        for token, state in sequence:
            word_counts[token] += 1

    unk_sequences = []
    for sequence in sequences:
        unk_sequence = [(token if word_counts[token] > threshold else 'UNK', state) for token, state in sequence]
        unk_sequences.append(unk_sequence)

    return unk_sequences

def load_data():
    """Load train and test data from ai4bharat/naamapadam."""
    dataset = load_dataset("ai4bharat/naamapadam", "ml")
    train_data = dataset['train']
    test_data = dataset['test']

    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)

    for df in [train_df, test_df]:
        df['tokens'] = df['tokens'].apply(lambda x: x if isinstance(x, list) else ast.literal_eval(x))
        df['ner_tags'] = df['ner_tags'].apply(lambda x: x if isinstance(x, list) else ast.literal_eval(x))

    return train_df, test_df

NER_TAGS = ['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC']
