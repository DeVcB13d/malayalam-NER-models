import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from malayalam_ner.hmm import HMM
from malayalam_ner.utils import load_data, threshold_data, NER_TAGS

def train_hmm(hmm_model, sequences):
    hmm_model.compute_start_probabilities(sequences)
    hmm_model.compute_transition_probabilities(sequences)
    hmm_model.compute_emission_probabilities(sequences)

def get_hmm_model(train_df):
    train_data = [(row['tokens'], row['ner_tags']) for _, row in train_df.iterrows()]
    
    # Map integer tags to string representations
    train_data_ner_tags = [[NER_TAGS[tag_idx] for tag_idx in tags] for _, tags in train_data]
    train_data_tokens = [tokens for tokens, _ in train_data]

    states = list(set(tag for tags in train_data_ner_tags for tag in tags))
    
    sequences = [list(zip(tokens, tags)) for tokens, tags in zip(train_data_tokens, train_data_ner_tags)]
    sequences = threshold_data(sequences, 5)

    unique_tokens = set()
    for sequence in sequences:
        for token, _ in sequence:
            unique_tokens.add(token)

    unique_tokens_list = list(unique_tokens)

    hmm_model = HMM(states, unique_tokens_list)

    train_hmm(hmm_model, sequences)
    
    return hmm_model, states

def evaluate_model(hmm_model, test_df, states):
    test_tokens = test_df['tokens']
    test_ner_tags_indices = test_df['ner_tags']
    
    test_ner_tags = [[NER_TAGS[tag_idx] for tag_idx in tags] for tags in test_ner_tags_indices]

    N_test = len(test_tokens)

    true_tags_all = []
    predicted_tags_all = []

    correct = 0
    total = 0
    for idx in range(N_test):
        tags = test_ner_tags[idx]
        observations = test_tokens[idx]
        if len(observations) == 0:
            continue

        observation_indices = [
            hmm_model.observation_index.get(obs, hmm_model.observation_index['UNK'])
            for obs in observations
        ]

        predicted_tag_indices = hmm_model.viterbi_algorithm(observation_indices)
        predicted_tags = [hmm_model.states[i] for i in predicted_tag_indices]

        true_tags_all.extend(tags)
        predicted_tags_all.extend(predicted_tags)

        for i in range(len(predicted_tags)):
            if predicted_tags[i] == tags[i]:
                correct += 1

        total += len(observations)

    accuracy = correct / total if total > 0 else 0

    print("Overall Metrics:")
    print(f"Accuracy: {accuracy}")
    
    # Filter out 'O' tag for a more focused report on entities
    labels = [state for state in states if state != 'O']
    
    print("\nClassification Report (excluding 'O' tag):")
    print(classification_report(true_tags_all, predicted_tags_all, labels=labels, zero_division=1))

    print("\nConfusion Matrix (excluding 'O' tag):")
    plt.figure(figsize=(10, 7))
    conf_matrix = confusion_matrix(true_tags_all, predicted_tags_all, labels=labels)
    sns.heatmap(conf_matrix, annot=True, fmt="d", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.savefig("confusion_matrix.png")
    print("Confusion matrix saved to confusion_matrix.png")


if __name__ == "__main__":
    print("Loading data...")
    train_df, test_df = load_data()
    
    print("Training HMM model...")
    hmm_model, states = get_hmm_model(train_df)
    
    print("Evaluating model...")
    evaluate_model(hmm_model, test_df, states)
    
    # Save the trained model
    with open("hmm_model.pkl", "wb") as f:
        pickle.dump(hmm_model, f)
    print("\nTrained HMM model saved to hmm_model.pkl")
