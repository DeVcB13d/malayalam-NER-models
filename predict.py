import pickle
import sys
from malayalam_ner.utils import NER_TAGS

def predict(sentence, model):
    """
    Predicts NER tags for a given sentence.
    """
    tokens = sentence.split()
    
    observation_indices = [
        model.observation_index.get(obs, model.observation_index['UNK'])
        for obs in tokens
    ]

    predicted_tag_indices = model.viterbi_algorithm(observation_indices)
    predicted_labels = [model.states[i] for i in predicted_tag_indices]

    return list(zip(tokens, predicted_labels))

if __name__ == "__main__":
    try:
        with open("hmm_model.pkl", "rb") as f:
            hmm_model = pickle.load(f)
    except FileNotFoundError:
        print("Error: hmm_model.pkl not found. Please run train.py to train and save the model.")
        sys.exit(1)

    if len(sys.argv) > 1:
        sentence = " ".join(sys.argv[1:])
    else:
        sentence = "കോൺഗ്രസ് സംസ്ഥാന അധ്യക്ഷൻ ജി പരമേശ്വര ഉപമുഖ്യമന്ത്രിയാകും ."

    predictions = predict(sentence, hmm_model)

    print("Tokens and Predicted NER Tags:")
    for token, label in predictions:
        print(f"{token}: {label}")
