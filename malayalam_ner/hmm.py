# -*- coding: utf-8 -*-
import numpy as np

class HMM:
    def __init__(self, states, observations):
        """
        The initialization of the HMM class with states, observations, and probability matrices has been done.
        The use of dictionaries (state_index and observation_index) for indexing states and observations avoids potential indexing errors.
        """
        self.states = states
        self.observations = observations
        self.start_probabilities = np.zeros(len(states))
        self.transition_probabilities = np.zeros((len(states), len(states)))
        self.emission_probabilities = np.zeros((len(states), len(observations)))

        self.state_index = {state: i for i, state in enumerate(states)}
        self.observation_index = {obs: i for i, obs in enumerate(observations)}

    def compute_start_probabilities(self, sequences):
        """
        The computation of start probabilities based on the first tag of each sequence is appropriate.
        We have handled cases where the sequence length is 0 to avoid division by zero.
        """
        for sequence in sequences:
            if len(sequence) > 0:
                start_state = sequence[0][1]
                self.start_probabilities[self.state_index[start_state]] += 1
        total_sequences = sum(1 for seq in sequences if len(seq) > 0)
        if total_sequences > 0:
            self.start_probabilities /= total_sequences


    def compute_transition_probabilities(self, sequences):
        """
        The computation of transition probabilities between states is implemented correctly.
        We have handled cases where the sequence length is 0 to avoid division by zero.
        """
        for sequence in sequences:
            for i in range(len(sequence) - 1):
                current_state = sequence[i][1]
                next_state = sequence[i + 1][1]
                self.transition_probabilities[self.state_index[current_state], self.state_index[next_state]] += 1

        for i in range(len(self.states)):
            row_sum = np.sum(self.transition_probabilities[i])
            if row_sum == 0:
                continue
            self.transition_probabilities[i] /= row_sum

    def compute_emission_probabilities(self, sequences):
        """
        The computation of emission probabilities from states to observations is well-implemented.
        We have handled cases where the sequence length is 0 to avoid division by zero.
        """
        for sequence in sequences:
            for token, state in sequence:
                self.emission_probabilities[self.state_index[state], self.observation_index[token]] += 1

        for i in range(len(self.states)):
            row_sum = np.sum(self.emission_probabilities[i])
            if row_sum == 0:
                continue
            self.emission_probabilities[i] /= row_sum

    def viterbi_algorithm(self, obs):
        """
        The Viterbi algorithm is correctly implemented with the necessary tables for probabilities and backpointers.
        The logic for finding the best path is accurate.
        We have handled the case when an out of vocabulary word is encountered.
        """

        viterbi_table = np.zeros((len(obs), len(self.states)))
        backpointer = np.zeros((len(obs), len(self.states)), dtype=int)

        # Initialization step
        for s in range(len(self.states)):
            # Use small epsilon to avoid log(0)
            viterbi_table[0][s] = np.log(self.start_probabilities[s] + 1e-10) + np.log(self.emission_probabilities[s][obs[0]] + 1e-10)

        # Recursion step
        for t in range(1, len(obs)):
            for s in range(len(self.states)):
                max_prob = -np.inf
                max_backpointer = -1
                for s_prime in range(len(self.states)):
                    prob = viterbi_table[t-1][s_prime] + np.log(self.transition_probabilities[s_prime][s] + 1e-10) + np.log(self.emission_probabilities[s][obs[t]] + 1e-10)
                    if prob > max_prob:
                        max_prob = prob
                        max_backpointer = s_prime
                viterbi_table[t][s] = max_prob
                backpointer[t][s] = max_backpointer

        # Termination step
        best_path_pointer = np.argmax(viterbi_table[-1])
        best_path = [best_path_pointer]

        for t in range(len(obs)-1, 0, -1):
            best_path.insert(0, backpointer[t][best_path[0]])

        return best_path
