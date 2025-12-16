import numpy as np
import random
from collections import defaultdict
import chess # You will need the python-chess library for board state representation

# --- UTILITY FUNCTION (Must accept the NumPy array) ---
def obs_to_state(observation):
    """
    Converts the PettingZoo observation (numpy array) to a hashable state.
    """
    # Verify the input is a NumPy array with the expected dimensions
    if not isinstance(observation, np.ndarray) or observation.ndim != 3 or observation.shape[2] < 1:
        # If the input is wrong, return a safe, unique, and hashable error state
        # to prevent crashing, though this indicates a flow issue.
        print("Warning: obs_to_state received non-array or incorrect shape!")
        return tuple(observation) if isinstance(observation, np.ndarray) else (0,)

    # Take a representative slice (the first plane, which usually encodes piece positions)
    board_slice = observation[:, :, 0]
    return tuple(map(tuple, board_slice))

class QLearningAgent:
    def __init__(self, action_space_size, alpha=0.1, gamma=0.95, epsilon=1.0, min_epsilon=0.01, epsilon_decay=0.9995):
        self.q_table = defaultdict(self._initialize_q_value)
        self.action_space_size = action_space_size
        self.alpha = alpha  # Learning rate
        self.gamma = gamma  # Discount factor
        self.epsilon = epsilon  # Exploration rate
        self.min_epsilon = min_epsilon
        self.epsilon_decay = epsilon_decay

    def _initialize_q_value(self):
        """
        Standard function to initialize the Q-values for a new state.
        This function is globally accessible and can be pickled.
        """
        return np.zeros(self.action_space_size)
    
    def get_action(self, state, action_mask):
        """Selects an action using an epsilon-greedy policy."""
        # 1. Exploration: Choose a random valid action
        if random.random() < self.epsilon:
            valid_actions = np.where(action_mask == 1)[0]
            if len(valid_actions) > 0:
                action = np.random.choice(valid_actions)
            else:
                # Should not happen if game is not over, but as a safeguard
                action = 0 
        # 2. Exploitation: Choose the best valid action from Q-table
        else:
            q_values = self.q_table[state]
            # Set Q-values of illegal moves to a very low number (-inf)
            masked_q_values = np.where(action_mask == 1, q_values, -np.inf)
            
            # Select the action with the maximum Q-value
            action = np.argmax(masked_q_values)
            
        return action

    def update_q_table(self, state, action, reward, next_state, next_action_mask, terminated):
        """Updates the Q-value for the previous state-action pair."""
        
        # Q-learning update formula: 
        # Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
        
        old_q = self.q_table[state][action]

        if terminated:
            # If the episode terminated, the max future reward is 0
            max_future_q = 0
        else:
            # Find the best possible Q-value for the next state
            next_q_values = self.q_table[next_state]
            
            # Mask out illegal next actions for the next state to get max_a' Q(s', a')
            masked_next_q_values = np.where(next_action_mask == 1, next_q_values, -np.inf)
            max_future_q = np.max(masked_next_q_values)
            
        # Calculate the new Q-value
        new_q = old_q + self.alpha * (reward + self.gamma * max_future_q - old_q)
        self.q_table[state][action] = new_q

    def decay_epsilon(self):
        """Decreases epsilon to reduce exploration over time."""
        if self.epsilon > self.min_epsilon:
            self.epsilon *= self.epsilon_decay