from pettingzoo.classic import chess_v6
import numpy as np
import time
from agent import QLearningAgent, obs_to_state
from tqdm import tqdm
import pickle

# --- Hyperparameters ---
EPISODES = 80000  # Number of games to play
ALPHA = 0.1     # Learning rate
GAMMA = 0.95    # Discount factor
EPSILON = 1.0   # Initial exploration rate
MIN_EPSILON = 0.01
EPSILON_DECAY = 0.99995

# 1. Initialize the environment
env = chess_v6.env(render_mode="ansi") 
env.reset(seed=42)

# 2. Initialize Q-Learning Agents
action_space_size = env.action_space(env.agents[0]).n

# Both agents will use the same learning parameters
agent_white = QLearningAgent(action_space_size, ALPHA, GAMMA, EPSILON, MIN_EPSILON, EPSILON_DECAY)
agent_black = QLearningAgent(action_space_size, ALPHA, GAMMA, EPSILON, MIN_EPSILON, EPSILON_DECAY)

# Map agent names to their Q-Learning instance
agents = {
    "player_0": agent_white,
    "player_1": agent_black
}

# --- Training Loop ---
print(f"Starting Q-Learning training for {EPISODES} episodes...")
print(f"Action Space Size: {action_space_size}")
start_time = time.time()

for episode in tqdm(range(1, EPISODES + 1)):
    env.reset(seed=int(time.time() * 1000))
    last_state = {}
    last_action = {}

    # Iterate through agents
    for agent_name in env.agent_iter():
        observation, reward, termination, truncation, info = env.last()
        current_agent = agents[agent_name]
        
        np_observation = observation['observation']
        mask = observation.get('action_mask')
        current_state = np_observation.tobytes()

        # --- Game Over Check & Step(None) ---
        if termination or truncation:
            action = None
            env.step(action)
            
            # Final Q-table update for the agent who made the *previous* move
            opponent_name = f"player_{(int(agent_name[-1]) + 1) % 2}"
            
            if opponent_name in last_state:
                # *** FIX: Invert the reward for the final opponent update ***
                opponent_reward = -reward
                
                agents[opponent_name].update_q_table(
                    last_state[opponent_name], 
                    last_action[opponent_name], 
                    opponent_reward, # <--- Pass the inverted reward here
                    current_state,
                    mask,
                    True # Game terminated
                )
            break # Now safely break the inner agent_iter loop

        # --- Q-Learning Policy: Get Action ---
        action = current_agent.get_action(current_state, mask)
        
        # --- Store Transition and Update Opponent ---
        
        # 1. Store the current transition for the agent about to move
        last_state[agent_name] = current_state
        last_action[agent_name] = action
        
        # 2. Update the *opponent's* Q-table (the agent who just moved)
        opponent_name = env.agents[(env.agents.index(agent_name) + 1) % 2]
        
        if opponent_name in last_state:
             
             # *** FIX: Invert the reward for the opponent's Q-update ***
             # If current_agent (agent_name) got R, the opponent (opponent_name) got -R 
             opponent_reward = -reward 
             
             agents[opponent_name].update_q_table(
                last_state[opponent_name], 
                last_action[opponent_name], 
                opponent_reward, # <--- Pass the inverted reward here
                current_state, 
                mask, 
                False
            )

        # 3. Take the step
        env.step(action)


    # --- End of Episode Management ---
    # Decay epsilon for both agents
    agent_white.decay_epsilon()
    agent_black.decay_epsilon()
        
env.close()

print("\nTraining Complete.")
print(f"Final Epsilon (White): {agent_white.epsilon:.4f}")
print(f"Final Epsilon (Black): {agent_black.epsilon:.4f}")
print(f"Final Q-Table Size (White): {len(agent_white.q_table)}")
print(f"Final Q-Table Size (Black): {len(agent_black.q_table)}")

## 💾 Model Saving Block
print("\nSaving Q-Learning Agents...")

# Save Agent White
with open('q_agent_white.pkl', 'wb') as f:
    pickle.dump(agent_white, f)
    
# Save Agent Black
with open('q_agent_black.pkl', 'wb') as f:
    pickle.dump(agent_black, f)

print("Agents saved to q_agent_white.pkl and q_agent_black.pkl")