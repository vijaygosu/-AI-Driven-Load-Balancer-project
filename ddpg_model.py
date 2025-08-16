import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import os

# Actor Network
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()
        self.l1 = nn.Linear(state_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, action_dim)
        self.max_action = max_action

    def forward(self, state):
        x = torch.relu(self.l1(state))
        x = torch.relu(self.l2(x))
        return self.max_action * torch.softmax(self.l3(x), dim=-1)

# Critic Network
class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        self.l1 = nn.Linear(state_dim + action_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, 1)

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        x = torch.relu(self.l1(x))
        x = torch.relu(self.l2(x))
        return self.l3(x)

# DDPG Agent
class DDPGAgent:
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = Actor(state_dim, action_dim, max_action)
        self.actor_target = Actor(state_dim, action_dim, max_action)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-3)

        self.critic = Critic(state_dim, action_dim)
        self.critic_target = Critic(state_dim, action_dim)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-3)

        self.max_action = max_action

    def select_action(self, state, exploration_noise=0.1):
        state = torch.FloatTensor(state.reshape(1, -1))
        action = self.actor(state).detach().numpy().flatten()
        if exploration_noise:
            action += np.random.normal(0, exploration_noise, size=action.shape)
        return np.clip(action, 0, self.max_action)

    def train(self, replay_buffer, batch_size=64, gamma=0.99, tau=0.005):
        # Sample transitions
        state, action, reward, next_state = replay_buffer.sample(batch_size)

        # Critic update
        with torch.no_grad():
            target_q = self.critic_target(next_state, self.actor_target(next_state))
            target_q = reward + gamma * target_q
        current_q = self.critic(state, action)
        critic_loss = nn.MSELoss()(current_q, target_q)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Actor update
        actor_loss = -self.critic(state, self.actor(state)).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Soft update
        for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
        for target_param, param in zip(self.actor_target.parameters(), self.actor.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

# Replay Buffer
class ReplayBuffer:
    def __init__(self, max_size):
        self.buffer = []
        self.max_size = max_size
        self.size = 0

    def add(self, transition):
        if self.size < self.max_size:
            self.buffer.append(transition)
        else:
            self.buffer[self.size % self.max_size] = transition
        self.size += 1

    def sample(self, batch_size):
        indices = np.random.randint(0, len(self.buffer), size=batch_size)
        state, action, reward, next_state = zip(*[self.buffer[i] for i in indices])
        return (
            torch.FloatTensor(np.array(state)),
            torch.FloatTensor(np.array(action)),
            torch.FloatTensor(np.array(reward).reshape(-1, 1)),
            torch.FloatTensor(np.array(next_state)),
        )

# Training Loop
def train_ddpg():
    state_dim = 9  # State representation for 3 nodes (CPU, memory, latency)
    action_dim = 3  # Actions for each node
    max_action = 1
    replay_buffer = ReplayBuffer(max_size=10000)
    agent = DDPGAgent(state_dim, action_dim, max_action)

    num_episodes = 500
    for episode in range(num_episodes):
        # Generate initial state with random values
        state = np.random.rand(state_dim)
        
        for t in range(200):
            print(f'episode{episode}, step:{t}')
            # Select action and simulate next state
            action = agent.select_action(state)
            next_state = np.random.rand(state_dim)
            
            # Reward function: penalizes high imbalance and latency
            reward = - (
                np.abs(state[:3] - action).sum()  # Imbalance in CPU
                + np.abs(state[3:6] - action).sum()  # Imbalance in Memory
                + np.max(state[6:])  # Latency penalty
            )

            # Add transition to replay buffer and train
            replay_buffer.add((state, action, reward, next_state))
            state = next_state
            agent.train(replay_buffer)

    # Save the trained model
    os.makedirs("models", exist_ok=True)
    torch.save(agent.actor.state_dict(), "models/actor.pth")

if __name__ == "__main__":
    train_ddpg()
