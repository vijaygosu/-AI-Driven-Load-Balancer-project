import numpy as np
import torch
import torch.nn as nn
import simpy
import matplotlib.pyplot as plt

# Node class representing resources
class Node:
    def __init__(self, env, node_id, cpu_capacity, memory_capacity, weight=1):
        self.env = env
        self.id = node_id
        self.cpu_capacity = cpu_capacity
        self.memory_capacity = memory_capacity
        self.cpu_used = 0
        self.memory_used = 0
        self.latency = 0
        self.weight = weight

    def process_workload(self, workload):
        if workload["cpu_demand"] > self.cpu_capacity or workload["memory_demand"] > self.memory_capacity:
            raise ValueError(f"Node {self.id}: Workload demand exceeds node capacity.")
        
        # Debug: Before processing
        print(f"Node {self.id}: Before Processing - CPU Used: {self.cpu_used}, Memory Used: {self.memory_used}")
        
        self.cpu_used += workload["cpu_demand"]
        self.memory_used += workload["memory_demand"]
        self.latency += workload["processing_time"] * 0.1
        
        yield self.env.timeout(workload["processing_time"])
        
        # Debug: After processing
        self.cpu_used = max(0, self.cpu_used - workload["cpu_demand"])
        self.memory_used = max(0, self.memory_used - workload["memory_demand"])
        print(f"Node {self.id}: After Processing - CPU Used: {self.cpu_used}, Memory Used: {self.memory_used}")

    def reset_metrics(self):
        self.cpu_used = 0
        self.memory_used = 0
        self.latency = 0

# Load Balancer class for strategy implementation
class LoadBalancer:
    def __init__(self, env, nodes, strategy, ddpg_actor=None):
        self.env = env
        self.nodes = nodes
        self.strategy = strategy
        self.ddpg_actor = ddpg_actor
        self.current_node_index = 0  # For Round Robin

    def select_node(self, workload):
        if self.strategy == "round_robin":
            node = self.nodes[self.current_node_index]
            self.current_node_index = (self.current_node_index + 1) % len(self.nodes)
        elif self.strategy == "least_connections":
            node = min(self.nodes, key=lambda x: x.cpu_used)
        elif self.strategy == "ddpg":
            state = np.array(
                [
                    [node.cpu_used / node.cpu_capacity, node.memory_used / node.memory_capacity, node.latency]
                    for node in self.nodes
                ]
            ).flatten()
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            action_probs = self.ddpg_actor(state_tensor).detach().numpy().flatten()
            print(f"DDPG Action Probabilities: {action_probs}")  # Debugging output
            selected_node_index = np.argmax(action_probs)
            node = self.nodes[selected_node_index]
        return node

    def allocate_workload(self, workload):
        node = self.select_node(workload)
        yield self.env.process(node.process_workload(workload))

# Actor Model for DDPG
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

# Simulation function
def run_simulation(strategy, num_nodes, workloads, ddpg_actor=None):
    env = simpy.Environment()
    nodes = [
        Node(env, node_id=i, cpu_capacity=1e6, memory_capacity=1e9, weight=(i + 1))  # Example: 1M CPU cycles, 1GB memory
        for i in range(num_nodes)
    ]
    load_balancer = LoadBalancer(env, nodes, strategy, ddpg_actor)
    for workload in workloads:
        env.process(load_balancer.allocate_workload(workload))
    env.run()
    return nodes

# Metrics collection
def collect_metrics(nodes):
    avg_cpu_usage = np.mean([node.cpu_used for node in nodes])
    avg_memory_usage = np.mean([node.memory_used for node in nodes])
    avg_latency = np.mean([node.latency for node in nodes])
    total_energy_consumption = np.sum([node.cpu_used * 0.5 + node.memory_used * 0.3 for node in nodes])
    return avg_cpu_usage, avg_memory_usage, avg_latency, total_energy_consumption

# Generate workloads
def generate_workloads(num_workloads):
    return [
        {
            "cpu_demand": np.random.uniform(1e4, 4e4),  # in CPU cycles
            "memory_demand": np.random.uniform(1e7, 3e7),  # in bytes
            "processing_time": np.random.uniform(1, 5),  # in milliseconds
        }
        for _ in range(num_workloads)
    ]

# Visualization
def plot_comparison(results):
    strategies = results.keys()
    metrics = ["Average CPU Usage (Cycles)", "Average Memory Usage (Bytes)", "Average Latency (ms)", "Total Energy Consumption"]

    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    for i, metric in enumerate(metrics):
        values = [results[strategy][i] for strategy in strategies]
        axes[i].bar(strategies, values, color=["blue", "orange", "green"])
        axes[i].set_title(metric, fontsize=14, fontweight="bold")
        axes[i].set_ylabel("Value", fontsize=12)
        axes[i].set_xlabel("Strategy", fontsize=12)
        axes[i].grid(axis="y", linestyle="--", alpha=0.7)

    plt.tight_layout()
    plt.suptitle("Load Balancing Strategy Comparison", fontsize=16, fontweight="bold", y=1.02)
    plt.show()

if __name__ == "__main__":
    # Load DDPG actor model
    state_dim = 3 * 3  # Assuming 3 nodes, each contributing CPU, memory, and latency
    action_dim = 3
    max_action = 1.0

    ddpg_actor = Actor(state_dim, action_dim, max_action)
    ddpg_actor.load_state_dict(torch.load("actor.pth"))
    ddpg_actor.eval()

    # Simulation parameters
    num_nodes = 3
    num_workloads = 100
    workloads = generate_workloads(num_workloads)
    strategies = ["round_robin", "least_connections", "ddpg"]

    # Results collection
    results = {}
    for strategy in strategies:
        nodes = run_simulation(strategy, num_nodes, workloads, ddpg_actor if strategy == "ddpg" else None)
        avg_cpu, avg_memory, avg_latency, total_energy = collect_metrics(nodes)
        results[strategy] = (avg_cpu, avg_memory, avg_latency, total_energy)

    # Print and plot results
    print("\n=== Load Balancing Strategy Comparison ===\n")
    for strategy, metrics in results.items():
        print(f"Strategy: {strategy.capitalize()}")
        print(f"  Average CPU Usage (Cycles): {metrics[0]}")
        print(f"  Average Memory Usage (Bytes): {metrics[1]}")
        print(f"  Average Latency (ms): {metrics[2]:.2f}")
        print(f"  Total Energy Consumption: {metrics[3]}\n")

    plot_comparison(results)
