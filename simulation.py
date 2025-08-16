import simpy
import numpy as np
import torch
# Node class
class Node:
    def __init__(self, env, node_id, cpu_capacity, memory_capacity, weight=1):
        self.env = env
        self.id = node_id
        self.cpu_capacity = cpu_capacity
        self.memory_capacity = memory_capacity
        self.weight = weight
        self.cpu_used = 0
        self.memory_used = 0
        self.latency = 0
        self.resource = simpy.Resource(env, capacity=1)

    def process_workload(self, workload):
        self.cpu_used += workload["cpu_demand"]
        self.memory_used += workload["memory_demand"]
        self.latency += workload["processing_time"] * 0.1
        yield self.env.timeout(workload["processing_time"])
        self.cpu_used -= workload["cpu_demand"]
        self.memory_used -= workload["memory_demand"]

# Load Balancer class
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
            node = min(self.nodes, key=lambda x: x.resource.count)
        elif self.strategy == "weighted_least_connections":
            node = min(
                self.nodes,
                key=lambda x: (x.resource.count / x.weight) if x.weight else float("inf"),
            )
        elif self.strategy == "ddpg":
            state = np.array(
                [
                    [node.cpu_used / node.cpu_capacity, node.memory_used / node.memory_capacity, node.latency]
                    for node in self.nodes
                ]
            ).flatten()
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            action = self.ddpg_actor(state_tensor).detach().numpy().flatten()
            selected_node_index = np.argmax(action)
            node = self.nodes[selected_node_index]
        return node

    def allocate_workload(self, workload):
        node = self.select_node(workload)
        with node.resource.request() as req:
            yield req
            yield self.env.process(node.process_workload(workload))

# Simulation function
def run_simulation(strategy, num_nodes, workloads, ddpg_actor=None):
    env = simpy.Environment()
    nodes = [
        Node(env, node_id=i, cpu_capacity=100, memory_capacity=100, weight=(i + 1))
        for i in range(num_nodes)
    ]
    load_balancer = LoadBalancer(env, nodes, strategy, ddpg_actor)

    # Capture node states before simulation
    nodes_before = [{"id": n.id, "cpu_used": n.cpu_used, "memory_used": n.memory_used, "latency": n.latency} for n in nodes]

    for workload in workloads:
        env.process(load_balancer.allocate_workload(workload))
    env.run()

    # Capture node states after simulation
    nodes_after = [{"id": n.id, "cpu_used": n.cpu_used, "memory_used": n.memory_used, "latency": n.latency} for n in nodes]

    return nodes_before, nodes_after

# Metrics collection
def collect_metrics(nodes):
    avg_latency = np.mean([node["latency"] for node in nodes])
    avg_cpu_usage = np.mean([node["cpu_used"] for node in nodes])
    avg_memory_usage = np.mean([node["memory_used"] for node in nodes])
    return {
        "avg_latency": avg_latency,
        "avg_cpu_usage": avg_cpu_usage,
        "avg_memory_usage": avg_memory_usage,
    }
