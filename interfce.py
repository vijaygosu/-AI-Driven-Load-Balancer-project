from flask import Flask, render_template, request, jsonify
from simulation import run_simulation, collect_metrics
from ddpg_model import Actor
import torch

# Flask app setup
app = Flask(__name__)

# Load the trained DDPG actor model
state_dim = 9  # 3 attributes (CPU, Memory, Latency) for 3 nodes
action_dim = 3
max_action = 1.0

# Initialize the Actor model
ddpg_actor = Actor(state_dim, action_dim, max_action)
ddpg_actor.load_state_dict(torch.load("actor.pth"))
ddpg_actor.eval()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/simulate", methods=["POST"])
def simulate():
    data = request.get_json()
    strategy = data["strategy"]
    workloads = data["workloads"]

    # Parse workloads into the appropriate format
    formatted_workloads = [
        {"cpu_demand": w[0], "memory_demand": w[1], "processing_time": w[2]}
        for w in workloads
    ]

    # Run the simulation
    nodes_before, nodes_after = run_simulation(
        strategy, num_nodes=3, workloads=formatted_workloads, ddpg_actor=ddpg_actor if strategy == "ddpg" else None
    )

    # Collect metrics
    metrics_before = collect_metrics(nodes_before)
    metrics_after = collect_metrics(nodes_after)

    # Prepare the response
    response = {
        "nodes_before": nodes_before,
        "nodes_after": nodes_after,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
    }
    return jsonify(response)

if __name__ == "__main__":
    app.run(debug=True)
