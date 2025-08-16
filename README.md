
# ☁️ AI-Driven Load Balancer for Cloud Computing Environments

## 📘 Overview

This project presents a **Deep Reinforcement Learning (DRL)** approach to intelligent load balancing across a 5-node cloud cluster. The core algorithm is based on **Deep Deterministic Policy Gradient (DDPG)**, enabling continuous control for workload distribution in dynamic cloud environments.

---

## 🚀 Key Highlights

- 📌 **Model**: Deep Deterministic Policy Gradient (DDPG)
- ⚙️ **Goal**: Optimize load balancing by minimizing memory usage and energy consumption
- 📉 **Result**: 
  - 🔹 14% lower memory usage
  - 🔹 15% reduction in energy consumption
  - 🔹 Outperforms traditional heuristic-based load balancers

---

## 🧰 Technologies Used

- 🐍 Python
- 🔢 TensorFlow
- 🐳 Docker
- ☁️ AWS EC2

---

## 📂 File Structure

```
├── __pycache__/             # Python bytecode cache
├── models/                  # Contains DDPG actor & critic models
│   └── actor.pth            # Pre-trained actor network
├── templates/               # HTML templates (if any web interface)
├── ddpg_model.py            # DDPG agent implementation
├── interface.py             # Interface code for cloud environment
├── simulation.py            # Simulation environment for load balancing
├── README.md                # Project documentation
```

---

## ⚙️ How to Run

1. Clone the repository:
```bash
git clone https://github.com/your-username/cloud-load-balancer.git
cd cloud-load-balancer
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. Train or load the model:
```bash
python ddpg_model.py
```

4. Run the simulation:
```bash
python simulation.py
```

5. (Optional) Launch interface:
```bash
python interface.py
```

---

## 📊 Performance Metrics

- **Memory Usage**: 14% less than heuristic methods
- **Energy Efficiency**: 15% improvement
- **Load Distribution Accuracy**: Improved SLA compliance and latency balance

---

## 🏫 Author

- **Vijay Gosu**  
- **Amrita Vishwa Vidyapeetham**  
- 2025

---

## 📄 License

This project is open for academic and research use only.
