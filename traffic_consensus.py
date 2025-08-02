
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import networkx as nx


# Defining the Laplacian matrix
L = np.array([
    [ 2, -1, -1,  0,  0],
    [-1,  2,  0, -1,  0],
    [-1,  0,  3, -1, -1],
    [ 0, -1, -1,  3, -1],
    [ 0,  0, -1, -1,  2]
])

# Defining the consensus ODE function
def consensus_ode(t, x):
    return -L @ x

# Initial conditions
initial_conditions = [
    [10, 20, 30, 40, 50],
    [5, 15, 25, 35, 45],
    [50, 30, 20, 10, 0]
]

# Time span
t_span = (0, 10)
t_eval = np.linspace(*t_span, 100)

# Plotting 
plt.figure(figsize=(10, 6))
for idx, x0 in enumerate(initial_conditions):
    solution = solve_ivp(consensus_ode, t_span, x0, t_eval=t_eval)
    for i in range(len(x0)):
        plt.plot(solution.t, solution.y[i], label=f'Node {i+1}, Init {idx+1}' if i == 0 else "", alpha=0.7)

# Formatting
plt.xlabel('Time')
plt.ylabel('State')
plt.title('Consensus Dynamics')
plt.legend()
plt.grid(True)
plt.savefig("consensus_simulation.png", dpi=300)

# # Defining the graph
# G = nx.DiGraph()

# # Adding nodes - traffic sensors
# nodes = [1, 2, 3, 4, 5]
# G.add_nodes_from(nodes)

# # Adding edges - the connections between sensors
# edges = [
#     (1, 2), (1, 3),
#     (2, 4),
#     (3, 4), (3, 5),
#     (4, 5)
# ]
# G.add_edges_from(edges)

# labels = {1: 'x₁', 2: 'x₂', 3: 'x₃', 4: 'x₄', 5: 'x₅'}

# # Formatting
# plt.figure(figsize=(8, 6))
# pos = nx.spring_layout(G)
# nx.draw(G, pos, with_labels=True, labels=labels, node_color='skyblue', node_size=1500, edge_color='gray', font_size=15, font_weight='bold', arrowsize=20)
# # nx.draw(G, pos, with_labels=True, node_color='skyblue', node_size=1500, edge_color='gray', font_size=15, font_weight='bold')
# plt.title("Traffic Sensor Network", fontsize=20)
# plt.savefig("traffic_sensor_network.png", bbox_inches='tight')