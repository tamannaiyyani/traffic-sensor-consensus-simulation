import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import networkx as nx



# Define the Laplacian matrix
L = np.array([
    [ 2, -1, -1,  0,  0],
    [-1,  2,  0, -1,  0],
    [-1,  0,  3, -1, -1],
    [ 0, -1, -1,  3, -1],
    [ 0,  0, -1, -1,  2]
])

# # Define the consensus ODE function
# def consensus_ode(t, x):
#     return -L @ x

#### Adding noise ####

# Define the consensus ODE function with Gaussian white noise
def traffic_noise(t, x, node_noise=None):
    """
    Add Gaussian white noise to specific nodes during the update process.
    
    Args:
        t: Current time (required for solve_ivp).
        x: Current state vector.
        node_noise: Dictionary where keys are node indices and values are the noise standard deviations for that node.
    
    Returns:
        Updated state vector with noise applied.
    """
    noise = np.zeros_like(x)  # Starting with zero noise
    if node_noise:
        for node, noise_std in node_noise.items():
            noise[node] += np.random.normal(0, noise_std)  # Adding Gaussian noise to specific nodes
    return -L @ x + noise  # Adding the noise to the state update


# Initial conditions
initial_conditions = [
    [10, 20, 30, 40, 50],
    [5, 15, 25, 35, 45],
    [50, 30, 20, 10, 0]
]


# Time span
t_span = (0, 10)
t_eval = np.linspace(*t_span, 100)

# Define noise for specific nodes
node_noise = {3: 1.0, 4: 0.5}  # Adding noise with standard deviation 1.0 to Node 3 and 5 


# Plot results
plt.figure(figsize=(10, 6))
for idx, x0 in enumerate(initial_conditions):
    solution = solve_ivp( lambda t, x: traffic_noise(t, x, node_noise), t_span, x0, t_eval=t_eval)
    for i in range(len(x0)):
        plt.plot(solution.t, solution.y[i], label=f'Node {i+1}, Init {idx+1}' if i == 0 else "", alpha=0.7)

# Plot settings
plt.xlabel('Time')
plt.ylabel('State with Noise')
plt.title('Consensus Dynamics with Gaussian White Noise on Specific Nodes')
plt.legend()
plt.grid(True)
plt.savefig("scratch_traffic_noise.png", dpi=300)
