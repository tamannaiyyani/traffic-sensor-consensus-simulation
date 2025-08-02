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

# Define the consensus ODE function with a simulated crash
def traffic_crash(t, x, crash_node=None, crash_start=5.0, crash_end=7.0):
    """
    Simulate a crash at a specific node by freezing or disrupting its state during a time period.
    
    Args:
        t: Current time (required for solve_ivp).
        x: Current state vector.
        crash_node: Node index where the crash occurs.
        crash_start: Time at which the crash begins.
        crash_end: Time at which the crash ends.
    
    Returns:
        Updated state vector with the crash applied.
    """
   
    dx = -L @ x
    
    # Simulating a crash by freezing or disrupting the state of the specified node
    if crash_node is not None and crash_start <= t <= crash_end:
        dx[crash_node] = 3 # Node 4  (0-based indexing)
    
    return dx

# Initial conditions
initial_conditions = [
    [10, 20, 30, 40, 50],
    [5, 15, 25, 35, 45],
    [50, 30, 20, 10, 0]
]

# Time span
t_span = (0, 10)
t_eval = np.linspace(*t_span, 100)

# Specifying crash details
crash_node = 3  # Simulate a crash at Node 4 (index 3)
crash_start = 5.0  # Crash begins at time t = 5
crash_end = 7.0  # Crash ends at time t = 7

# Plotting results
plt.figure(figsize=(10, 6))
for idx, x0 in enumerate(initial_conditions):
    # Solve the ODE system with the simulated crash
    solution = solve_ivp(
        lambda t, x: traffic_crash(t, x, crash_node=crash_node, crash_start=crash_start, crash_end=crash_end), 
        t_span, 
        x0, 
        t_eval=t_eval
    )
    for i in range(len(x0)):
        plt.plot(solution.t, solution.y[i], label=f'Node {i+1}, Init {idx+1}' if i == 0 else "", alpha=0.7)

# Formatting 
plt.xlabel('Time')
plt.ylabel('State with Crash')
plt.title('Consensus Dynamics with Simulated Crash at Node 4')
plt.legend()
plt.grid(True)
plt.savefig("consensus_with_crash.png", dpi=300)

