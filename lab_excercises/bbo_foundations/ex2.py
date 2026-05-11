import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# --- 1. THE ROBOT KINEMATICS ---
def forward_kinematics(theta, link_lengths):
    """
    Given joint angles (theta), compute the (x, y) positions of all joints 
    and the end-effector for a planar arm.
    """
    x, y = [0], [0] # Base is at origin
    current_angle = 0
    
    for i in range(len(theta)):
        current_angle += theta[i]
        x.append(x[-1] + link_lengths[i] * np.cos(current_angle))
        y.append(y[-1] + link_lengths[i] * np.sin(current_angle))
        
    return x, y

# --- 2. THE BLACK-BOX COST FUNCTION (STUDENT IMPLEMENTATION) ---
def ik_cost(theta, target_x, target_y, link_lengths):
    """
    Evaluate how 'bad' a specific joint configuration is.
    """
    # ==========================================
    # STUDENT TODO:
    # 1. Use `forward_kinematics` to find the end-effector (x, y)
    # 2. Calculate the squared Euclidean distance between the end-effector and the target
    # 3. (Bonus) Add a harsh penalty if any angle in `theta` exceeds physical limits (-180 to 180 degrees)
    # ==========================================
    
    # Your code here...
    return 0.0 # Replace with actual cost

# --- 3. VISUALIZATION AND TESTING ---
def plot_arm(theta, target, link_lengths):
    x, y = forward_kinematics(theta, link_lengths)
    plt.figure(figsize=(6,6))
    plt.plot(x, y, '-o', linewidth=4, markersize=10, label='Robot Arm')
    plt.plot(target[0], target[1], 'r*', markersize=15, label='Target')
    plt.xlim(-sum(link_lengths), sum(link_lengths))
    plt.ylim(-sum(link_lengths), sum(link_lengths))
    plt.grid(True)
    plt.legend()
    plt.title("Black-Box Inverse Kinematics Solution")
    plt.show()

if __name__ == "__main__":
    links = [2.0, 1.5, 1.0]
    target_pos = [1.5, 2.5]
    
    # Initial random guess
    initial_theta = [0.0, 0.0, 0.0]
    
    print("Running Black-Box Solver (Nelder-Mead)...")
    # We pass the target and link_lengths as extra arguments to the cost function
    result = minimize(ik_cost, initial_theta, args=(target_pos[0], target_pos[1], links), method='Nelder-Mead')
    
    best_theta = result.x
    print(f"Optimal Joint Angles: {np.degrees(best_theta)} degrees")
    print(f"Final Distance Error: {result.fun:.4f}")
    
    # Uncomment to see the result once implemented!
    # plot_arm(best_theta, target_pos, links)
