# ex3_robot_pd_tuning.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C

# --- 1. NON-LINEAR ROBOT SIMULATOR ---
def simulate_arm_step_response(Kp, Kd, target_angle=np.pi/2, sim_time=2.0, dt=0.01):
    """
    Simulates a 1-DOF robotic arm with gravity and friction.
    Returns the time array and the actual trajectory.
    """
    m, L, g, friction = 1.0, 1.0, 9.81, 0.5
    
    theta = 0.0      # initial position (hanging down)
    theta_dot = 0.0  # initial velocity
    
    times = np.arange(0, sim_time, dt)
    trajectory = []
    
    for t in times:
        trajectory.append(theta)
        
        # PD Control Law
        error = target_angle - theta
        tau = Kp * error - Kd * theta_dot
        
        # Physics Engine (Non-linear pendulum dynamics)
        # tau = m*L^2 * theta_ddot + friction * theta_dot + m*g*L*sin(theta)
        theta_ddot = (tau - friction * theta_dot - m * g * L * np.sin(theta)) / (m * L**2)
        
        # Euler Integration
        theta_dot += theta_ddot * dt
        theta += theta_dot * dt
        
    return times, np.array(trajectory)

# --- 2. THE BLACK-BOX COST FUNCTION (STUDENT IMPLEMENTATION) ---
def evaluate_controller(gains):
    """
    Takes [Kp, Kd] array. Runs the simulation and returns a cost.
    Cost should penalize steady-state error, overshoot, and slow rise time.
    """
    Kp, Kd = gains[0], gains[1]
    target = np.pi/2
    times, trajectory = simulate_arm_step_response(Kp, Kd, target)
    
    # ==========================================
    # STUDENT TODO:
    # Calculate a tracking cost. A good metric is ITAE 
    # (Integral of Time-weighted Absolute Error): sum( t * |target - theta| ) * dt
    # ==========================================
    
    cost = 0.0 # Replace with your cost calculation
    return cost

# --- 3. 2D BAYESIAN OPTIMIZATION ---
def ucb_2d(X_grid, gp, beta=2.0):
    mean, std = gp.predict(X_grid, return_std=True)
    return mean - beta * std

if __name__ == "__main__":
    print("Initializing Bayesian Optimization for PD Tuning...")
    # Search Space: Kp between [10, 100], Kd between [1, 20]
    # We create a 2D grid to evaluate our acquisition function
    kp_range = np.linspace(10, 100, 30)
    kd_range = np.linspace(1, 20, 30)
    KP, KD = np.meshgrid(kp_range, kd_range)
    X_grid = np.c_[KP.ravel(), KD.ravel()]
    
    # Initial random experiments
    X_train = np.array([[20.0, 5.0], [80.0, 18.0], [50.0, 2.0]])
    Y_train = np.array([evaluate_controller(x) for x in X_train]).reshape(-1, 1)
    
    kernel = C(1.0, (1e-3, 1e3)) * RBF([10.0, 5.0], (1e-2, 1e2))
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5)
    
    iterations = 10
    for i in range(iterations):
        gp.fit(X_train, Y_train)
        
        # Find best gains using Acquisition function
        acq_values = ucb_2d(X_grid, gp, beta=2.5)
        next_idx = np.argmin(acq_values)
        X_next = X_grid[next_idx].reshape(1, -1)
        Y_next = np.array([[evaluate_controller(X_next[0])]])
        
        X_train = np.vstack((X_train, X_next))
        Y_train = np.vstack((Y_train, Y_next))
        print(f"Trial {i+1}/10: Tested Kp={X_next[0][0]:.1f}, Kd={X_next[0][1]:.1f} | Cost: {Y_next[0][0]:.2f}")
        
    best_idx = np.argmin(Y_train)
    best_Kp, best_Kd = X_train[best_idx]
    print(f"\n--- OPTIMIZATION COMPLETE ---")
    print(f"Optimal Gains Found: Kp = {best_Kp:.2f}, Kd = {best_Kd:.2f}")
    
    # Plot final optimal step response
    times, traj = simulate_arm_step_response(best_Kp, best_Kd)
    plt.plot(times, traj, label=f'Optimized (Kp={best_Kp:.1f}, Kd={best_Kd:.1f})')
    plt.axhline(np.pi/2, color='r', linestyle='--', label='Target')
    plt.title("Robot Arm Step Response")
    plt.xlabel("Time (s)")
    plt.ylabel("Angle (rad)")
    plt.legend()
    plt.grid()
    plt.show()
