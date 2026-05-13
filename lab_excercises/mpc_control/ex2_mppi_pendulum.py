# ex2_mppi_pendulum.py
import numpy as np
import matplotlib.pyplot as plt

class PendulumMPPI:
    def __init__(self, horizon=50, num_samples=1000, lambda_=0.1, noise_std=2.0):
        self.H = horizon
        self.N = num_samples
        self.lambda_ = lambda_
        self.noise_std = noise_std
        self.u_mean = np.zeros(self.H)
        
        # Pendulum physical params
        self.m = 1.0
        self.l = 1.0
        self.g = 9.81
        self.dt = 0.05
        self.max_torque = 2.0 # Underactuated! Cannot push straight up

    def dynamics(self, states, torques):
        """Vectorized non-linear pendulum physics"""
        # states: [theta, theta_dot]
        theta = states[:, 0]
        theta_dot = states[:, 1]
        
        # Equation of motion: ml^2 * theta_ddot + mgl * sin(theta) = torque
        theta_ddot = (torques - self.m * self.g * self.l * np.sin(theta)) / (self.m * self.l**2)
        
        new_theta_dot = theta_dot + theta_ddot * self.dt
        new_theta = theta + new_theta_dot * self.dt
        
        # Normalize theta to [-pi, pi]
        new_theta = (new_theta + np.pi) % (2 * np.pi) - np.pi
        
        return np.column_stack((new_theta, new_theta_dot))

    def get_action(self, current_state):
        noise = np.random.normal(0, self.noise_std, (self.N, self.H))
        
        states = np.tile(current_state, (self.N, 1))
        costs = np.zeros(self.N)
        
        for t in range(self.H):
            action = np.clip(self.u_mean[t] + noise[:, t], -self.max_torque, self.max_torque)
            states = self.dynamics(states, action)
            
            # ==========================================
            # STUDENT TODO: IMPLEMENT PENDULUM COST
            # The goal is theta = pi (or -pi). 
            # 1. Penalize distance from pi: e.g., (cos(theta) + 1)**2
            # 2. Penalize high velocities: theta_dot**2
            # 3. Penalize high control effort
            # ==========================================
            
            # --- STUDENT CODE HERE ---
            theta_cost = (np.cos(states[:, 0]) + 1)**2 # 0 when pointing up
            vel_cost = 0.1 * states[:, 1]**2
            control_cost = 0.01 * action**2
            
            costs += theta_cost + vel_cost + control_cost
            # -------------------------
            
        # MPPI Update
        costs -= np.min(costs)
        weights = np.exp(-costs / self.lambda_)
        weights /= (np.sum(weights) + 1e-10)
        
        for t in range(self.H):
            self.u_mean[t] += np.sum(weights * noise[:, t])
            
        action = np.clip(self.u_mean[0], -self.max_torque, self.max_torque)
        self.u_mean[:-1] = self.u_mean[1:]
        self.u_mean[-1] = 0.0
        
        return action

if __name__ == "__main__":
    controller = PendulumMPPI()
    state = np.array([0.0, 0.0]) # Hanging straight down
    
    history_theta = []
    
    print("Simulating swing-up...")
    for step in range(150):
        action = controller.get_action(state)
        # We must reshape state to (1, 2) for the vectorized dynamics function
        state = controller.dynamics(state.reshape(1, 2), np.array([action]))[0]
        history_theta.append(state[0])
        
    plt.figure(figsize=(10, 4))
    plt.plot(history_theta, label="Pendulum Angle (rad)")
    plt.axhline(np.pi, color='r', linestyle='--', label="Target (Upright)")
    plt.axhline(-np.pi, color='r', linestyle='--')
    plt.title("MPPI Pendulum Swing-Up")
    plt.xlabel("Time Step")
    plt.ylabel("Angle")
    plt.legend()
    plt.show()
