# ex1_mppi_obstacle.py
import numpy as np
import matplotlib.pyplot as plt

class MPPIController:
    def __init__(self, horizon=30, num_samples=500, lambda_=1.0, noise_std=0.2):
        self.H = horizon
        self.N = num_samples
        self.lambda_ = lambda_
        self.noise_std = noise_std
        # Action space: [vx, vy]
        self.u_mean = np.zeros((self.H, 2)) 

    def dynamics(self, state, action, dt=0.1):
        """Simple 2D kinematic point mass"""
        return state + action * dt

    def rollout(self, start_state, noise):
        """
        Rolls out N trajectories in parallel.
        noise shape: (N, H, 2)
        Returns states shape: (N, H, 2)
        """
        states = np.zeros((self.N, self.H, 2))
        current_state = np.tile(start_state, (self.N, 1))
        
        for t in range(self.H):
            action = self.u_mean[t] + noise[:, t, :]
            # Clip actions to max velocity
            action = np.clip(action, -1.5, 1.5) 
            current_state = self.dynamics(current_state, action)
            states[:, t, :] = current_state
            
        return states

    def compute_costs(self, states, target, obstacle):
        """
        Evaluates the cost of each trajectory.
        """
        costs = np.zeros(self.N)
        
        for t in range(self.H):
            # Distance to target cost
            dist_to_target = np.linalg.norm(states[:, t, :] - target, axis=1)
            costs += dist_to_target
            
            # Obstacle avoidance penalty
            dist_to_obs = np.linalg.norm(states[:, t, :] - obstacle[:2], axis=1)
            collision_mask = dist_to_obs < obstacle[2]
            costs[collision_mask] += 1000.0 # Huge penalty for collision
            
        # Terminal cost (heavy weight on final distance)
        costs += 10.0 * np.linalg.norm(states[:, -1, :] - target, axis=1)
        return costs

    def get_action(self, current_state, target, obstacle):
        # 1. Sample noise trajectories
        noise = np.random.normal(0, self.noise_std, (self.N, self.H, 2))
        
        # 2. Simulate forward
        states = self.rollout(current_state, noise)
        
        # 3. Compute costs
        costs = self.compute_costs(states, target, obstacle)
        
        # ==========================================
        # STUDENT TODO: IMPLEMENT MPPI UPDATE
        # 1. Subtract the minimum cost for numerical stability: costs = costs - min(costs)
        # 2. Compute weights: weights = exp(-costs / lambda_)
        # 3. Normalize weights: weights = weights / sum(weights)
        # 4. Update u_mean: u_mean = u_mean + sum(weights * noise) 
        # ==========================================
        
        # --- STUDENT CODE HERE ---
        costs -= np.min(costs)
        weights = np.exp(-costs / self.lambda_)
        weights /= np.sum(weights)
        
        for t in range(self.H):
            self.u_mean[t] += np.sum(weights[:, np.newaxis] * noise[:, t, :], axis=0)
        # -------------------------
        
        action = self.u_mean[0].copy()
        
        # 4. Shift mean sequence forward for the receding horizon
        self.u_mean[:-1] = self.u_mean[1:]
        self.u_mean[-1] = 0.0
        
        return action, states, weights

if __name__ == "__main__":
    controller = MPPIController(horizon=40, num_samples=1000, lambda_=0.5, noise_std=0.5)
    
    state = np.array([0.0, 0.0])
    target = np.array([5.0, 5.0])
    obstacle = np.array([2.5, 2.5, 1.0]) # x, y, radius
    
    trajectory = [state]
    plt.ion()
    fig, ax = plt.subplots(figsize=(8,8))
    
    for step in range(100):
        action, rollouts, weights = controller.get_action(state, target, obstacle)
        state = controller.dynamics(state, action)
        trajectory.append(state.copy())
        
        # Visualization
        ax.clear()
        ax.set_xlim(-1, 6)
        ax.set_ylim(-1, 6)
        
        # Plot obstacle
        circle = plt.Circle((obstacle[0], obstacle[1]), obstacle[2], color='r', alpha=0.5)
        ax.add_patch(circle)
        
        # Plot rollouts (alpha based on weight)
        for i in range(0, controller.N, 10): 
            ax.plot(rollouts[i, :, 0], rollouts[i, :, 1], 'g-', alpha=min(1.0, weights[i]*100))
            
        # Plot path and target
        traj_arr = np.array(trajectory)
        ax.plot(traj_arr[:, 0], traj_arr[:, 1], 'b-o', linewidth=2, label="Robot Path")
        ax.plot(target[0], target[1], 'k*', markersize=15, label="Target")
        
        ax.legend()
        ax.set_title(f"MPPI Step {step}")
        plt.pause(0.05)
        
        if np.linalg.norm(state - target) < 0.2:
            print("Target Reached!")
            break
            
    plt.ioff()
    plt.show()
