# ex3_quadruped_mppi.py
"""
INSTRUCTIONS:
1. Clone the repository: git clone https://github.com/iit-DLSLab/Quadruped-PyMPC.git
2. Navigate into the directory and install dependencies: pip install -e .
3. Place this script in the root of the cloned repository and run it.
"""

import numpy as np
import time

from quadruped_pympc import Simulator
from quadruped_pympc.utils.reference_generator import ReferenceGenerator
# IMPORTANT: We now import the Sampling-Based Solver (MPPI) instead of the Convex MPC
from quadruped_pympc.controllers.sampling.sbs_controller import SBSController 

def generate_circular_reference(t, radius=1.0, speed=0.5):
    """
    Command the robot to walk in a continuous circle.
    """
    v_x = speed
    v_y = 0.0
    omega_z = speed / radius 
    return np.array([v_x, v_y, omega_z])

if __name__ == "__main__":
    print("Initializing Quadruped Environment with MPPI...")
    
    sim = Simulator(robot_name='go1', gui=True)
    ref_gen = ReferenceGenerator(robot=sim.robot)
    
    # ==========================================
    # STUDENT TODO: CONFIGURE MPPI PARAMETERS
    # The Sampling-Based Solver (MPPI) requires specific tuning.
    # 1. Set the number of rollouts (N) to a high number (e.g., 5000) to utilize GPU parallelism.
    # 2. Set the Temperature (lambda_). If too high -> random walk. If too low -> greedy collapse.
    # 3. Define the exploration noise standard deviation for the Ground Reaction Forces.
    # ==========================================
    
    mppi_config = {
        "num_rollouts": 0,       # STUDENT TODO: Set N
        "lambda_temperature": 0.0, # STUDENT TODO: Tune Lambda
        "noise_std": 0.0         # STUDENT TODO: Set exploration noise
    }
    
    # Initialize the MPPI (Sampling-Based) Controller
    mppi = SBSController(robot=sim.robot, config=mppi_config)
    
    sim_time = 0.0
    dt = sim.dt
    
    print("Starting MPPI tracking loop (Rolling out trajectories)...")
    try:
        for i in range(1000):
            state = sim.get_state()
            vel_cmd = generate_circular_reference(sim_time)
            reference_trajectory = ref_gen.compute_reference(state, vel_cmd)
            
            # This now computes the action by exponentiating the costs of N rollouts!
            mppi_action = mppi.compute_action(state, reference_trajectory)
            
            sim.step(mppi_action)
            sim_time += dt
            
            time.sleep(dt) 
            
    except KeyboardInterrupt:
        print("Simulation stopped by user.")
