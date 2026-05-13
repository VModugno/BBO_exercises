# ex3_quadruped_pympc_wrapper.py
"""
INSTRUCTIONS:
1. Clone the repository: git clone https://github.com/iit-DLSLab/Quadruped-PyMPC.git
2. Navigate into the directory and install dependencies: pip install -e .
3. Place this script in the root of the cloned repository and run it.
"""

import numpy as np
import time

# Importing from the Quadruped-PyMPC framework
from quadruped_pympc import Simulator
from quadruped_pympc.controllers.mpc.mpc_controller import MPCController
from quadruped_pympc.utils.reference_generator import ReferenceGenerator

def generate_circular_reference(t, radius=1.0, speed=0.5):
    """
    STUDENT TODO:
    Create a dynamic reference for the MPC to track.
    Return desired [x, y, yaw] velocities based on time t.
    """
    # Robot should walk in a circle. 
    # v_x = forward speed, omega_z = turning speed
    v_x = speed
    v_y = 0.0
    omega_z = speed / radius 
    
    # The reference vector typically expects: [v_x, v_y, omega_z]
    return np.array([v_x, v_y, omega_z])

if __name__ == "__main__":
    print("Initializing Quadruped-PyMPC Environment...")
    
    # 1. Initialize the PyBullet Simulator
    sim = Simulator(robot_name='go1', gui=True)
    
    # 2. Initialize the MPC Controller
    # By default, this uses the linear/convex MPC formulation for GRF optimization
    mpc = MPCController(robot=sim.robot)
    ref_gen = ReferenceGenerator(robot=sim.robot)
    
    # 3. Simulation Loop
    sim_time = 0.0
    dt = sim.dt
    
    print("Starting circular trajectory tracking...")
    try:
        for i in range(1000):
            # Get current state from simulator
            state = sim.get_state()
            
            # Generate custom velocity commands
            vel_cmd = generate_circular_reference(sim_time)
            
            # Generate full state reference over the MPC horizon
            reference_trajectory = ref_gen.compute_reference(state, vel_cmd)
            
            # Compute optimal foot placement and Ground Reaction Forces
            mpc_action = mpc.compute_action(state, reference_trajectory)
            
            # Step the physics engine
            sim.step(mpc_action)
            sim_time += dt
            
            time.sleep(dt) # Run roughly real-time for visualization
            
    except KeyboardInterrupt:
        print("Simulation stopped by user.")
