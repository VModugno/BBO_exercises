# Model Predictive Path Integral (MPPI) Control Labs

This repository contains three hands-on laboratory exercises focused on sampling-based Model Predictive Control (MPC). You will start by building a vectorized MPPI algorithm from scratch in NumPy to understand its core probability-weighted mechanics, and conclude by integrating your knowledge into a state-of-the-art quadruped locomotion framework.

---

## 🛠️ Environment Setup

We use **Conda** to manage our environment and dependencies.

### 1. Create and Activate the Conda Environment
Open your terminal and create a fresh environment:
```bash
conda create -n mppi_labs python=3.10 -y
conda activate mppi_labs
```

### 2. Install Base Dependencies (For Exercises 1 & 2)
Install the required scientific computing and plotting libraries:
```bash
conda install numpy scipy matplotlib -y
```

### 3. Setup Quadruped-PyMPC (For Exercise 3)
The final exercise utilizes a professional robotics research codebase. Clone it and install it into your active environment:
```bash
# Clone the repository
git clone [https://github.com/iit-DLSLab/Quadruped-PyMPC.git](https://github.com/iit-DLSLab/Quadruped-PyMPC.git)

# Navigate into the folder
cd Quadruped-PyMPC

# Install the package and its specific dependencies in editable mode
pip install -e .

# Return to your main lab folder
cd ..
```

---

## 💻 Laboratory Exercises

### Exercise 1: Kinematic MPPI (`ex1_mppi_obstacle.py`)
**Concept:** Understanding the core MPPI exponential (Softmax) weighting loop.
* **Task:** You will simulate 1,000 parallel trajectories for a 2D point mass. You must complete the `get_action` function by calculating the exponential weights for the evaluated trajectory costs, and using those weights to update the nominal action sequence.
* **Run:** `python ex1_mppi_obstacle.py`

### Exercise 2: Non-Linear Dynamic MPPI (`ex2_mppi_pendulum.py`)
**Concept:** MPPI thrives when equations of motion are highly non-linear or when gradients vanish/explode. 
* **Task:** You are given the non-linear physics of an underactuated inverted pendulum. You must implement a cost function in `get_action` that penalizes being away from the upright position while conserving control effort. You will also need to tune the `lambda_` (temperature) and `noise_std` parameters to successfully swing the pendulum up.
* **Run:** `python ex2_mppi_pendulum.py`

### Exercise 3: Quadruped-PyMPC Integration (`ex3_quadruped_pympc_wrapper.py`)
**Concept:** Transitioning from toy environments to a professional robotics codebase.
* **Task:** Place `ex3_quadruped_pympc_wrapper.py` in the root of the cloned `Quadruped-PyMPC` repository (or ensure it is in your Python path). You need to modify the `generate_circular_reference` function to command the robot into a continuous banking turn (e.g., providing a forward velocity and a yaw rate). Observe how the optimization-based MPC automatically adjusts Ground Reaction Forces (GRF) and footholds to prevent the robot from falling over.
* **Run:** `python ex3_quadruped_pympc_wrapper.py`
