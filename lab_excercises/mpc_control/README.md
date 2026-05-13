# Robotics & AI Optimization Masterclass: Laboratory Exercises

Welcome to the code repository for the Optimization Masterclass. This repository contains all the hands-on laboratory exercises for the course, transitioning from fundamental black-box heuristics to probabilistic surrogate models, and finally to advanced sampling-based Model Predictive Control (MPC).

---

## 🛠️ Environment Setup

We use **Conda** to manage our environment and dependencies to ensure cross-platform compatibility.

### 1. Create and Activate the Conda Environment
Open your terminal and run the following commands to create a fresh environment:
```bash
conda create -n optimization_masterclass python=3.10 -y
conda activate optimization_masterclass
```

### 2. Install Base Dependencies
Install the required scientific computing, machine learning, and plotting libraries for Modules A and B:
```bash
conda install numpy scipy matplotlib scikit-learn -y
```

### 3. Setup for Module C (Quadruped-PyMPC)
The final exercise requires a professional robotics research codebase. You need to clone it and install it into your active Conda environment:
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

### Module A: Heuristic Black-Box Optimization
These exercises shift your mindset away from traditional gradient-based calculus and toward function evaluations, sampling, and cost-landscape exploration.

* **Exercise 1: Escaping Local Minima (`ex1_rastrigin.py`)**
  * **Task:** Implement **Pure Monte Carlo** and the **Cross-Entropy Method (CEM)** from scratch to optimize the highly non-convex Rastrigin function.
  * **Run:** `python ex1_rastrigin.py`
* **Exercise 2: Black-Box Inverse Kinematics (`ex2_ik.py`)**
  * **Task:** Solve robotic **Inverse Kinematics (IK)** for a 3-DOF arm using Nelder-Mead and distance-based cost functions, avoiding the need to compute complex Jacobian matrices.
  * **Run:** `python ex2_ik.py`

### Module B: Gaussian Processes & Bayesian Optimization
This module transitions from pure heuristics to probabilistically modeled search, allowing us to minimize expensive hardware trials.

* **Exercise 1: GP Math from Scratch (`ex1_gp_regression.py`)**
  * **Task:** Implement the Squared Exponential (RBF) Kernel and the exact Bayesian update equations to compute a posterior distribution.
  * **Run:** `python ex1_gp_regression.py`
* **Exercise 2: The Acquisition Loop (`ex2_bayes_opt.py`)**
  * **Task:** Implement the **Lower Confidence Bound (LCB)** acquisition function to balance exploration (high uncertainty) and exploitation (low mean cost) on an expensive objective function.
  * **Run:** `python ex2_bayes_opt.py`
* **Exercise 3: Data-Driven PD Tuning (`ex3_robot_pd_tuning.py`)**
  * **Task:** Apply Bayesian Optimization to automatically tune the Proportional ($K_p$) and Derivative ($K_d$) gains of a simulated non-linear robotic pendulum using the ITAE cost metric in under 15 trials.
  * **Run:** `python ex3_robot_pd_tuning.py`

### Module C: Model Predictive Path Integral (MPPI) Control
In this final module, we apply heavily parameterized, sampling-based Model Predictive Control to dynamic systems.

* **Exercise 1: Kinematic MPPI (`ex1_mppi_obstacle.py`)**
  * **Task:** Implement the core MPPI exponential (Softmax) weighting loop to navigate a 2D point mass around a circular obstacle using 1,000 parallel trajectory rollouts.
  * **Run:** `python ex1_mppi_obstacle.py`
* **Exercise 2: Non-Linear Dynamic MPPI (`ex2_mppi_pendulum.py`)**
  * **Task:** Control an underactuated inverted pendulum by formulating a custom cost function and tuning the temperature ($\lambda$) parameter to successfully swing the pendulum upright.
  * **Run:** `python ex2_mppi_pendulum.py`
* **Exercise 3: Quadruped-PyMPC Integration (`ex3_quadruped_pympc_wrapper.py`)**
  * **Task:** Transition to a state-of-the-art Quadruped locomotion framework. Write a wrapper script that commands the robot into a continuous banking turn, observing how the optimizer dynamically adjusts Ground Reaction Forces (GRFs) and footholds.
  * **Run:** `python ex3_quadruped_pympc_wrapper.py` (Must be run inside or alongside the `Quadruped-PyMPC` directory).

---

## 🧠 Core Learning Outcomes
By completing these modules, you will be able to:
1. Formulate complex robotic tasks as objective cost functions.
2. Select and deploy the appropriate derivative-free solver based on landscape condition and time constraints.
3. Build probabilistic surrogate models to represent uncertainty in physical systems.
4. Program real-time Active Learning agents and sampling-based MPC controllers to drive highly non-linear, constrained hardware.
