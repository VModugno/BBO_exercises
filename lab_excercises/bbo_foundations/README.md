# Black-Box Optimization Labs

This repository contains the foundational laboratory exercises for understanding Black-Box Optimization. These exercises are designed to shift your mindset away from traditional gradient-based calculus and toward function evaluations, sampling, and cost-landscape exploration.

## 🛠️ Environment Setup

To ensure all scripts run smoothly without conflicting with your system Python, we will use **Conda** to manage our environment. 

### 1. Create the Conda Environment
Open your terminal (or Anaconda Prompt) and run the following command to create a new environment named `blackbox_labs` using Python 3.10:
`conda create -n blackbox_labs python=3.10 -y`

### 2. Activate the Environment
You must activate this environment every time you work on these labs:
`conda activate blackbox_labs`

### 3. Install Dependencies
These exercises rely on standard scientific computing and plotting libraries. Install them using Conda:
`conda install numpy scipy matplotlib -y`

---

## 💻 Laboratory Exercises

### Exercise 1: Escaping Local Minima (`ex1_rastrigin.py`)
Traditional gradient descent fails catastrophically when a cost landscape has multiple "fake" minimums (local minima). In this exercise, we optimize the classic **Rastrigin function**—a highly non-convex landscape designed to trap naive algorithms.

**Your Task:**
Open the script and implement the inner loops for two foundational black-box algorithms:
1. **Pure Monte Carlo (Random Shooting):** Generate random points, evaluate them, and keep the best one.
2. **The Cross-Entropy Method (CEM):** Iteratively sample a population from a Gaussian distribution, evaluate them, select the top 10% (the "elites"), and update your distribution's mean and standard deviation to focus on the successful region.

**To Run:**
`python ex1_rastrigin.py`

### Exercise 2: Black-Box Inverse Kinematics (`ex2_ik.py`)
Inverse Kinematics (IK) answers the question: *"What joint angles does my robot need to reach a specific (x, y) coordinate?"* Traditional robotics uses complex Jacobian matrices to solve this. We are going to solve it entirely without derivatives.

**Your Task:**
You are provided with the forward kinematics for a 3-DOF planar robotic arm. You must implement the `ik_cost` function. 
1. Define the cost as the squared distance between the robot's current end-effector position and the target position.
2. The script will feed your cost function into SciPy's implementation of the **Nelder-Mead** algorithm to physically move the arm to the target.
3. *(Bonus)*: Add a mathematical penalty to the cost if the solver tries to bend the joints beyond physical hardware limits (e.g., > 180 degrees).

**To Run:**
`python ex2_ik.py`

---

## 🧠 Key Takeaways
Once you complete these labs, you should understand that **you do not need gradients to solve complex robotic tasks**. As long as you can mathematically define what a "bad" state looks like (the cost function), algorithms like CEM and Nelder-Mead can iteratively search the landscape to find the optimal physical configuration.
