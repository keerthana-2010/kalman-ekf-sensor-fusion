# Kalman Filter & Extended Kalman Filter(LiDAR + Camera Sensor Fusion)

This project implements two levels of sensor fusion:

1. **1D Kalman Filter** — single noisy sensor, straight-line tracking
2. **2D Extended Kalman Filter (EKF)** — fusing a camera (linear) and LiDAR (nonlinear) in 2D space

The motivation came from my research project at TH OWL on robust LiDAR-camera fusion for autonomous navigation. I wanted to understand the math underneath the dSPACE RTMaps pipeline rather than just configuring tools.

---

## Why this matters in autonomous driving

An autonomous vehicle has multiple sensors — camera, LiDAR, radar — each measuring the world differently and each with its own noise characteristics. No single sensor is perfectly reliable, especially under rain, fog, or low light. The Kalman filter gives us a principled, mathematically optimal way to combine imperfect sensor readings into a single best estimate of the vehicle's true state.

---

## Part 1 — 1D Kalman Filter

### The problem

A car moves in a straight line at constant velocity. We have one sensor (camera) that measures position but adds random noise to every reading. How do we recover the true position?

### The idea

At every timestep we do two things:

**Predict** — use physics to guess where the car should be now based on where it was and how fast it was moving:

```
x_predicted = x + v * dt
```

Our uncertainty grows a little during this step because predictions drift over time:

```
P = P + Q
```

where P is our current uncertainty and Q is how much we distrust our motion model.

**Update** — a noisy sensor reading arrives. We blend it with our prediction. How much we trust the sensor vs our prediction depends on the Kalman Gain:

```
K = P / (P + R)
```

where R is the sensor's noise variance. If the sensor is reliable, K is large and we pull our estimate toward the measurement. If the sensor is noisy, K stays small and we trust our prediction more.

Then we correct the estimate:

```
x = x + K * (z - x)
```

And uncertainty shrinks because new information arrived:

```
P = (1 - K) * P
```

This predict-update loop repeats every timestep. Over time the filter converges to track the true position closely even though every individual measurement is noisy.

---

## Part 2 — Extended Kalman Filter (EKF) with LiDAR + Camera

### Why we need EKF

The basic Kalman filter assumes all sensor measurements are linear functions of the state — meaning you can write them as a simple matrix multiplication `z = H * x`. Camera position measurements satisfy this. LiDAR does not.

Real LiDAR measures range (distance to object) and bearing (angle), not x,y directly:

```
range   = sqrt(x² + y²)
bearing = arctan(y / x)
```

These are nonlinear functions. You cannot write them as `H * x` for a fixed matrix H. This is where the Extended Kalman Filter comes in — it linearises the nonlinear measurement function at each timestep using a **Jacobian matrix**.

### State vector

We now track four things at once:

```
x_state = [x, y, vx, vy]
```

position in x and y, and velocity in both directions.

### Prediction step (same idea, now in matrix form)

The motion model assumes constant velocity:

```
x = F * x
```

where F is the state transition matrix:

```
F = [[1, 0, dt, 0],
     [0, 1,  0, dt],
     [0, 0,  1,  0],
     [0, 0,  0,  1]]
```

Uncertainty update:

```
P = F * P * F^T + Q
```

### Camera update (linear)

Camera measures x and y directly so the measurement matrix is straightforward:

```
H_cam = [[1, 0, 0, 0],
         [0, 1, 0, 0]]
```

Standard Kalman equations apply:

```
y = z - H_cam * x          # measurement error
S = H_cam * P * H_cam^T + R_cam
K = P * H_cam^T * S^-1     # kalman gain
x = x + K * y
P = (I - K * H_cam) * P
```

### LiDAR update (nonlinear — the EKF part)

LiDAR gives range and bearing. From our current state estimate we compute what the LiDAR *should* be reading:

```
h(x) = [sqrt(px² + py²),
        arctan(py / px)]
```

The measurement error is:

```
y = z_lidar - h(x)
```

Because h(x) is nonlinear we cannot use a fixed H matrix. Instead we compute the **Jacobian** of h(x) — the matrix of partial derivatives that tells us how small changes in x and y affect the range and bearing readings:

```
H_lidar = [[px/sqrt(r²),  py/sqrt(r²),  0, 0],
           [-py/r²,        px/r²,        0, 0]]
```

where r² = px² + py².

This Jacobian is recalculated at every timestep because it depends on the current position estimate. Everything else follows the same Kalman gain and update equations as before:

```
S = H_lidar * P * H_lidar^T + R_lidar
K = P * H_lidar^T * S^-1
x = x + K * y
P = (I - K * H_lidar) * P
```
---

## One-line summary

The Kalman Filter blends noisy sensor measurements with a physics-based prediction using uncertainty as the weight. The EKF extends this to nonlinear sensors like LiDAR by locally linearising the measurement function at each step using a Jacobian —making it applicable to real-world autonomous driving perception pipelines.
