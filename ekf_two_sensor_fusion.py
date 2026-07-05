import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# noise levels for each sensor — tuned to reflect real-world behaviour
camera_noise_std = 1.5    # camera is noisier, especially in position
lidar_range_noise = 0.3   # lidar is much better at measuring distance
lidar_bearing_noise = 0.05

# 2D ground truth — car moving mostly in x with a slight y drift
dt = 0.1
timesteps = 100
true_vx = 2.0
true_vy = 0.5

true_x = np.array([true_vx * dt * i for i in range(timesteps)])
true_y = np.array([true_vy * dt * i for i in range(timesteps)])

# camera sees x,y position directly but with a lot of noise
cam_x = true_x + np.random.normal(0, camera_noise_std, timesteps)
cam_y = true_y + np.random.normal(0, camera_noise_std, timesteps)

# lidar doesn't give x,y directly — it measures range and bearing
# this nonlinear measurement is exactly why we need an EKF instead of a basic KF
true_range   = np.sqrt(true_x**2 + true_y**2)
true_bearing = np.arctan2(true_y, true_x)

lidar_range   = true_range   + np.random.normal(0, lidar_range_noise, timesteps)
lidar_bearing = true_bearing + np.random.normal(0, lidar_bearing_noise, timesteps)

print("True position step 10: x={}, y={}".format(
    round(true_x[10], 3), round(true_y[10], 3)))
print("Camera step 10: x={}, y={}".format(
    round(cam_x[10], 3), round(cam_y[10], 3)))
print("LiDAR range step 10:", round(lidar_range[10], 3))
print("LiDAR bearing step 10:", round(lidar_bearing[10], 3))

# --- EKF initialisation ---
# state is [x, y, vx, vy] — we track position and velocity together
x_est = np.array([[0.0],
                  [0.0],
                  [2.0],
                  [0.5]])

P = np.eye(4) * 1.0  # start fairly uncertain

# constant velocity motion model
F = np.array([[1, 0, dt, 0],
              [0, 1, 0, dt],
              [0, 0, 1,  0],
              [0, 0, 0,  1]])

Q = np.eye(4) * 0.01  # small process noise — we trust the motion model

# camera directly observes x and y so its measurement matrix is straightforward
H_cam = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]])

R_cam   = np.eye(2) * camera_noise_std**2
R_lidar = np.array([[lidar_range_noise**2, 0],
                    [0, lidar_bearing_noise**2]])

estimates_x = []
estimates_y = []

# --- EKF predict and update loop ---
for i in range(timesteps):

    # predict next state using motion model
    x_est = F @ x_est
    P = F @ P @ F.T + Q

    # camera update — linear so standard kalman equations apply
    z_cam = np.array([[cam_x[i]], [cam_y[i]]])
    y_cam = z_cam - H_cam @ x_est
    S_cam = H_cam @ P @ H_cam.T + R_cam
    K_cam = P @ H_cam.T @ np.linalg.inv(S_cam)
    x_est = x_est + K_cam @ y_cam
    P = (np.eye(4) - K_cam @ H_cam) @ P

    # lidar update — nonlinear measurement so we linearise using the Jacobian
    px, py = x_est[0, 0], x_est[1, 0]

    # predicted measurement from current state estimate
    pred_range   = np.sqrt(px**2 + py**2)
    pred_bearing = np.arctan2(py, px)
    h_x = np.array([[pred_range], [pred_bearing]])

    # jacobian of h(x) — first-order linearisation around current estimate
    # this is the core of what makes EKF different from a standard KF
    r2 = px**2 + py**2
    H_lidar = np.array([
        [ px/np.sqrt(r2),  py/np.sqrt(r2), 0, 0],
        [-py/r2,            px/r2,          0, 0]
    ])

    z_lid = np.array([[lidar_range[i]], [lidar_bearing[i]]])
    y_lid = z_lid - h_x
    S_lid = H_lidar @ P @ H_lidar.T + R_lidar
    K_lid = P @ H_lidar.T @ np.linalg.inv(S_lid)
    x_est = x_est + K_lid @ y_lid
    P = (np.eye(4) - K_lid @ H_lidar) @ P

    estimates_x.append(x_est[0, 0])
    estimates_y.append(x_est[1, 0])

estimates_x = np.array(estimates_x)
estimates_y = np.array(estimates_y)
print("EKF done. First 5 x estimates:", estimates_x[:5].round(3))

# plot x and y separately to clearly show fusion quality in each axis
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(true_x, label='Ground Truth', color='green', linewidth=2)
ax1.plot(cam_x, label='Camera (noisy)', color='orange',
         alpha=0.4, linestyle='dotted')
ax1.plot(estimates_x, label='EKF Fused Estimate', color='blue', linewidth=2)
ax1.set_title('EKF — X Position')
ax1.set_xlabel('Timestep')
ax1.set_ylabel('Position (metres)')
ax1.legend()
ax1.grid(True)

ax2.plot(true_y, label='Ground Truth', color='green', linewidth=2)
ax2.plot(cam_y, label='Camera (noisy)', color='orange',
         alpha=0.4, linestyle='dotted')
ax2.plot(estimates_y, label='EKF Fused Estimate', color='blue', linewidth=2)
ax2.set_title('EKF — Y Position')
ax2.set_xlabel('Timestep')
ax2.set_ylabel('Position (metres)')
ax2.legend()
ax2.grid(True)

plt.suptitle('True EKF — Nonlinear LiDAR + Camera Fusion (2D)', fontsize=13)
plt.tight_layout()
plt.savefig('ekf_nonlinear_result.png', dpi=150)
plt.show()
print("Plot saved.")
