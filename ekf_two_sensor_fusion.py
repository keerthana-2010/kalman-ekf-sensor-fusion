import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

camera_noise_std = 1.5
lidar_range_noise = 0.3
lidar_bearing_noise = 0.05

# ── GROUND TRUTH (2D motion) ───────────────────────────────────
dt = 0.1
timesteps = 100
true_vx = 2.0  # velocity in x
true_vy = 0.5  # slight drift in y

true_x = np.array([true_vx * dt * i for i in range(timesteps)])
true_y = np.array([true_vy * dt * i for i in range(timesteps)])

# ── SENSOR 1: CAMERA ──────────────────────────────────────────
# Measures x,y position directly (linear)
cam_noise = 1.5
cam_x = true_x + np.random.normal(0, cam_noise, timesteps)
cam_y = true_y + np.random.normal(0, cam_noise, timesteps)

# ── SENSOR 2: LIDAR ───────────────────────────────────────────
# Measures RANGE and BEARING (nonlinear) — this is what makes it EKF
lidar_range_noise = 0.3
lidar_bearing_noise = 0.05

# True range and bearing from origin
true_range   = np.sqrt(true_x**2 + true_y**2)
true_bearing = np.arctan2(true_y, true_x)

# Noisy LiDAR measurements
lidar_range   = true_range   + np.random.normal(0, lidar_range_noise, timesteps)
lidar_bearing = true_bearing + np.random.normal(0, lidar_bearing_noise, timesteps)

lidar_x = lidar_range * np.cos(lidar_bearing)
lidar_y = lidar_range * np.sin(lidar_bearing)

print("True position step 10: x={}, y={}".format(
    round(true_x[10],3), round(true_y[10],3)))
print("Camera step 10: x={}, y={}".format(
    round(cam_x[10],3), round(cam_y[10],3)))
print("LiDAR range step 10:", round(lidar_range[10],3))
print("LiDAR bearing step 10:", round(lidar_bearing[10],3))
# ── EKF STATE INITIALISATION ──────────────────────────────────
# State vector [x, y, vx, vy]
x_est = np.array([[0.0],   # x position
                  [0.0],   # y position
                  [2.0],   # x velocity
                  [0.5]])  # y velocity

# State covariance
P = np.eye(4) * 1.0

# State transition matrix
F = np.array([[1, 0, dt, 0],
              [0, 1, 0, dt],
              [0, 0, 1,  0],
              [0, 0, 0,  1]])

# Process noise
Q = np.eye(4) * 0.01

# Camera measurement matrix (measures x,y directly — linear)
H_cam = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]])

# Camera measurement noise
R_cam = np.eye(2) * camera_noise_std**2

# LiDAR measurement noise (range, bearing)
R_lidar = np.array([[lidar_range_noise**2, 0],
                    [0, lidar_bearing_noise**2]])

estimates_x = []
estimates_y = []
# ── EKF PREDICT AND UPDATE LOOP ───────────────────────────────
for i in range(timesteps):

    # ── PREDICT ───────────────────────────────────────────────
    x_est = F @ x_est
    P = F @ P @ F.T + Q

    # ── UPDATE WITH CAMERA (linear) ───────────────────────────
    z_cam = np.array([[cam_x[i]], [cam_y[i]]])
    y_cam = z_cam - H_cam @ x_est
    S_cam = H_cam @ P @ H_cam.T + R_cam
    K_cam = P @ H_cam.T @ np.linalg.inv(S_cam)
    x_est = x_est + K_cam @ y_cam
    P = (np.eye(4) - K_cam @ H_cam) @ P

    # ── UPDATE WITH LIDAR (nonlinear — true EKF part) ─────────
    px, py = x_est[0,0], x_est[1,0]
    
    # Nonlinear measurement function h(x)
    pred_range   = np.sqrt(px**2 + py**2)
    pred_bearing = np.arctan2(py, px)
    h_x = np.array([[pred_range], [pred_bearing]])

    # Jacobian of h(x) — this is what makes it EKF
    r2 = px**2 + py**2
    H_lidar = np.array([
        [px/np.sqrt(r2),  py/np.sqrt(r2),  0, 0],
        [-py/r2,           px/r2,           0, 0]
    ])

    z_lid = np.array([[lidar_range[i]], [lidar_bearing[i]]])
    y_lid = z_lid - h_x
    S_lid = H_lidar @ P @ H_lidar.T + R_lidar
    K_lid = P @ H_lidar.T @ np.linalg.inv(S_lid)
    x_est = x_est + K_lid @ y_lid
    P = (np.eye(4) - K_lid @ H_lidar) @ P

    estimates_x.append(x_est[0,0])
    estimates_y.append(x_est[1,0])

estimates_x = np.array(estimates_x)
estimates_y = np.array(estimates_y)
print("EKF done. First 5 x estimates:", estimates_x[:5].round(3))

# ── PLOT ──────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# left plot: camera sensor vs EKF
ax1.plot(true_x, label='Ground Truth', color='green', linewidth=2)
ax1.plot(cam_x, label='Camera (noisy)', color='orange',
         alpha=0.5, linestyle='dotted')
ax1.plot(estimates_x, label='EKF Fused Estimate', color='blue', linewidth=2)
ax1.set_title('Camera Sensor vs EKF Estimate')
ax1.set_xlabel('Timestep')
ax1.set_ylabel('Position (metres)')
ax1.legend()
ax1.grid(True)

# right plot: lidar sensor vs EKF
ax2.plot(true_x, label='Ground Truth', color='green', linewidth=2)
ax2.plot(lidar_x, label='LiDAR (converted)', color='red',
         alpha=0.5, linestyle='dotted')
ax2.plot(estimates_x, label='EKF Fused Estimate', color='blue', linewidth=2)
ax2.set_title('LiDAR Sensor vs EKF Estimate')
ax2.set_xlabel('Timestep')
ax2.set_ylabel('Position (metres)')
ax2.legend()
ax2.grid(True)

plt.suptitle('True EKF — Nonlinear LiDAR + Camera Fusion', fontsize=13)
plt.tight_layout()
plt.savefig('ekf_nonlinear_result.png', dpi=150)
plt.show()
