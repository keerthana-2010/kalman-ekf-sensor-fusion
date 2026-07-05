import numpy as np
import matplotlib.pyplot as plt

# simulating a car moving at constant speed — ground truth has no noise
dt = 0.1
timesteps = 100
true_velocity = 2.0  # m/s

true_positions = np.array([true_velocity * dt * i for i in range(timesteps)])

# adding gaussian noise to simulate a real camera sensor
np.random.seed(42)
sensor_noise = 1.5  # metres — how much the sensor drifts
measurements = true_positions + np.random.normal(0, sensor_noise, timesteps)

print("Ground truth first 5:", true_positions[:5])
print("Measurements first 5:", measurements[:5])

# --- Kalman Filter ---
# start with a rough guess and let the filter correct itself over time
x = 0.0   # position estimate
v = 2.0   # we know the car is moving at roughly 2 m/s
P = 1.0   # fairly uncertain at the start

Q = 0.1              # how much we trust the motion model
R = sensor_noise**2  # how noisy the sensor is (variance)

estimates = []

for z in measurements:
    # predict where the car should be based on last position + velocity
    x = x + v * dt
    P = P + Q  # uncertainty grows a little each step

    # how much should we trust the sensor vs our prediction?
    K = P / (P + R)  # kalman gain — closer to 1 means trust sensor more
    x = x + K * (z - x)  # pull estimate toward the measurement
    P = (1 - K) * P  # uncertainty drops after we get new info

    estimates.append(x)

estimates = np.array(estimates)
print("Filter running. First 5 estimates:", estimates[:5])

# plot all three: truth, raw noisy sensor, and filtered output
plt.figure(figsize=(12, 5))
plt.plot(true_positions, label='Ground Truth', color='green', linewidth=2)
plt.plot(measurements, label='Noisy Sensor', color='red', 
         alpha=0.4, linestyle='dotted')
plt.plot(estimates, label='Kalman Filter Estimate', color='blue', linewidth=2)

plt.title('1D Kalman Filter — Position Tracking')
plt.xlabel('Timestep')
plt.ylabel('Position (metres)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('kalman_1d_result.png', dpi=150)
plt.show()

print("Plot saved as kalman_1d_result.png")
