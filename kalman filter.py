import numpy as np
import matplotlib.pyplot as plt

# 1. 시뮬레이션 환경 설정
np.random.seed(42)
dt = 0.1  # 시간 간격 (10Hz)
t = np.arange(0, 10, dt)
n_steps = len(t)

# 실제 로봇의 위치 (속도 1m/s로 등속 주행 가정)
true_velocity = 1.0
true_position = true_velocity * t

# 센서 데이터 생성 (실제 위치 + 노이즈)
measurement_noise_std = 0.5
z = true_position + np.random.normal(0, measurement_noise_std, n_steps)

# 2. 칼만 필터 초기화 (위치-속도 모델)
# 상태 벡터 x = [위치, 속도].T
x = np.array([[0.0], [0.0]]) 
P = np.eye(2) * 1.0  # 초기 오차 공분산

# 시스템 행렬 설계
A = np.array([[1, dt],
              [0, 1]])  # 상태 전이 행렬
H = np.array([[1, 0]])  # 관측 행렬 (위치만 측정)
Q = np.array([[0.01, 0],
              [0, 0.01]]) # 프로세스 노이즈 (모델의 불확실성)
R = np.array([[measurement_noise_std**2]]) # 측정 노이즈 (센서의 불확실성)

# 결과 저장용 리스트
kalman_estimates = []

# 3. 칼만 필터 루프 실행
for i in range(n_steps):
    # --- 예측 (Predict) ---
    x_pred = A @ x
    P_pred = A @ P @ A.T + Q

    # --- 보정 (Update) ---
    # 칼만 이득 계산
    S = H @ P_pred @ H.T + R
    K = P_pred @ H.T @ np.linalg.inv(S)

    # 상태 업데이트
    y = z[i] - (H @ x_pred)  # 오차(Innovation)
    x = x_pred + K @ y
    
    # 오차 공분산 업데이트
    P = (np.eye(2) - K @ H) @ P_pred
    
    kalman_estimates.append(x[0, 0])

# 4. 결과 시각화
plt.figure(figsize=(12, 6))
plt.plot(t, z, 'r.', alpha=0.3, label='Measured (Sensor Noise)')
plt.plot(t, true_position, 'g-', label='True Trajectory', linewidth=2)
plt.plot(t, kalman_estimates, 'b-', label='Kalman Filter Estimate', linewidth=2)
plt.title('Kalman Filter: Position Estimation for AMR')
plt.xlabel('Time (s)')
plt.ylabel('Position (m)')
plt.legend()
plt.grid(True)
plt.show()