import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)
A=1 # 시간에 따른 시스템의 변화
H = 1 # 측정값과 시스템 변수의 관계
Q = 0 # Disturbance의 오차 공분산 행렬
R = 4 # Sensor noise의 오차 공분산 행렬
time_end = 10
dt = 0.2
x_0 = 12
P_0 = 6

def get_volt():
    
    v=np.random.normal(0,2) # 평균:0,편차:2 인 정규분포
    volt_ture = 14.4
    z_volt_meas = volt_ture + v # 노이즈가 섞인 실측값.
    return z_volt_meas

def kalman_filter(z_meas,x_esti,P):
    global A
    global Q
    global H
    global K

    X_pred = A * x_esti
    P_pred = A*P*A+Q # 오차 공분산 예측
    K = P_pred*H / (H*P_pred*H+R)
    
    x_esti = X_pred+K*(z_meas-H*X_pred)
    P = P_pred - K *H*P_pred # 오차 공분산 계산
    return x_esti,P

def main():
    time = np.arange(0, time_end, dt)
    n_samples = len(time)
    volt_meas_save = np.zeros(n_samples)
    volt_esti_save = np.zeros(n_samples)
    x_esti, P = None, None
    for i in range(n_samples):
        z_meas = get_volt()
        if i == 0:
            x_esti, P = x_0, P_0
        else:
            x_esti, P = kalman_filter(z_meas, x_esti, P)

        volt_meas_save[i] = z_meas
        volt_esti_save[i] = x_esti
    plt.plot(time, volt_meas_save, 'r*--', label='Measurements')
    plt.plot(time, volt_esti_save, 'bo-', label='Kalman Filter')
    plt.legend(loc='upper left')
    plt.title('Measurements v.s. Estimation (Kalman Filter)')
    plt.xlabel('Time [sec]')
    plt.ylabel('Voltage [V]')
    plt.show()
    # plt.savefig('png/simple_kalman_filter.png')

if __name__ == '__main__':
    main()