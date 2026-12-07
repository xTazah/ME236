import matplotlib.pyplot as plt
import numpy as np


# the following code was partly ai generated with claude code (opus 5.5)

#define given constants:
OMEGA = np.array([1.0, 10.0, 0.0])          # [omega^BE]^B = (p, q, r) in rad/s
LAMBDA_EB = np.array([-1.0, -10.0, 0.0])    # exact rotation vector [lambda^EB(1)]^B
T_END = 1.0                                 # integrate for t in [0, 1] s
DT = 0.01                                   # time step in s

DTS = [0.001, 0.01, 0.1, 1]                 # time steps for part h(i)
ERROR_TARGET = 0.1                          # error target for part h(ii)

np.set_printoptions(precision=4, suppress=True)


def calc_K(x):
    # skew-symmetric form K(x)
    return np.array([[0, -x[2], x[1]],
                     [x[2], 0, -x[0]],
                     [-x[1], x[0], 0]])

def epsilon(A, B):
    C = A - B
    D = C @ C.T
    e = np.max(np.linalg.eigvalsh(D))
    return np.sqrt(max(e, 0.0))

def calc_T_dot(T_EB, omega):
    return T_EB @ calc_K(omega)

def calc_euler_dot(angles, omega):
    phi, theta, _ = angles
    M = np.array([[1, np.sin(phi) * np.tan(theta), np.cos(phi) * np.tan(theta)],
                  [0, np.cos(phi), -np.sin(phi)],
                  [0, np.sin(phi) / np.cos(theta), np.cos(phi) / np.cos(theta)]])
    return M @ omega

def calc_q_dot(q, omega):
    w1, w2, w3 = omega
    Omega_4 = np.array([[0, -w1, -w2, -w3],
                        [w1, 0, -w3, w2],
                        [w2, w3, 0, -w1],
                        [w3, -w2, w1, 0]])
    return 0.5 * Omega_4 @ q

def calc_T_from_euler(angles):
    phi, theta, psi = angles
    cf, sf = np.cos(phi), np.sin(phi)
    ct, st = np.cos(theta), np.sin(theta)
    cp, sp = np.cos(psi), np.sin(psi)
    T_BE = np.array([[cp * ct, sp * ct, -st],
                     [cp * st * sf - sp * cf, sp * st * sf + cp * cf, ct * sf],
                     [cp * st * cf + sp * sf, sp * st * cf - cp * sf, ct * cf]])
    return T_BE.T

def calc_T_from_q(q):
    q0, q1, q2, q3 = q
    T_BE = np.array([[q0**2 + q1**2 - q2**2 - q3**2, 2 * (q1 * q2 + q0 * q3), 2 * (q1 * q3 - q0 * q2)],
                     [2 * (q1 * q2 - q0 * q3), q0**2 - q1**2 + q2**2 - q3**2, 2 * (q2 * q3 + q0 * q1)],
                     [2 * (q1 * q3 + q0 * q2), 2 * (q2 * q3 - q0 * q1), q0**2 - q1**2 - q2**2 + q3**2]])
    return T_BE.T

def calc_T_from_rotation_vector(lam):
    rho = np.linalg.norm(lam)
    n = lam / rho
    return np.cos(rho) * np.eye(3) + (1 - np.cos(rho)) * np.outer(n, n) - np.sin(rho) * calc_K(n)

def integrate(dt, normalize_q=False):
    n_steps = int(round(T_END / dt))

    # at t = 0 the frames coincide
    T_EB = np.eye(3)
    angles = np.zeros(3)                    # (phi, theta, psi)
    q = np.array([1.0, 0.0, 0.0, 0.0])      # {q}^BE

    for _ in range(n_steps):
        # forward euler: x(t + dt) = x(t) + d/dt x(t) * dt
        T_EB = T_EB + calc_T_dot(T_EB, OMEGA) * dt
        angles = angles + calc_euler_dot(angles, OMEGA) * dt
        q = q + calc_q_dot(q, OMEGA) * dt

        if normalize_q:
            q = q / np.linalg.norm(q)

    return T_EB, angles, q

def calc_errors(dt, T_exact):
    # error of every method for one time step: T, Euler angles, ESP, ESP normalized every step
    T_EB, angles, q = integrate(dt)
    _, _, q_norm = integrate(dt, normalize_q=True)

    return [epsilon(T_EB, T_exact),
            epsilon(calc_T_from_euler(angles), T_exact),
            epsilon(calc_T_from_q(q), T_exact),
            epsilon(calc_T_from_q(q_norm), T_exact)]


if __name__ == "__main__":
    methods = ["Transformation matrix", "Euler angles", "ESP", "ESP (normalized every step)"]

    T_EB, angles, q = integrate(DT)

    # b) final values of the three approximations
    print("b) Final values at t = 1 s")
    print(f"[T]^EB =\n{T_EB}")
    print(f"(phi, theta, psi) = {angles} rad")
    print(f"{{q}}^BE = {q}\n")

    # c) everything as transformation matrix [T]^EB
    T_euler = calc_T_from_euler(angles)
    T_q = calc_T_from_q(q)

    print("c) Final values as transformation matrix [T]^EB")
    print(f"Transformation matrix:\n{T_EB}")
    print(f"Euler angles:\n{T_euler}")
    print(f"ESP:\n{T_q}\n")

    # d) exact solution from the rotation vector
    T_exact = calc_T_from_rotation_vector(LAMBDA_EB)
    print(f"d) Exact solution [T]^EB =\n{T_exact}\n")

    # e) errors compared to the exact solution
    print("e) Errors epsilon(T_approx, T_exact)")
    for name, T in zip(methods[:3], [T_EB, T_euler, T_q]):
        print(f"{name}: {epsilon(T, T_exact):.4f}")
    print()

    # g) effect of the ESP norm
    print("g) ESP norm")
    q_len = np.linalg.norm(q)
    print(f"(i) ||q|| = {q_len:.4f}, det(T) = {np.linalg.det(T_q):.4f}")
    print(f"    column products: c1.c2 = {T_q[:, 0] @ T_q[:, 1]:.4f}, "
          f"c1.c3 = {T_q[:, 0] @ T_q[:, 2]:.4f}, c2.c3 = {T_q[:, 1] @ T_q[:, 2]:.4f}")

    T_q_end = calc_T_from_q(q / q_len)
    print(f"(ii) normalized at the end: error = {epsilon(T_q_end, T_exact):.4f}")

    _, _, q_norm = integrate(DT, normalize_q=True)
    print(f"(iii) normalized every step: error = {epsilon(calc_T_from_q(q_norm), T_exact):.4f}\n")

    # h) (i) errors for different time steps
    print("h) (i) Errors for different time steps")
    for dt in DTS:
        errors = calc_errors(dt, T_exact)
        print(f"dt = {dt}: " + ", ".join(f"{name} = {e:.4f}" for name, e in zip(methods, errors)))
    print()

    # h) (ii) sweep the time step to find the largest dt that reaches the error target
    # dt = 1/N so that we always end exactly at t = 1 s
    n_steps_sweep = np.unique(np.round(np.logspace(0, 5, 51)).astype(int))
    dts_sweep = T_END / n_steps_sweep
    errors_sweep = np.array([calc_errors(dt, T_exact) for dt in dts_sweep])

    print(f"h) (ii) Largest time step with error <= {ERROR_TARGET}")
    for i, name in enumerate(methods):
        # largest dt for which this and all smaller dts reach the target
        ok = errors_sweep[:, i] <= ERROR_TARGET
        bad = np.where(~ok)[0]
        first_ok = bad[-1] + 1 if len(bad) > 0 else 0

        if first_ok < len(dts_sweep):
            print(f"{name}: dt = {dts_sweep[first_ok]:.2e} s")
        else:
            print(f"{name}: not reached down to dt = {dts_sweep[-1]:.0e} s")

    plt.figure()
    for i, name in enumerate(methods):
        plt.loglog(dts_sweep, errors_sweep[:, i], label=name)

    plt.axhline(ERROR_TARGET, linestyle="--", color="gray", label=f"Error target = {ERROR_TARGET}")

    plt.xlabel("Time step $\\Delta t$ [s]")
    plt.ylabel("Error $\\epsilon(T, T_{exact})$")
    plt.title("Integration error vs. time step")
    plt.legend()
    plt.grid(True)


    plt.show()
