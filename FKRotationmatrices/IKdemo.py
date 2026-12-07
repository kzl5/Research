import numpy as np
from scipy.optimize import least_squares

# Nominal UR5e standard DH parameters: meters and radians.
A = [0.0, -0.425, -0.3922, 0.0, 0.0, 0.0]
D = [0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996]
ALPHA = [np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0]

# Change the initial configuration here.
ANGLES_A_DEG = [40, -60, -60, 80, 40, 40]


def forward_kinematics(q):
    T = np.eye(4)

    for theta, a, d, alpha in zip(q, A, D, ALPHA):
        c, s = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)

        Ti = np.array([
            [c, -s * ca,  s * sa, a * c],
            [s,  c * ca, -c * sa, a * s],
            [0,      sa,      ca,     d],
            [0,       0,       0,     1],
        ])

        T = T @ Ti

    return T


def wrap(q):
    """Represent angles between -pi and +pi."""
    return (q + np.pi) % (2 * np.pi) - np.pi


q_a = np.deg2rad(ANGLES_A_DEG)
target = forward_kinematics(q_a)


def residual(q):
    # Compare position and orientation; omit the constant bottom row.
    return (forward_kinematics(q)[:3, :] - target[:3, :]).ravel()


rng = np.random.default_rng(31)

for _ in range(50):
    guess = rng.uniform(-np.pi, np.pi, 6)

    result = least_squares(
        residual,
        guess,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        max_nfev=1000,
    )

    q_b = wrap(result.x)
    error = np.max(np.abs(residual(q_b)))

    # Reject the original configuration, including full-turn equivalents.
    different = np.linalg.norm(wrap(q_b - q_a)) > 0.1

    if error < 1e-9 and different:
        break
else:
    raise RuntimeError(
        "No alternative found. Try more initial guesses."
    )

np.set_printoptions(precision=8, suppress=True)

print("Configuration A (degrees):", np.rad2deg(q_a))
print("Configuration B (degrees):", np.rad2deg(q_b))

print("\nT(A):\n", target)
print("\nT(B):\n", forward_kinematics(q_b))

print(f"\nMaximum matrix-entry difference: {error:.3e}")