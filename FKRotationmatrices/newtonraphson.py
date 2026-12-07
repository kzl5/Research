import numpy as np
from scipy.spatial.transform import Rotation

# Target: x, y, z in meters; rotation vector in radians.
TARGET_POSE = [
    0.0355018, -0.243821, 0.834994,
    1.147650, 0.0, 0.225298,
]

INITIAL_GUESS_DEG = [35, -50, -70, 75, 35, 45]

# Nominal UR5e standard DH parameters.
A = [0.0, -0.425, -0.3922, 0.0, 0.0, 0.0]
D = [0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996]
ALPHA = [np.pi/2, 0.0, 0.0, np.pi/2, -np.pi/2, 0.0]

POSITION_TOL = 1e-8       # meters
ROTATION_TOL = 1e-8       # radians
MAX_ITERATIONS = 200
MAX_STEP = np.deg2rad(10)
DIFFERENCE_STEP = 1e-6    # radians


def forward_kinematics(q):
    T = np.eye(4)

    for theta, a, d, alpha in zip(q, A, D, ALPHA):
        c, s = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)

        Ti = np.array([
            [c, -s*ca,  s*sa, a*c],
            [s,  c*ca, -c*sa, a*s],
            [0,    sa,    ca,   d],
            [0,     0,     0,   1],
        ])

        T = T @ Ti

    return T


def pose_to_matrix(pose):
    T = np.eye(4)
    T[:3, 3] = pose[:3]
    T[:3, :3] = Rotation.from_rotvec(pose[3:]).as_matrix()
    return T


def pose_error(q, target):
    current = forward_kinematics(q)

    position_error = target[:3, 3] - current[:3, 3]

    relative_rotation = (
        target[:3, :3] @ current[:3, :3].T
    )
    rotation_error = Rotation.from_matrix(
        relative_rotation
    ).as_rotvec()

    return np.concatenate((position_error, rotation_error))


def error_jacobian(q, target):
    # Differentiate the actual six-component pose error.
    J = np.zeros((6, 6))

    for i in range(6):
        offset = np.zeros(6)
        offset[i] = DIFFERENCE_STEP

        J[:, i] = (
            pose_error(q + offset, target)
            - pose_error(q - offset, target)
        ) / (2 * DIFFERENCE_STEP)

    return J


def inverse_kinematics(target, initial_guess):
    q = np.array(initial_guess, dtype=float).copy()

    for iteration in range(MAX_ITERATIONS + 1):
        error = pose_error(q, target)

        position_error = np.linalg.norm(error[:3])
        rotation_error = np.linalg.norm(error[3:])

        if (
            position_error < POSITION_TOL
            and rotation_error < ROTATION_TOL
        ):
            return q, iteration

        if iteration == MAX_ITERATIONS:
            break

        J = error_jacobian(q, target)
        step = -np.linalg.pinv(J, rcond=1e-8) @ error

        # Limit the largest joint change while preserving step direction.
        largest = np.max(np.abs(step))
        if largest > MAX_STEP:
            step *= MAX_STEP / largest

        q += step

    raise RuntimeError(
        f"IK did not converge. Position error: {position_error:.3e} m; "
        f"rotation error: {rotation_error:.3e} rad. "
        "Try another initial guess."
    )


def main():
    target = pose_to_matrix(TARGET_POSE)
    initial = np.deg2rad(INITIAL_GUESS_DEG)

    q, iterations = inverse_kinematics(target, initial)

    # Display full-turn equivalents between -180 and +180 degrees.
    q = (q + np.pi) % (2*np.pi) - np.pi
    error = pose_error(q, target)

    np.set_printoptions(precision=8, suppress=True)

    print("Iterations:", iterations)
    print("Joint angles (degrees):", np.rad2deg(q))
    print("Joint angles (radians):", q)

    print("\nTarget transformation:\n", target)
    print("\nCalculated transformation:\n", forward_kinematics(q))

    print(f"\nPosition error: {np.linalg.norm(error[:3]):.3e} m")
    print(f"Orientation error: {np.linalg.norm(error[3:]):.3e} rad")


if __name__ == "__main__":
    main()