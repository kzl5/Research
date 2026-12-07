import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation


# ============================ SETTINGS ============================

# Starting chassis pose in world coordinates: [x (m), y (m), yaw (rad)].
BASE_START = [0.0, 0.0, 0.0]

# Starting UR5e joint angles in degrees.
ARM_START_DEG = [40, -60, -60, 80, 40, 40]

# Arm base origin relative to the chassis origin, in chassis coordinates.
MOUNT_OFFSET_M = [0.0, 0.0, 0.515]
MOUNT_PITCH_DEG = 0.0  # Upright. Use 90.0 for the earlier sideways mount.

# Fixed transform from DH frame 6 to the TCP.
TCP_IN_FRAME_6 = np.eye(4)

# Set to [x, y, z, rx, ry, rz] in the WORLD frame for your own target.
# Position is in meters. [rx, ry, rz] is a rotation vector in radians.
# None runs the demo target.
TARGET_POSE = None

# Example optimizer bounds for [x, y, yaw, q1, ..., q6].
# Replace these with your actual workspace and joint limits.
BOUNDS = [(-3.0, 3.0)] * 2 + [(-np.pi, np.pi)]
BOUNDS += [(-2 * np.pi, 2 * np.pi)] * 6

POSITION_TOL_M = 1e-6
ORIENTATION_TOL_RAD = 1e-6

# Smaller scales penalize changes in that coordinate more strongly.
COST_SCALES = np.r_[1.0, 1.0, 0.75, np.full(6, 0.75)]

# Nominal UR5e standard DH parameters: (a, d, alpha).
DH = [
    (0.0,     0.1625,  np.pi / 2),
    (-0.4250, 0.0,     0.0),
    (-0.3922, 0.0,     0.0),
    (0.0,     0.1333,  np.pi / 2),
    (0.0,     0.0997, -np.pi / 2),
    (0.0,     0.0996,  0.0),
]


def transform(rotation, position):
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = position
    return T


def arm_fk(q):
    """Return the TCP pose in the UR5e base frame."""
    T = np.eye(4)

    for theta, (a, d, alpha) in zip(q, DH):
        c, s = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)

        T = T @ np.array([
            [c, -s * ca,  s * sa, a * c],
            [s,  c * ca, -c * sa, a * s],
            [0,      sa,      ca,     d],
            [0,       0,       0,     1],
        ])

    return T @ TCP_IN_FRAME_6


def world_fk(state, mount):
    """Return the TCP pose in the world frame."""
    x, y, yaw = state[:3]
    base_rotation = Rotation.from_euler("z", yaw).as_matrix()
    T_base = transform(base_rotation, [x, y, 0.0])

    return T_base @ mount @ arm_fk(state[3:])


def solve_ik(target, start, mount):
    lower, upper = np.asarray(BOUNDS).T

    def pose_error(state):
        current = world_fk(state, mount)

        e_p = target[:3, 3] - current[:3, 3]
        R_err = target[:3, :3] @ current[:3, :3].T
        e_R = Rotation.from_matrix(R_err).as_rotvec()

        return np.r_[e_p, e_R]

    def errors(state):
        e = pose_error(state)
        return np.linalg.norm(e[:3]), np.linalg.norm(e[3:])

    def tolerance_ratio(error_pair):
        position, orientation = error_pair
        return max(
            position / POSITION_TOL_M,
            orientation / ORIENTATION_TOL_RAD,
        )

    def cost(state):
        return np.sum(((state - start) / COST_SCALES) ** 2)

    # Alternative guesses shift the chassis toward the goal and try
    # two different headings. These guesses are optimizer inputs.
    shifted = start.copy()
    shifted[:2] += pose_error(start)[:2]

    left, right = shifted.copy(), shifted.copy()
    left[2] += np.pi / 4
    right[2] -= np.pi / 4

    # First find an endpoint that satisfies the TCP tolerances.
    best_errors = (np.inf, np.inf)
    for seed in (start, shifted, left, right):
        fit = least_squares(
            pose_error,
            np.clip(seed, lower, upper),
            bounds=(lower, upper),
            x_scale=COST_SCALES,
            max_nfev=300,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )

        fit_errors = errors(fit.x)
        if tolerance_ratio(fit_errors) < tolerance_ratio(best_errors):
            best_errors = fit_errors

        if tolerance_ratio(fit_errors) <= 1.0:
            break
    else:
        raise RuntimeError(
            "No tested starting guess reached the target within the bounds. "
            f"Best position error: {best_errors[0]:.3e} m. "
            f"Best orientation error: {best_errors[1]:.3e} rad."
        )

    # Then try to reduce movement while preserving the target pose.
    refined = minimize(
        cost,
        fit.x,
        method="SLSQP",
        bounds=BOUNDS,
        constraints={"type": "eq", "fun": pose_error},
        options={"ftol": 1e-10, "maxiter": 200},
    )

    refined_errors = errors(refined.x)
    if (
        tolerance_ratio(refined_errors) <= 1.0
        and np.all(refined.x >= lower)
        and np.all(refined.x <= upper)
        and cost(refined.x) <= cost(fit.x)
    ):
        return refined.x, *refined_errors

    return fit.x, *fit_errors


def main():
    start = np.r_[BASE_START, np.deg2rad(ARM_START_DEG)]

    mount_rotation = Rotation.from_euler("y", MOUNT_PITCH_DEG, degrees=True)
    mount = transform(mount_rotation.as_matrix(), MOUNT_OFFSET_M)

    if TARGET_POSE is None:
        # Demo: keep the tool orientation and shift the world position.
        target = world_fk(start, mount)
        target[:3, 3] += [1.20, 0.35, 0.0]
    else:
        target_rotation = Rotation.from_rotvec(TARGET_POSE[3:]).as_matrix()
        target = transform(target_rotation, TARGET_POSE[:3])

    solution, position_error, orientation_error = solve_ik(target, start, mount)

    x, y, yaw = solution[:3]
    print(f"Parking goal: x={x:.3f} m, y={y:.3f} m, "
          f"yaw={np.rad2deg(yaw):.2f} deg")
    print("Arm joints (deg):", np.round(np.rad2deg(solution[3:]), 2))
    print(f"TCP position error:    {position_error:.3e} m")
    print(f"TCP orientation error: {orientation_error:.3e} rad")


if __name__ == "__main__":
    main()