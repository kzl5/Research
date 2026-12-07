# %%

import numpy as np                       # Numerical arrays and grid generation.
import sympy as sp                       # Symbolic transformation matrices.
import matplotlib.pyplot as plt          # Heat-map plotting.
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.optimize import least_squares # Numerical arm IK solver.
from scipy.spatial.transform import Rotation


# ========================= USER SETTINGS =========================

# Each array contains 100 sample coordinates, including 1 and 100.
# Nested loops below test EVERY x/y combination: 100 * 100 positions.
X_VALUES = np.linspace(0.0, 10, 100)
Y_VALUES = np.linspace(0.0, 10, 100)

# Sample 100 distinct headings over one revolution.
# endpoint=False avoids including both 0 and 2*pi, the same heading.
YAW_VALUES = np.array([0.0])

# Fixed WORLD-frame target:
# [x, y, z, rx, ry, rz], meters and rotation-vector radians.
TARGET_POSE = [
    5.0, 5.0, 1.0,
    np.pi/2, np.pi/2, np.pi/2
]

# Upright, aligned mount directly above the chassis origin.
MOUNT_HEIGHT = 0.515  # meters

# Acceptance tolerances for a computed IK solution.
POSITION_TOL = 1e-5   # meters
ANGLE_TOL = 1e-4      # radians

# Maximum function evaluations per least-squares attempt.
MAX_EVALUATIONS = 200

# Nominal UR5e standard DH parameters: (a, d, alpha).
# This script assumes that the TCP coincides with DH frame 6.
DH = [
    (0.0,     0.1625,  np.pi / 2),
    (-0.4250, 0.0,     0.0),
    (-0.3922, 0.0,     0.0),
    (0.0,     0.1333,  np.pi / 2),
    (0.0,     0.0997, -np.pi / 2),
    (0.0,     0.0996,  0.0),
]

# Example joint limits. Replace with your permitted ranges.
# np.full(6, value) creates six identical entries.
LOWER_JOINTS = np.full(6, -2 * np.pi)
UPPER_JOINTS = np.full(6,  2 * np.pi)

# Try three initial arm configurations for each fixed base pose.
# np.deg2rad converts every entry in this 3x6 array to radians.
JOINT_SEEDS = np.deg2rad([
    [40, -60, -60, 80, 40, 40],
    [0, -90, 90, -90, -90, 0],
    [-90, -60, -90, -60, 90, 0],
])

# The translation part of each DH transform has length sqrt(a²+d²).
# Adding all those lengths gives a conservative reach upper bound.
# A target outside this radius is definitely unreachable.
REACH_BOUND = sum(
    np.hypot(a, d)
    for a, d, _ in DH
)


def build_kinematics():
    """Define symbolic transforms and create numerical FK functions."""

    # These objects represent symbolic variables rather than numbers.
    x, y, yaw = sp.symbols("x y yaw", real=True)

    # q becomes the tuple (q1, q2, q3, q4, q5, q6).
    q = sp.symbols("q1:7", real=True)

    # Symbolic WORLD-to-chassis pose.
    base = sp.Matrix([
        [sp.cos(yaw), -sp.sin(yaw), 0, x],
        [sp.sin(yaw),  sp.cos(yaw), 0, y],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])

    # sp.eye(4) creates a 4x4 identity matrix.
    mount = sp.eye(4)

    # Matrix indexing starts at zero.
    # Entry [2,3] is the Z translation in a homogeneous transform.
    mount[2, 3] = sp.Rational(str(MOUNT_HEIGHT))

    # Start the arm chain with the identity transformation.
    arm = sp.eye(4)

    # zip pairs each symbolic joint angle with its DH parameters.
    for theta, (a, d, alpha) in zip(q, DH):

        # Preserve tabulated lengths as exact symbolic decimals.
        a = sp.Rational(str(a))
        d = sp.Rational(str(d))

        # Recognize numerical pi/2 values as symbolic pi/2.
        alpha = sp.nsimplify(alpha, [sp.pi])

        # Short names make the DH matrix easier to read.
        c, s = sp.cos(theta), sp.sin(theta)
        ca, sa = sp.cos(alpha), sp.sin(alpha)

        link = sp.Matrix([
            [c, -s * ca,  s * sa, a * c],
            [s,  c * ca, -c * sa, a * s],
            [0,      sa,      ca,     d],
            [0,       0,       0,     1],
        ])

        # SymPy's * performs matrix multiplication here.
        # After six iterations, arm is the frame-0-to-frame-6 pose.
        arm = arm * link

    # lambdify creates functions that accept numbers and return arrays.
    # cse=True reuses repeated subexpressions in the generated function.
    base_function = sp.lambdify(
        (x, y, yaw), base, modules="numpy", cse=True
    )
    arm_function = sp.lambdify(
        q, arm, modules="numpy", cse=True
    )

    # Convert the constant mount to a numerical array.
    mount_numeric = np.asarray(mount, dtype=float)

    return base_function, arm_function, mount_numeric


def make_target(pose):
    """Convert [x,y,z,rx,ry,rz] into a world-frame target transform."""

    target = np.eye(4)

    # [:3,3] selects the first three rows of the translation column.
    target[:3, 3] = pose[:3]

    # The last three entries form a rotation vector.
    # They are interpreted together, rather than as Euler rotations.
    target[:3, :3] = Rotation.from_rotvec(
        pose[3:]
    ).as_matrix()

    return target


def solve_arm_ik(target_arm, arm_function):
    """Solve for six arm angles with the chassis held fixed."""

    # target_arm is already expressed in the UR5e base frame.
    # Therefore, the optimizer needs only six joint variables.
    def error(q):

        # *q unpacks the six angles into six function arguments.
        current = np.asarray(
            arm_function(*q), dtype=float
        )

        # Position error is target minus predicted position.
        e_p = target_arm[:3, 3] - current[:3, 3]

        # Relative rotation that corrects the predicted orientation.
        R_err = (
            target_arm[:3, :3] @ current[:3, :3].T
        )

        # Convert the relative rotation into three angular errors.
        e_R = Rotation.from_matrix(R_err).as_rotvec()

        # np.r_ joins the two 3-component vectors into one 6-vector.
        return np.r_[e_p, e_R]

    # Scale position and angular residuals by their tolerances.
    error_scales = np.r_[
        np.full(3, POSITION_TOL),
        np.full(3, ANGLE_TOL),
    ]

    def residual(q):
        return error(q) / error_scales

    # A different seed can find a solution missed by an earlier attempt.
    for seed in JOINT_SEEDS:
        result = least_squares(
            residual,
            seed,
            bounds=(LOWER_JOINTS, UPPER_JOINTS),
            max_nfev=MAX_EVALUATIONS,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
        )

        # Check actual residuals, rather than only result.success.
        e = error(result.x)

        if (
            np.linalg.norm(e[:3]) <= POSITION_TOL
            and np.linalg.norm(e[3:]) <= ANGLE_TOL
        ):
            return result.x.copy()

    # None means none of the tested seeds produced a valid result.
    return None


def calculate_map(
    x_values,
    y_values,
    yaw_values,
    target,
    base_function,
    arm_function,
    mount,
):
    """Mark an XY cell green if any sampled yaw gives valid arm IK."""

    # Rows correspond to Y; columns correspond to X.
    shape = (len(y_values), len(x_values))

    # Initially every cell is False, corresponding to red.
    reachable = np.zeros(shape, dtype=bool)

    # Store the first successful yaw and arm angles for each green cell.
    # NaN means no solution has been stored.
    winning_yaw = np.full(shape, np.nan)
    winning_joints = np.full(shape + (6,), np.nan)

    stats = {
        "bound_rejected": 0,
        "ik_failed": 0,
        "tested_yaws": 0,
    }

    # Neither horizontal chassis movement nor yaw changes mount height.
    height_difference = abs(
        target[2, 3] - mount[2, 3]
    )

    # This proves the requested z=2 m target unreachable everywhere.
    if height_difference > REACH_BOUND + POSITION_TOL:
        stats["bound_rejected"] = reachable.size

        print(
            f"Target vertical distance from arm origin: "
            f"{height_difference:.4f} m"
        )
        print(
            f"Conservative arm reach upper bound: "
            f"{REACH_BOUND:.4f} m"
        )

        return reachable, winning_yaw, winning_joints, stats

    # enumerate provides both an array index and its coordinate value.
    for iy, y in enumerate(y_values):
        for ix, x in enumerate(x_values):

            # This position formula assumes the centered vertical mount.
            arm_origin = np.array([
                x, y, mount[2, 3]
            ])

            distance = np.linalg.norm(
                target[:3, 3] - arm_origin
            )

            # Distance to this mount origin is independent of yaw.
            # Reject this XY cell before trying individual headings.
            if distance > REACH_BOUND + POSITION_TOL:
                stats["bound_rejected"] += 1
                continue

            for yaw in yaw_values:

                # These chassis values are fixed for this IK problem.
                T_world_arm = (
                    np.asarray(
                        base_function(x, y, yaw),
                        dtype=float,
                    )
                    @ mount
                )

                R_world_arm = T_world_arm[:3, :3]
                p_world_arm = T_world_arm[:3, 3]

                # Express the fixed world target in the arm base frame.
                # This applies the rigid-transform inverse:
                # R_inverse = R.T
                # p_local = R.T @ (p_world - frame_origin_world)
                target_arm = np.eye(4)
                target_arm[:3, :3] = (
                    R_world_arm.T @ target[:3, :3]
                )
                target_arm[:3, 3] = (
                    R_world_arm.T
                    @ (target[:3, 3] - p_world_arm)
                )

                stats["tested_yaws"] += 1

                joints = solve_arm_ik(
                    target_arm, arm_function
                )

                if joints is not None:
                    reachable[iy, ix] = True
                    winning_yaw[iy, ix] = yaw
                    winning_joints[iy, ix, :] = joints

                    # One successful heading establishes a green cell.
                    break

            else:
                # Python's for/else runs when the loop finishes
                # without a break: every tested yaw failed.
                stats["ik_failed"] += 1

        print(
            f"Completed Y row {iy + 1}/{len(y_values)}."
        )

    return reachable, winning_yaw, winning_joints, stats



def main():
    # Construct the fixed world target.
    target = make_target(TARGET_POSE)

    # Build symbolic transforms and numerical evaluation functions.
    base_function, arm_function, mount = build_kinematics()

    # Calculate the binary map and retain successful solutions.
    reachable, winning_yaw, winning_joints, stats = calculate_map(
        X_VALUES,
        Y_VALUES,
        YAW_VALUES,
        target,
        base_function,
        arm_function,
        mount,
    )

    print(
        f"Green cells: {np.count_nonzero(reachable)} "
        f"/ {reachable.size}"
    )
    print(
        "Cells rejected by reach bound:",
        stats["bound_rejected"],
    )
    print(
        "Remaining cells with no IK solution found:",
        stats["ik_failed"],
    )
    print(
        "Fixed-yaw IK problems attempted:",
        stats["tested_yaws"],
    )

    plot_map(
        X_VALUES,
        Y_VALUES,
        reachable,
        target,
        len(YAW_VALUES),
    )

    return reachable, winning_yaw, winning_joints

# %%
def plot_map(
    x_values, y_values, reachable, target, yaw_count
):
    """Plot one red/green cell for each sampled chassis XY location."""

    # The grid is uniform, so consecutive samples have equal spacing.
    dx = x_values[1] - x_values[0]
    dy = y_values[1] - y_values[0]

    # Place each coordinate at the CENTER of its plotted cell.
    extent = [
        x_values[0] - dx / 2,
        x_values[-1] + dx / 2,
        y_values[0] - dy / 2,
        y_values[-1] + dy / 2,
    ]

    # Explicitly assign red to 0 and green to 1.
    cmap = ListedColormap(["red", "green"])
    norm = BoundaryNorm(
        [-0.5, 0.5, 1.5], cmap.N
    )

    fig, ax = plt.subplots(figsize=(9, 8))

    image = ax.imshow(
        reachable.astype(int), # Convert False/True to 0/1.
        origin="lower",        # Increasing Y goes upward.
        extent=extent,         # Physical world coordinates.
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        aspect="equal",        # Equal physical scale on X and Y.
    )

    # The star is the target's XY projection.
    # The target's actual Z coordinate remains part of the IK problem.
    ax.plot(
        target[0, 3],
        target[1, 3],
        "k*",
        markersize=12,
        label="Target XY projection",
    )

    ax.set(
        xlabel="Fixed mobile base X (m)",
        ylabel="Fixed mobile base Y (m)",
        title=(
            "Heat map of reachable mobile base XY locations (yaw fixed)"
        ),
    )

    colorbar = fig.colorbar(
        image, ax=ax, ticks=[0, 1]
    )
    colorbar.ax.set_yticklabels([
        "No solution found",
        "Solution found",
    ])

    ax.legend(loc="upper right")
    fig.tight_layout()
    plt.show()

    return fig



# %% Calculate reachability — run this cell once

# Keep these variables available in the interactive session.
target = make_target(TARGET_POSE)

base_function, arm_function, mount = build_kinematics()

reachable, winning_yaw, winning_joints, stats = calculate_map(
    X_VALUES,
    Y_VALUES,
    YAW_VALUES,
    target,
    base_function,
    arm_function,
    mount,
)

print(
    f"Reachable cells: "
    f"{np.count_nonzero(reachable)}/{reachable.size}"
)


# %% Plot existing results — rerun whenever needed

plt.close("all")

fig = plot_map(
    X_VALUES,
    Y_VALUES,
    reachable,
    target,
    len(YAW_VALUES),
)
# %%
