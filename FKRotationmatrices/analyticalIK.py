# %% Imports, settings, and solver functions
#
# Run this cell first in VS Code or Spyder.
# This script calculates kinematic reachability only.
# It does not check collisions or plan robot motion.

import time

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.spatial.transform import Rotation


# ============================================================
# USER SETTINGS
# ============================================================

# Test every combination of these X and Y coordinates.
# 100 X values and 100 Y values produce 10,000 grid cells.
X_VALUES = np.linspace(0, 2.0, 100)
Y_VALUES = np.linspace(0, 2.0, 100)

# Hold chassis yaw at zero.
#
# With a centered, aligned vertical mount and full-revolution
# joint-1 coverage, joint 1 can absorb chassis yaw for this
# collision-free kinematic reachability calculation.
#
# To test additional fixed headings, supply additional values.
YAW_VALUES = np.array([0.0])

# Fixed world-frame target:
# [x, y, z, rotation_vector_x, rotation_vector_y, rotation_vector_z]
#
# Position uses meters. Rotation-vector components use radians.
# The final three entries are NOT Euler angles.
TARGET_POSE = [1.0,1.0,1.0, 0,0,0]

# Height of the arm-base origin above the chassis floor origin.
MOUNT_HEIGHT = 0.515

# Acceptance tolerances for verification using forward kinematics.
POSITION_TOL = 1e-5     # meters
ANGLE_TOL = 1e-4        # radians

# Example permitted joint-angle ranges.
LOWER_JOINTS = np.full(6, -2.0 * np.pi)
UPPER_JOINTS = np.full(6, 2.0 * np.pi)

# Reference angles are used to select equivalent angles within
# bounds and a preferred q6 at wrist singularities.
#
# This is NOT a numerical optimization seed.
Q_REFERENCE = np.deg2rad([40, -60, -60, 80, 40, 40])

# Minimum interval between progress messages.
STATUS_INTERVAL = 1.0  # seconds

# Nominal UR5e standard DH parameters: (a, d, alpha).
# The TCP is assumed to coincide with DH frame 6.
DH = [
    (0.0,      0.1625,  np.pi / 2),
    (-0.4250,  0.0,     0.0),
    (-0.3922,  0.0,     0.0),
    (0.0,      0.1333,  np.pi / 2),
    (0.0,      0.0997, -np.pi / 2),
    (0.0,      0.0996,  0.0),
]

# The triangle inequality gives this conservative reach bound.
# It deliberately overestimates the actual reachable distance.
REACH_BOUND = sum(np.hypot(a, d) for a, d, _ in DH)


# ============================================================
# TRANSFORMATIONS AND SYMBOLIC FORWARD KINEMATICS
# ============================================================

def make_target(pose):
    """Convert a position and rotation vector into a 4x4 transform."""

    pose = np.asarray(pose, dtype=float)

    if pose.shape != (6,) or not np.all(np.isfinite(pose)):
        raise ValueError("TARGET_POSE must contain six finite values.")

    target = np.eye(4)

    target[:3, 3] = pose[:3]

    target[:3, :3] = Rotation.from_rotvec(
        pose[3:]
    ).as_matrix()

    return target


def build_kinematics():
    """Create numerical FK functions from symbolic transformations."""

    x, y, yaw = sp.symbols("x y yaw", real=True)
    joints = sp.symbols("q1:7", real=True)

    # World-to-chassis transformation.
    base = sp.Matrix([
        [sp.cos(yaw), -sp.sin(yaw), 0, x],
        [sp.sin(yaw),  sp.cos(yaw), 0, y],
        [0,            0,           1, 0],
        [0,            0,           0, 1],
    ])

    # Chassis-to-arm-base transformation.
    # The mount is centered and aligned with the chassis.
    mount = sp.eye(4)
    mount[2, 3] = sp.Rational(str(MOUNT_HEIGHT))

    arm = sp.eye(4)

    for theta, (a, d, alpha) in zip(joints, DH):

        # Preserve tabulated lengths as exact symbolic decimals.
        a = sp.Rational(str(a))
        d = sp.Rational(str(d))
        alpha = sp.nsimplify(alpha, [sp.pi])

        c, s = sp.cos(theta), sp.sin(theta)
        ca, sa = sp.cos(alpha), sp.sin(alpha)

        link = sp.Matrix([
            [c, -s * ca,  s * sa, a * c],
            [s,  c * ca, -c * sa, a * s],
            [0,      sa,      ca,     d],
            [0,       0,       0,     1],
        ])

        arm = arm * link

    # These functions evaluate numerical expressions.
    # No symbolic substitution is needed inside the grid loop.
    base_function = sp.lambdify(
        (x, y, yaw), base, modules="numpy", cse=True
    )

    arm_function = sp.lambdify(
        joints, arm, modules="numpy", cse=True
    )

    return (
        base_function,
        arm_function,
        np.asarray(mount, dtype=float),
    )


def dh_transform(theta, row):
    """Evaluate one standard-DH transformation numerically."""

    a, d, alpha = row

    c, s = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)

    return np.array([
        [c, -s * ca,  s * sa, a * c],
        [s,  c * ca, -c * sa, a * s],
        [0,      sa,      ca,     d],
        [0,       0,       0,     1],
    ], dtype=float)


def inverse_transform(transform):
    """Invert a rigid-body transform using R.T and -R.T @ p."""

    rotation = transform[:3, :3]
    position = transform[:3, 3]

    inverse = np.eye(4)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ position

    return inverse


# ============================================================
# ANGLE BOUNDS AND WRIST-SINGULARITY HANDLING
# ============================================================

def fit_joint_bounds(joints):
    """
    Choose equivalent angles inside the permitted joint bounds.

    q and q + 2*pi represent the same revolute-joint orientation.
    Prefer the permitted equivalent nearest Q_REFERENCE.
    """

    wrapped = (
        np.asarray(joints, dtype=float) + np.pi
    ) % (2.0 * np.pi) - np.pi

    fitted = np.empty(6)

    for j in range(6):

        minimum_turn = int(np.ceil(
            (LOWER_JOINTS[j] - wrapped[j] - 1e-12)
            / (2.0 * np.pi)
        ))

        maximum_turn = int(np.floor(
            (UPPER_JOINTS[j] - wrapped[j] + 1e-12)
            / (2.0 * np.pi)
        ))

        if minimum_turn > maximum_turn:
            return None

        preferred_turn = np.rint(
            (Q_REFERENCE[j] - wrapped[j]) / (2.0 * np.pi)
        )

        selected_turn = int(np.clip(
            preferred_turn, minimum_turn, maximum_turn
        ))

        fitted[j] = wrapped[j] + selected_turn * 2.0 * np.pi

    # Remove tiny roundoff excursions at a bound.
    return np.clip(fitted, LOWER_JOINTS, UPPER_JOINTS)


def singular_q6_choices(make_T14):
    """
    Select joint-6 representatives when sin(q5) is zero.

    At a wrist singularity, q6 is coupled to the planar joints.
    An arbitrary q6 can leave the remaining planar problem
    unreachable even when another q6 is feasible.

    Partition the q6 circle at the analytical boundaries of the
    planar arm's reachable annulus, then test representatives.

    This uses algebraic/trigonometric calculations, not an
    iterative numerical IK search.
    """

    def squared_distance(q6):
        position_xy = make_T14(q6)[:2, 3]
        return float(position_xy @ position_xy)

    # At an exact wrist singularity:
    #
    # distance_squared = A + B*cos(q6) + C*sin(q6)
    #
    # Recover A, B, C using four evaluations.
    f0 = squared_distance(0.0)
    f_pi = squared_distance(np.pi)
    f_half_pi = squared_distance(np.pi / 2)
    f_three_half_pi = squared_distance(3 * np.pi / 2)

    A = (f0 + f_pi) / 2
    B = (f0 - f_pi) / 2
    C = (f_half_pi - f_three_half_pi) / 2

    amplitude = np.hypot(B, C)

    a2, a3 = DH[1][0], DH[2][0]

    inner_squared = (abs(a2) - abs(a3)) ** 2
    outer_squared = (abs(a2) + abs(a3)) ** 2

    cuts = [0.0, 2.0 * np.pi]

    if amplitude > 1e-14:

        phase = np.arctan2(C, B)

        for boundary in (inner_squared, outer_squared):

            ratio = (boundary - A) / amplitude

            if -1.0 - 1e-10 <= ratio <= 1.0 + 1e-10:

                offset = np.arccos(np.clip(ratio, -1.0, 1.0))

                cuts.extend([
                    (phase - offset) % (2.0 * np.pi),
                    (phase + offset) % (2.0 * np.pi),
                ])

    cuts = np.unique(cuts)

    # Test the preferred angle, boundaries, and interval midpoints.
    midpoints = (cuts[:-1] + cuts[1:]) / 2

    return [
        Q_REFERENCE[5],
        *cuts[:-1],
        *midpoints,
    ]


# ============================================================
# CLOSED-FORM INVERSE KINEMATICS
# ============================================================

def closed_form_solutions(target_arm, arm_function):
    """
    Return verified joint solutions for an arm-frame target.

    Ordinary branches:
        2 shoulder choices
        x 2 wrist choices
        x 2 elbow choices
        = up to 8 solutions modulo full revolutions.

    Singular targets can have continuous solution families.
    Here, finite representatives of wrist-singular families
    are returned.
    """

    rotation = target_arm[:3, :3]
    position = target_arm[:3, 3]

    a2, a3 = DH[1][0], DH[2][0]
    d4, d6 = DH[3][1], DH[5][1]

    solutions = []

    # --------------------------------------------------------
    # Joint 1: remove the final d6 offset to locate frame 5.
    # --------------------------------------------------------

    wrist_center = position - d6 * rotation[:, 2]

    radius = np.hypot(
        wrist_center[0], wrist_center[1]
    )

    if radius < abs(d4) - 1e-10:
        return solutions

    phase = np.arctan2(
        wrist_center[1], wrist_center[0]
    )

    offset = np.arccos(
        np.clip(d4 / radius, -1.0, 1.0)
    )

    shoulder_angles = [
        phase + offset + np.pi / 2,
        phase - offset + np.pi / 2,
    ]

    for q1 in shoulder_angles:

        s1, c1 = np.sin(q1), np.cos(q1)

        # ----------------------------------------------------
        # Joint 5: wrist-up and wrist-down branches.
        # ----------------------------------------------------

        cosine5 = (
            position[0] * s1
            - position[1] * c1
            - d4
        ) / d6

        if abs(cosine5) > 1.0 + 1e-9:
            continue

        cosine5 = np.clip(cosine5, -1.0, 1.0)

        # Frame 1 Y axis expressed in frame 0.
        y1_axis = np.array([-s1, c1, 0.0])

        # These projections give abs(sin(q5)).
        sine5_magnitude = np.hypot(
            y1_axis @ rotation[:, 0],
            y1_axis @ rotation[:, 1],
        )

        # Equivalent to acos for consistent pose data, while
        # retaining useful sine information near 0 and pi.
        wrist_angle = np.arctan2(
            sine5_magnitude, cosine5
        )

        T01 = dh_transform(q1, DH[0])
        T16 = inverse_transform(T01) @ target_arm

        for q5 in (wrist_angle, -wrist_angle):

            T45 = dh_transform(q5, DH[4])

            def make_T14(q6):
                # T16 = T14 @ T45 @ T56.
                # Remove joints 5 and 6 from the desired pose.
                T56 = dh_transform(q6, DH[5])

                return (
                    T16 @ inverse_transform(T45 @ T56)
                )

            # ------------------------------------------------
            # Joint 6: ordinary formula or singular handling.
            # ------------------------------------------------

            if sine5_magnitude < 1e-10:

                q6_values = singular_q6_choices(make_T14)

            else:

                sine5 = np.sin(q5)

                q6_values = [
                    np.arctan2(
                        (y1_axis @ rotation[:, 1]) / sine5,
                        -(y1_axis @ rotation[:, 0]) / sine5,
                    )
                ]

            for q6 in q6_values:

                # --------------------------------------------
                # Joints 2, 3, 4: solve the planar arm.
                # --------------------------------------------

                T14 = make_T14(q6)
                px, py = T14[:2, 3]

                # Cosine rule for the two position-setting links.
                cosine3 = (
                    px**2 + py**2 - a2**2 - a3**2
                ) / (2.0 * a2 * a3)

                if abs(cosine3) > 1.0 + 1e-9:
                    continue

                elbow_angle = np.arccos(
                    np.clip(cosine3, -1.0, 1.0)
                )

                for q3 in (elbow_angle, -elbow_angle):

                    q2 = (
                        np.arctan2(py, px)
                        - np.arctan2(
                            a3 * np.sin(q3),
                            a2 + a3 * np.cos(q3),
                        )
                    )

                    # Orientation provides q2 + q3 + q4.
                    q234 = np.arctan2(
                        T14[1, 0], T14[0, 0]
                    )

                    q4 = q234 - q2 - q3

                    candidate = fit_joint_bounds(
                        [q1, q2, q3, q4, q5, q6]
                    )

                    if candidate is None:
                        continue

                    # ----------------------------------------
                    # Verify using the complete numerical FK.
                    # ----------------------------------------

                    achieved = np.asarray(
                        arm_function(*candidate),
                        dtype=float,
                    )

                    position_error = np.linalg.norm(
                        position - achieved[:3, 3]
                    )

                    rotation_error = (
                        rotation @ achieved[:3, :3].T
                    )

                    angle_error = np.linalg.norm(
                        Rotation.from_matrix(
                            rotation_error
                        ).as_rotvec()
                    )

                    if (
                        position_error > POSITION_TOL
                        or angle_error > ANGLE_TOL
                    ):
                        continue

                    # Remove branches that differ only by 2*pi.
                    duplicate = any(
                        np.max(np.abs(
                            (candidate - previous + np.pi)
                            % (2.0 * np.pi) - np.pi
                        )) < 1e-7
                        for previous in solutions
                    )

                    if not duplicate:
                        solutions.append(candidate)

    return solutions


def solve_arm_ik(target_arm, arm_function):
    """Return one verified solution, or None."""

    solutions = closed_form_solutions(
        target_arm, arm_function
    )

    if not solutions:
        return None

    return solutions[0].copy()


# ============================================================
# REACHABILITY GRID AND PROGRESS REPORTING
# ============================================================

def calculate_map(
    x_values,
    y_values,
    yaw_values,
    target,
    base_function,
    arm_function,
    mount,
):
    """Evaluate fixed-base IK over the Cartesian XY grid."""

    started = time.perf_counter()
    last_report = started

    shape = (len(y_values), len(x_values))

    reachable = np.zeros(shape, dtype=bool)
    winning_yaw = np.full(shape, np.nan)
    winning_joints = np.full(shape + (6,), np.nan)

    stats = {
        "bound_rejected": 0,
        "ik_failed": 0,
        "tested_yaws": 0,
    }

    # Global vectorized distance check.
    # This assumes the centered vertical mount defined above.
    grid_x, grid_y = np.meshgrid(x_values, y_values)

    distances = np.sqrt(
        (target[0, 3] - grid_x) ** 2
        + (target[1, 3] - grid_y) ** 2
        + (target[2, 3] - mount[2, 3]) ** 2
    )

    eligible = distances <= REACH_BOUND + POSITION_TOL

    stats["bound_rejected"] = int(
        np.count_nonzero(~eligible)
    )

    total = reachable.size

    # Rejected cells are already finished before any IK calls.
    completed = stats["bound_rejected"]
    valid_count = 0

    def report(message, force=False):
        nonlocal last_report

        now = time.perf_counter()

        if not force and now - last_report < STATUS_INTERVAL:
            return

        last_report = now

        print(
            f"[{now - started:7.2f} s] "
            f"Completed {completed}/{total} "
            f"({100.0 * completed / total:.1f}%) | "
            f"Green: {valid_count} | "
            f"Distance-rejected: {stats['bound_rejected']} | "
            f"IK calls: {stats['tested_yaws']}\n"
            f"    {message}",
            flush=True,
        )

    print(
        f"\nConservative reach bound: {REACH_BOUND:.4f} m\n"
        f"Grid cells: {total}\n"
        f"Cells eligible for IK: {np.count_nonzero(eligible)}\n",
        flush=True,
    )

    report("Global distance check complete.", force=True)

    # Only visit cells that passed the global distance test.
    for iy, ix in np.argwhere(eligible):

        x = x_values[ix]
        y = y_values[iy]

        for yaw in yaw_values:

            T_world_arm = (
                np.asarray(
                    base_function(x, y, yaw),
                    dtype=float,
                )
                @ mount
            )

            # Transform the world target into the fixed arm frame.
            target_arm = (
                inverse_transform(T_world_arm) @ target
            )

            stats["tested_yaws"] += 1

            joints = solve_arm_ik(
                target_arm, arm_function
            )

            if joints is not None:

                reachable[iy, ix] = True
                winning_yaw[iy, ix] = yaw
                winning_joints[iy, ix] = joints

                valid_count += 1

                # One successful yaw makes this XY cell green.
                break

        else:
            # Runs only when the yaw loop ends without a break.
            stats["ik_failed"] += 1

        completed += 1

        report(
            f"Last base position: x={x:.3f}, y={y:.3f} m"
        )

    report("Reachability calculation finished.", force=True)

    return reachable, winning_yaw, winning_joints, stats


# %% Plot-function definition
#
# After changing the plotting function, rerun this cell.
# It does not recalculate the reachability map.

def format_target_pose(target):
    """Format a transform as position and rotation-vector components."""

    position = np.array2string(
        target[:3, 3],
        precision=3,
        suppress_small=True,
    )
    rotation_vector = np.rad2deg(
        Rotation.from_matrix(target[:3, :3]).as_rotvec()
    )
    rotation = np.array2string(
        rotation_vector,
        precision=1,
        suppress_small=True,
    )
    return f"xyz={position} m; Rx, Ry, Rz={rotation} deg"


def plot_map(
    x_values, y_values, reachable, target, yaw_count
):
    """Plot the stored reachability results."""

    dx = x_values[1] - x_values[0]
    dy = y_values[1] - y_values[0]

    extent = [
        x_values[0] - dx / 2,
        x_values[-1] + dx / 2,
        y_values[0] - dy / 2,
        y_values[-1] + dy / 2,
    ]

    cmap = ListedColormap(["red", "green"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)

    fig, ax = plt.subplots(figsize=(9, 8))

    image = ax.imshow(
        reachable.astype(int),
        origin="lower",
        extent=extent,
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        aspect="equal",
    )

    # Show the target's floor-plane projection when it is inside
    # the plotted grid, without stretching the map's axes.
    if (
        extent[0] <= target[0, 3] <= extent[1]
        and extent[2] <= target[1, 3] <= extent[3]
    ):
        ax.plot(
            target[0, 3],
            target[1, 3],
            "k*",
            markersize=13,
            label="Target Pose XY projection",
        )
        ax.legend(loc="upper right")

    yaw_description = (
        "one fixed chassis yaw"
        if yaw_count == 1
        else f"any of {yaw_count} sampled chassis yaws"
    )

    ax.set(
        xlabel="World X (m)",
        ylabel="World Y (m)",
        title=(
            "Closed-form UR5e IK reachability\n"
            f"Target pose: {format_target_pose(target)}"
        ),
    )

    colorbar = fig.colorbar(image, ax=ax, ticks=[0, 1])

    colorbar.ax.set_yticklabels([
        "No Valid IK Solution",
        "Valid IK Solution",
    ])

    fig.tight_layout()
    plt.show()

    return fig


# %% Calculate reachability — run once per target/grid/model change
#
# Keep copies of the map's inputs so that later edits to the global
# settings do not silently relabel previously calculated results.

target1 = [1.0,1.0,1.0, 0,0,0]
target2 = [1.0,1.0,1.0,np.pi,0,0]
target3 = [1.0,1.0,1.0,0,np.pi/2,0]
target4 = [1.0,1.0,1.0,-np.pi/2,0,0]
target5 = [1.0,1.0,1.0,np.pi/2, np.pi/2, np.pi/2]

targets = [make_target(target1), make_target(target2), make_target(target3), make_target(target4), make_target(target5)]



map_x = X_VALUES.copy()
map_y = Y_VALUES.copy()
map_yaws = YAW_VALUES.copy()
#map_target = make_target(TARGET_POSE)

print("Building numerical FK from symbolic DH expressions...", flush=True)

base_function, arm_function, mount = build_kinematics()

# reachable, winning_yaw, winning_joints, stats = calculate_map(
#     map_x,
#     map_y,
#     map_yaws,
#     map_target,
#     base_function,
#     arm_function,
#     mount,
# )

reachable_maps = []
winning_yaw_maps = []
winning_joints_maps = []
stats = []

for target in targets:
    target_reachable, target_winning_yaw, target_winning_joints, target_stats = calculate_map(
        map_x,
        map_y,
        map_yaws,
        target,
        base_function,
        arm_function,
        mount,
    )

    reachable_maps.append(target_reachable)
    winning_yaw_maps.append(target_winning_yaw)
    winning_joints_maps.append(target_winning_joints)
    stats.append(target_stats)

# Keep the original downstream variable names pointed at the last target.
reachable = reachable_maps[-1]
winning_yaw = winning_yaw_maps[-1]
winning_joints = winning_joints_maps[-1]
map_target = targets[-1]

for i, (target_reachable, target_stats) in enumerate(zip(reachable_maps, stats), start=1):
    print(
        f"\nTarget {i} - Verified green cells: "
        f"{np.count_nonzero(target_reachable)}/{target_reachable.size}"
    )
    print("Distance-rejected cells:", target_stats["bound_rejected"])
    print("Other cells without a verified solution:", target_stats["ik_failed"])


# %% Plot existing results — rerun without calculating IK

plt.close("all")

for i, (target_reachable, target) in enumerate(zip(reachable_maps, targets), start=1):
    fig = plot_map(
        map_x,
        map_y,
        target_reachable,
        target,
        len(map_yaws),
    )

# %% Manipulability helper functions
#
# Uses functions and variables already defined in your script:
# DH, dh_transform, inverse_transform, closed_form_solutions,
# base_function, arm_function, mount, map_x, map_y, map_yaws,
# map_target, and reachable.
#
# Measures ARM manipulability with the chassis stationary.
# The TCP is assumed to coincide with DH frame 6.


def geometric_jacobian_for_manipulability(joints):
    """Return the arm-base-frame 6x6 geometric velocity Jacobian."""

    transform = np.eye(4)

    origins = []
    axes = []

    for theta, row in zip(joints, DH):

        # Before applying link i, transform is T_0_(i-1).
        # Standard DH joint i rotates about z_(i-1).
        origins.append(transform[:3, 3].copy())
        axes.append(transform[:3, 2].copy())

        transform = transform @ dh_transform(theta, row)

    tcp_position = transform[:3, 3]

    jacobian = np.zeros((6, 6))

    for j in range(6):

        # Upper rows map joint rates to TCP linear velocity.
        jacobian[:3, j] = np.cross(
            axes[j],
            tcp_position - origins[j],
        )

        # Lower rows map joint rates to angular velocity.
        jacobian[3:, j] = axes[j]

    return jacobian


def yoshikawa_index(joints):
    """
    Calculate w = sqrt(det(J @ J.T)) using singular values.

    This avoids explicitly forming the determinant.
    DH lengths are in meters; joint angles are in radians.
    """

    jacobian = geometric_jacobian_for_manipulability(joints)

    singular_values = np.linalg.svd(
        jacobian,
        compute_uv=False,
    )

    return float(np.prod(singular_values))


def calculate_max_manipulability():
    """
    Score all returned IK branches at each reachable XY cell.

    Returns:
        maximum_values: maximum index per cell.
        best_joints: joint configuration producing that value.
        best_yaws: chassis yaw associated with that configuration.

    NaN indicates that no configuration was scored.
    """

    shape = reachable.shape

    maximum_values = np.full(shape, np.nan)
    best_joints = np.full(shape + (6,), np.nan)
    best_yaws = np.full(shape, np.nan)

    cells = np.argwhere(reachable)
    total = len(cells)

    started = time.perf_counter()

    print(
        f"\nCalculating maximum manipulability "
        f"for {total} reachable cells...",
        flush=True,
    )

    if total == 0:
        return maximum_values, best_joints, best_yaws

    # Print approximately ten progress updates.
    report_every = max(1, total // 10)

    for completed, (iy, ix) in enumerate(cells, start=1):

        x = map_x[ix]
        y = map_y[iy]

        best_value = -np.inf

        for yaw in map_yaws:

            # Fixed world-to-arm-base transformation.
            T_world_arm = (
                np.asarray(
                    base_function(x, y, yaw),
                    dtype=float,
                )
                @ mount
            )

            # Express the fixed world target in the arm frame.
            target_arm = (
                inverse_transform(T_world_arm) @ map_target
            )

            # Request every returned IK branch, rather than
            # selecting only the first valid solution.
            solutions = closed_form_solutions(
                target_arm,
                arm_function,
            )

            for joints in solutions:

                value = yoshikawa_index(joints)

                if np.isfinite(value) and value > best_value:

                    best_value = value

                    maximum_values[iy, ix] = value
                    best_joints[iy, ix] = joints
                    best_yaws[iy, ix] = yaw

        if (
            completed == 1
            or completed % report_every == 0
            or completed == total
        ):
            print(
                f"[{time.perf_counter() - started:.2f} s] "
                f"Scored {completed}/{total} cells "
                f"({100.0 * completed / total:.1f}%)",
                flush=True,
            )

    return maximum_values, best_joints, best_yaws


# %% Manipulability plotting function
#
# Edit and rerun this cell to change the graph's appearance.
# This cell does not perform IK.


def plot_manipulability_map(
    values,
    target=None,
    target_label=None,
    axis_length=None,
):
    """Plot manipulability with fixed black–blue–red color anchors."""

    from matplotlib.colors import LinearSegmentedColormap

    if target is None:
        target = map_target

    color_min = 0.00
    color_max = 0.15

    dx = map_x[1] - map_x[0]
    dy = map_y[1] - map_y[0]

    extent = [
        map_x[0] - dx / 2,
        map_x[-1] + dx / 2,
        map_y[0] - dy / 2,
        map_y[-1] + dy / 2,
    ]

    masked_values = np.ma.masked_invalid(values)

    # Positions are fractions of the fixed 0.00–0.20 range.
    # N=257 includes an exact midpoint entry for blue at 0.10.
    cmap = LinearSegmentedColormap.from_list(
        "manip_black_blue_red",
        [
            (0.0, "black"),  # Index 0.00
            (0.5, "yellow"),   # Index 0.10
            (1.0, "red"),    # Index 0.20
        ],
        N=257,
    )

    cmap.set_bad("lightgray")
    cmap.set_over("magenta")

    fig, ax = plt.subplots(figsize=(9, 8))

    image = ax.imshow(
        masked_values,
        origin="lower",
        extent=extent,
        cmap=cmap,
        vmin=color_min,
        vmax=color_max,
        interpolation="nearest",
        aspect="equal",
    )

    # Principal rotation vector expressed in world axes.
    rotation_vector = Rotation.from_matrix(
        target[:3, :3]
    ).as_rotvec()

    rotation_angle = np.linalg.norm(rotation_vector)
    origin_xy = target[:2, 3]

    if axis_length is None:
        axis_length = 0.07 * min(
            extent[1] - extent[0],
            extent[3] - extent[2],
        )

    if axis_length <= 0:
        raise ValueError("axis_length must be positive.")

    target_visible = (
        extent[0] <= origin_xy[0] <= extent[1]
        and extent[2] <= origin_xy[1] <= extent[3]
    )

    if target_visible:
        ax.plot(
            origin_xy[0],
            origin_xy[1],
            marker="o",
            color="white",
            markeredgecolor="black",
            markersize=6,
            zorder=8,
        )

        note = None

        if rotation_angle < 1e-12:
            note = "Zero rotation: no unique rotation axis."

        else:
            unit_axis = rotation_vector / rotation_angle
            projected_axis = unit_axis[:2]

            if np.linalg.norm(projected_axis) < 1e-9:
                note = "Rotation axis is vertical: zero XY projection."

            else:
                endpoint_xy = (
                    origin_xy + axis_length * projected_axis
                )

                # White arrow remains distinct from the heat-map colors.
                ax.annotate(
                    "",
                    xy=endpoint_xy,
                    xytext=origin_xy,
                    arrowprops={
                        "arrowstyle": "-|>",
                        "facecolor": "white",
                        "edgecolor": "black",
                        "lw": 1.5,
                        "mutation_scale": 18,
                    },
                    zorder=6,
                )

                ax.annotate(
                    "Rotation axis XY",
                    xy=endpoint_xy,
                    xytext=(5, 5),
                    textcoords="offset points",
                    color="black",
                    fontsize=10,
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.85,
                    },
                    zorder=7,
                )

        if note is not None:
            ax.text(
                0.02,
                0.02,
                note,
                transform=ax.transAxes,
                fontsize=9,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "gray",
                    "alpha": 0.9,
                },
                zorder=9,
            )

    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])

    colorbar = fig.colorbar(
        image,
        ax=ax,
        ticks=[0.00, 0.05, 0.10, 0.15, 0.20],
        extend="max",
        format="%.2f",
    )

    colorbar.set_label(
        "Maximum Yoshikawa index w (DH lengths in meters)"
    )

    position = np.array2string(
        target[:3, 3],
        precision=3,
        suppress_small=True,
    )

    rotation = np.array2string(
        np.rad2deg(rotation_vector),
        precision=1,
        suppress_small=True,
    )

    heading = "Maximum arm manipulability"

    if target_label is not None:
        heading += f" — {target_label}"

    ax.set(
        xlabel="Chassis world X (m)",
        ylabel="Chassis world Y (m)",
        title=(
            f"{heading}\n"
            "Across returned IK branches and sampled chassis yaws\n"
            f"Target: xyz={position} m; rotation vector={rotation} deg"
        ),
    )

    fig.tight_layout()
    plt.show()

    return fig


# %% Calculate manipulability for each sampled target
#
# This evaluates closed-form IK again to obtain all branches.
# Keep the robot geometry and joint limits unchanged from those
# used to generate the original reachability map.

manipulability_results = []

for target_index, target in enumerate(targets):
    reachable = reachable_maps[target_index]
    map_target = target

    max_manipulability, max_manip_joints, max_manip_yaws = (
        calculate_max_manipulability()
    )
    manipulability_results.append(
        (max_manipulability, max_manip_joints, max_manip_yaws)
    )

    if np.any(np.isfinite(max_manipulability)):
        best_iy, best_ix = np.unravel_index(
            np.nanargmax(max_manipulability),
            max_manipulability.shape,
        )

        print(f"\nTarget {target_index + 1} - highest index:")
        print(max_manipulability[best_iy, best_ix])

        print("Associated chassis [x, y, yaw degrees]:")
        print([
            map_x[best_ix],
            map_y[best_iy],
            np.rad2deg(max_manip_yaws[best_iy, best_ix]),
        ])

        print("Associated arm joints, in degrees:")
        print(np.rad2deg(max_manip_joints[best_iy, best_ix]))

# Keep the existing single-map variables referring to the final target.
max_manipulability, max_manip_joints, max_manip_yaws = (
    manipulability_results[-1]
)


# %% Plot stored manipulability maps — rerun without calculating IK
#
# Does not close the original binary reachability figure.

manipulability_figs = []

for target_index, (target, result) in enumerate(
    zip(targets, manipulability_results),
    start=1,
):
    map_target = target
    target_manipulability = result[0]
    manipulability_fig = plot_manipulability_map(
        target_manipulability
    )
    manipulability_figs.append(manipulability_fig)

# %%
