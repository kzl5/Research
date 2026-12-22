# %% Imports, settings, and solver functions
#
# Run this cell first in VS Code or Spyder.
# Collision-filtered analytical reachability and maximum arm manipulability.
# This script checks final configurations, not continuous motion paths.
# Install dependencies: python -m pip install numpy scipy sympy matplotlib python-fcl plotly

import time
from dataclasses import dataclass
from itertools import combinations
from copy import deepcopy

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap, BoundaryNorm, LinearSegmentedColormap

try:
    import fcl
except ImportError as exc:
    raise ImportError(
        "Collision checking requires python-fcl. Install it in your Python "
        "environment using: python -m pip install python-fcl"
    ) from exc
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
# kinematic reachability calculation without obstacles. Collision checks
# can depend on yaw, so this map only describes the sampled heading.
#
# To test additional fixed headings, supply additional values.
YAW_VALUES = np.array([0.0])

# Fixed world-frame target:
# [x, y, z, rotation_vector_x, rotation_vector_y, rotation_vector_z]
#
# Position uses meters. Rotation-vector components use radians.
# The final three entries are NOT Euler angles.
TARGET_POSES = [
    [1.0,1.0,1.0, 0,0,0],
    [1.0,1.0,1.0, np.pi,0,0],
    [1.0,1.0,1.0, 0,np.pi/2,0],
    [1.0,1.0,1.0, -np.pi/2,0,0],
    [1.0,1.0,1.0, np.pi/2,np.pi/2,np.pi/2],
]

# Height of the arm-base origin above the chassis floor origin.
MOUNT_HEIGHT = 0.515

# Acceptance tolerances for verification using forward kinematics.
POSITION_TOL = 1e-5     # meters
ANGLE_TOL = 1e-4        # radians

# Chassis collision envelope, relative to its floor-level center.
# 23 x 21 inches, converted to meters. The actual height was not supplied.
# Assume a solid box up to the mounting plate as a conservative starting
# approximation. Replace this with measured body/plate dimensions.
CHASSIS_LENGTH = 23 * 0.0254
CHASSIS_WIDTH = 21 * 0.0254
CHASSIS_HEIGHT = MOUNT_HEIGHT

# Clearance between prohibited collision pairs, in meters.
# This is a preliminary engineering setting, not a validated safety margin.
CLEARANCE = 0.005
FLOOR_Z = 0.0

# Optional static world-frame keep-out volumes. Examples (uncomment/edit):
# Box size gives FULL lengths; cylinder height gives full cylinder length.
# rotvec is a world-frame axis-angle rotation in radians, default [0,0,0].
# No obstacles are assumed until the user specifies them.
KEEP_OUT_ZONES = [
    # dict(name="table", shape="box", center=[1.0, 0.3, 0.4],
    #      size=[0.6, 0.3, 0.8], rotvec=[0, 0, 0]),
    # dict(name="equipment", shape="sphere", center=[0.4, 0.5, 0.8],
    #      radius=0.10),
    # dict(name="post", shape="cylinder", center=[1.3, 1.4, 0.5],
    #      radius=0.07, height=1.0),
]

# Extra representative q6 values at wrist singularities. Collision-free
# members of a continuous singular family may still be missed.
SINGULAR_Q6_SAMPLES = 24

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
        *np.linspace(0, 2*np.pi, SINGULAR_Q6_SAMPLES, endpoint=False),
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

        # Horizontal direction opposite standard-DH z_1, in frame 0.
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



# ============================================================
# COLLISION GEOMETRY
# ============================================================
# The following are APPROXIMATE capsule dimensions in meters.
# Their sizes and lateral offsets are informed by the public UR5e model:
# https://github.com/google-deepmind/mujoco_menagerie/blob/main/universal_robots_ur5e/ur5e.xml
# They have been adapted to our nominal STANDARD DH frames, not copied as
# MJCF poses. The fixed base housing is an estimated spherical approximation.
# Measure/inspect the physical robot before relying on these dimensions.
# No external tool beyond the nominal flange is modeled by default.
#
# Every tuple contains:
# (name, attached DH frame number, local endpoint A, local endpoint B, radius).
# Frame 0 is the mounting plate; frame i is after DH transform i.
# Local coordinates rotate/translate with the link. A and B are centers
# of the capsule's hemispherical ends, not its extreme outer endpoints.
# In particular, the upper arm and forearm have real lateral offsets:
# a line between successive DH frame origins alone is NOT their centerline.

CAPSULES = [
    # Approximate fixed housing: lower part overlaps its intended mount.
    ("base_housing",   0, (0,0,.025), (0,0,.025), .075),
    ("shoulder",       1, (0,-.100,0), (0,.020,0), .060),
    ("shoulder_collar",2, (.425,0,.038), (.425,0,.158), .060),
    ("upper_arm",      2, (.025,0,.138), (.425,0,.138), .050),
    ("elbow_collar",   3, (.3922,0,.027), (.3922,0,.147), .055),
    ("forearm",        3, (.0022,0,.007), (.3822,0,.007), .038),
    ("wrist_1",       4, (0,-.1533,0), (0,-.0133,0), .040),
    ("wrist_2",       5, (0,-.0003,0), (0,.1197,0), .040),
    ("wrist_2_collar",5, (0,0,-.020), (0,0,.060), .040),
    # Approximate the end-flange body with a short capsule.
    # A sphere/capsule can overestimate the flange's axial extent.
    ("wrist_3",       6, (0,0,-.0396), (0,0,0), .040),
    # To add a tool: supply measured geometry in frame 6, e.g.
    # ("tool", 6, (0,0,.03), (0,0,.12), .025),
]

# Explicit allowed-overlap list, in addition to primitives on the same
# rigid link. These exclusions reflect the approximate connected joint
# housings. Adjacent shafts (upper_arm / forearm) are still tested.
# Inspect and refine the exclusions against the measured geometry.
ALLOWED_SELF_PAIRS = [
    ("base_housing", "shoulder"),
    ("shoulder", "shoulder_collar"),
    ("upper_arm", "elbow_collar"),
    ("forearm", "wrist_1"),
    ("wrist_1", "wrist_2"),
    ("wrist_1", "wrist_2_collar"),
    ("wrist_2", "wrist_3"),
    ("wrist_2_collar", "wrist_3"),
    # If a tool is added, list its intended attachment contacts explicitly.
]


def arm_frames(joints):
    """Return all seven cumulative DH transforms, from frame 0 to frame 6."""
    transforms = [np.eye(4)]
    for theta, row in zip(joints, DH):
        transforms.append(transforms[-1] @ dh_transform(theta, row))
    return np.asarray(transforms)


def local_capsule_transform(A, B):
    """Return the center pose of an FCL capsule and its cylindrical length."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    delta = B - A
    length = np.linalg.norm(delta)
    T = np.eye(4)
    T[:3, 3] = (A + B) / 2
    if length > 1e-12:
        # FCL's capsule axis is its local Z axis. Build an orthonormal
        # basis whose Z column points along B-A. X and Y can be arbitrary
        # perpendicular vectors because the capsule is axially symmetric.
        z = delta / length
        helper = np.eye(3)[np.argmin(np.abs(z))]
        x = np.cross(helper, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        T[:3, :3] = np.column_stack([x, y, z])
    return T, float(length)


def fcl_transform(T):
    """Convert a 4x4 homogeneous pose to the two components FCL expects."""
    return fcl.Transform(
        np.ascontiguousarray(T[:3, :3]),
        np.ascontiguousarray(T[:3, 3]),
    )


def pose_transform(center, rotvec=(0, 0, 0)):
    T = np.eye(4)
    T[:3, 3] = center
    T[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    return T


@dataclass
class CapsuleBody:
    name: str
    frame: int
    A: np.ndarray
    B: np.ndarray
    radius: float
    local_pose: np.ndarray
    length: float
    obj: object


class CollisionScene:
    """Reusable FCL objects; update transforms instead of recreating geometry."""

    def __init__(self):
        self.clearance = float(CLEARANCE)
        self.floor = float(FLOOR_Z)
        self.size = np.array([CHASSIS_LENGTH, CHASSIS_WIDTH, CHASSIS_HEIGHT])
        if not np.all(np.isfinite(self.size)) or np.any(self.size <= 0):
            raise ValueError("Chassis dimensions must be positive and finite.")
        if not np.isfinite(self.clearance) or self.clearance < 0:
            raise ValueError("CLEARANCE must be nonnegative and finite.")
        self.mount_height = float(MOUNT_HEIGHT)
        self.capsules = []
        for name, frame, A, B, radius in CAPSULES:
            A, B = np.asarray(A, float), np.asarray(B, float)
            T, length = local_capsule_transform(A, B)
            if not 0 <= frame <= 6 or radius <= 0:
                raise ValueError(f"Invalid capsule: {name}")
            # FCL Capsule(radius, lz) takes the CENTERLINE length, excluding
            # the hemispheres. Zero-length segments are modeled as spheres.
            geometry = (fcl.Capsule(radius, length) if length > 1e-12
                        else fcl.Sphere(radius))
            self.capsules.append(CapsuleBody(
                name, frame, A, B, radius, T, length,
                fcl.CollisionObject(geometry),
            ))

        exclusions = {frozenset(pair) for pair in ALLOWED_SELF_PAIRS}
        self.self_pairs = [
            (a, b) for a, b in combinations(self.capsules, 2)
            if a.frame != b.frame
            and frozenset((a.name, b.name)) not in exclusions
        ]
        self.chassis = fcl.CollisionObject(fcl.Box(*self.size))

        self.obstacles = []
        for zone in deepcopy(KEEP_OUT_ZONES):
            kind = zone["shape"]
            if kind == "box":
                geom = fcl.Box(*zone["size"])
            elif kind == "sphere":
                geom = fcl.Sphere(zone["radius"])
            elif kind == "cylinder":
                geom = fcl.Cylinder(zone["radius"], zone["height"])
            else:
                raise ValueError(f"Unknown keep-out shape: {kind}")
            T = pose_transform(zone["center"], zone.get("rotvec", [0,0,0]))
            self.obstacles.append((zone, T, fcl.CollisionObject(
                geom, fcl_transform(T)
            )))

        self.collision_request = fcl.CollisionRequest()
        self.distance_request = fcl.DistanceRequest()

    def blocked(self, a, b, clearance=None):
        """True for contact/penetration or a gap at most the clearance."""
        margin = self.clearance if clearance is None else clearance
        # Use a fresh result on every call. Old contacts must not persist.
        if fcl.collide(a, b, self.collision_request,
                       fcl.CollisionResult()) > 0:
            return True
        # FCL distance queries return the separation between whole volumes.
        # At margin=0, still check a zero gap (touching surfaces).
        distance = fcl.distance(a, b, self.distance_request,
                                fcl.DistanceResult())
        if not np.isfinite(distance):
            raise RuntimeError("FCL returned a nonfinite separation distance.")
        return distance <= margin

    def set_chassis(self, T_world_chassis):
        """The chassis floor origin is z=0; the box center is halfway up."""
        T = T_world_chassis @ pose_transform([0, 0, self.size[2]/2])
        self.chassis.setTransform(fcl_transform(T))
        return T

    def chassis_collision(self, T_world_chassis):
        self.set_chassis(T_world_chassis)
        # The chassis intentionally rests on the floor. Do not test that
        # intended contact. Other fixed keep-out objects are prohibited.
        for zone, _, obj in self.obstacles:
            if self.blocked(self.chassis, obj):
                return f"chassis / {zone['name']}"
        return None

    def check_arm(self, T_world_arm, frames):
        """Return the first prohibited pair, or None if all checks pass."""
        # The caller must first set the chassis pose using chassis_collision.
        # Transform each link's collision geometry into the world frame.
        for body in self.capsules:
            world_frame = T_world_arm @ frames[body.frame]
            body.obj.setTransform(fcl_transform(world_frame @ body.local_pose))

            # A capsule's lowest occupied point is the lower centerline
            # endpoint minus its radius. This is an exact plane test for
            # our capsule geometry and avoids an unbounded FCL floor object.
            A = world_frame[:3, :3] @ body.A + world_frame[:3, 3]
            B = world_frame[:3, :3] @ body.B + world_frame[:3, 3]
            if min(A[2], B[2]) - body.radius <= self.floor + self.clearance:
                return f"{body.name} / floor"

        for a, b in self.self_pairs:
            if self.blocked(a.obj, b.obj):
                return f"{a.name} / {b.name}"

        for body in self.capsules:
            # Fixed base housing intentionally contacts the mounting plate.
            # Shoulder is checked for actual interference, but not clearance
            # to its own mount (the approximate capsule sits ~2.5 mm above it).
            if body.name != "base_housing":
                margin = 0.0 if body.name == "shoulder" else self.clearance
                if self.blocked(body.obj, self.chassis, margin):
                    return f"{body.name} / chassis"
            for zone, _, obj in self.obstacles:
                if self.blocked(body.obj, obj):
                    return f"{body.name} / {zone['name']}"
        return None


# ============================================================
# GEOMETRIC JACOBIAN AND YOSHIKAWA INDEX
# ============================================================

def geometric_jacobian_for_manipulability(joints, frames=None):
    """Arm-frame velocity Jacobian with the chassis stationary."""
    if frames is None:
        frames = arm_frames(joints)
    p_tcp = frames[6, :3, 3]
    origins = frames[:6, :3, 3]
    axes = frames[:6, :3, 2]
    linear = np.cross(axes, p_tcp - origins)
    return np.vstack([linear.T, axes.T])


def yoshikawa_index(joints, frames=None):
    J = geometric_jacobian_for_manipulability(joints, frames)
    return float(np.prod(np.linalg.svd(J, compute_uv=False)))


# ============================================================
# SINGLE-PASS REACHABILITY AND MANIPULABILITY
# ============================================================

@dataclass
class MapResult:
    target: np.ndarray
    x: np.ndarray
    y: np.ndarray
    yaws: np.ndarray
    reachable: np.ndarray
    maximum_values: np.ndarray
    best_joints: np.ndarray
    best_yaws: np.ndarray
    stats: dict
    scene: CollisionScene
    base_function: object
    arm_function: object
    mount: np.ndarray


@dataclass
class ParkingConfiguration:
    x: float
    y: float
    yaw: float
    joints: np.ndarray
    manipulability: float
    target: np.ndarray
    scene: CollisionScene
    base_function: object
    mount: np.ndarray

    @property
    def joints_deg(self):
        return np.rad2deg(self.joints)

    @property
    def state(self):
        return np.r_[self.x, self.y, self.yaw, self.joints]


def best_at_parking(x, y, yaws, target, base_function, arm_function,
                    mount, scene, stats=None):
    """Evaluate all returned IK branches and select the best collision-free one."""
    best = None
    for yaw in yaws:
        T_world_chassis = np.asarray(base_function(x, y, yaw), dtype=float)
        T_world_arm = T_world_chassis @ mount
        # Reject impossible positions before using analytical IK.
        if np.linalg.norm(target[:3, 3] - T_world_arm[:3, 3]) > (
            REACH_BOUND + POSITION_TOL
        ):
            continue
        if scene.chassis_collision(T_world_chassis) is not None:
            if stats is not None:
                stats["chassis_rejected_yaws"] += 1
            continue
        target_arm = inverse_transform(T_world_arm) @ target
        if stats is not None:
            stats["ik_calls"] += 1
        solutions = closed_form_solutions(target_arm, arm_function)

        for joints in solutions:
            if stats is not None:
                stats["ik_branches"] += 1
            frames = arm_frames(joints)
            collision = scene.check_arm(T_world_arm, frames)
            if collision is not None:
                if stats is not None:
                    stats["collision_rejected_branches"] += 1
                    failures = stats["collision_pairs"]
                    failures[collision] = failures.get(collision, 0) + 1
                continue

            # A branch that collides NEVER contributes to manipulability.
            if stats is not None:
                stats["accepted_branches"] += 1
            w = yoshikawa_index(joints, frames)
            if np.isfinite(w) and (best is None or w > best.manipulability):
                best = ParkingConfiguration(
                    float(x), float(y), float(yaw), joints.copy(), w,
                    target.copy(), scene, base_function, mount.copy(),
                )
    return best


def calculate_map(x_values, y_values, yaw_values, target, base_function,
                  arm_function, mount, scene):
    """One grid pass: reachability and maximum manipulability use identical branches."""
    x_values = np.asarray(x_values, float).copy()
    y_values = np.asarray(y_values, float).copy()
    yaw_values = np.asarray(yaw_values, float).copy()
    if (min(len(x_values), len(y_values), len(yaw_values)) == 0
            or not all(np.all(np.isfinite(a))
                       for a in (x_values, y_values, yaw_values))):
        raise ValueError("Grid coordinates and yaws must be nonempty and finite.")
    shape = (len(y_values), len(x_values))
    result = MapResult(
        target.copy(), x_values, y_values, yaw_values,
        np.zeros(shape, dtype=bool), np.full(shape, np.nan),
        np.full(shape + (6,), np.nan), np.full(shape, np.nan),
        {"bound_rejected": 0, "chassis_rejected_yaws": 0,
         "ik_calls": 0, "ik_branches": 0, "collision_rejected_branches": 0,
         "accepted_branches": 0, "collision_pairs": {},
         "eligible_cells_without_solution": 0},
        scene, base_function, arm_function, mount.copy(),
    )
    # Fast, conservative vectorized check for the centered vertical mount.
    grid_x, grid_y = np.meshgrid(x_values, y_values)
    distances = np.sqrt((target[0,3]-grid_x)**2
                        + (target[1,3]-grid_y)**2
                        + (target[2,3]-mount[2,3])**2)
    eligible = distances <= REACH_BOUND + POSITION_TOL
    result.stats["bound_rejected"] = int(np.count_nonzero(~eligible))
    total = result.reachable.size
    completed = result.stats["bound_rejected"]
    accepted = 0
    started = last_report = time.perf_counter()
    print(f"Grid: {total} cells; {np.count_nonzero(eligible)} within reach bound.",
          flush=True)

    def report():
        print(
            f"[{time.perf_counter()-started:.2f}s] "
            f"{completed}/{total} cells ({100*completed/total:.1f}%) | "
            f"reachable: {accepted} | "
            f"IK calls: {result.stats['ik_calls']} | "
            f"colliding branches: {result.stats['collision_rejected_branches']}",
            flush=True,
        )

    for iy, ix in np.argwhere(eligible):
        best = best_at_parking(
            x_values[ix], y_values[iy], yaw_values, target,
            base_function, arm_function, mount, scene, result.stats,
        )
        if best is not None:
            result.reachable[iy, ix] = True
            result.maximum_values[iy, ix] = best.manipulability
            result.best_joints[iy, ix] = best.joints
            result.best_yaws[iy, ix] = best.yaw
            accepted += 1
        else:
            result.stats["eligible_cells_without_solution"] += 1
        completed += 1
        now = time.perf_counter()
        if now-last_report >= STATUS_INTERVAL:
            report()
            last_report = now
    report()
    return result


# %% Plotting and parking query functions -- no map computation

def format_target_pose(target):
    p = np.array2string(target[:3,3], precision=3, suppress_small=True)
    rv = np.array2string(np.rad2deg(Rotation.from_matrix(
        target[:3,:3]).as_rotvec()), precision=1, suppress_small=True)
    return f"xyz={p} m; rotation vector={rv} deg"


def map_extent(x, y):
    dx = abs(x[1]-x[0]) if len(x) > 1 else 0.02
    dy = abs(y[1]-y[0]) if len(y) > 1 else 0.02
    return [x[0]-dx/2, x[-1]+dx/2, y[0]-dy/2, y[-1]+dy/2]


def mark_target_xy(ax, target, extent):
    x, y = target[:2,3]
    if extent[0] <= x <= extent[1] and extent[2] <= y <= extent[3]:
        ax.plot(x, y, marker="*", color="white", markeredgecolor="black",
                markersize=13, linestyle="none", label="Target XY")
        ax.legend(loc="upper right")


def plot_map(result, target_label=None):
    """Red: no accepted candidate; green: at least one collision-free IK branch."""
    fig, ax = plt.subplots(figsize=(8,7), layout="constrained")
    cmap = ListedColormap(["red", "green"])
    norm = BoundaryNorm([-0.5,0.5,1.5], cmap.N)
    extent = map_extent(result.x, result.y)
    im = ax.imshow(result.reachable.astype(int), origin="lower",
                   extent=extent, cmap=cmap, norm=norm,
                   interpolation="nearest", aspect="equal")
    mark_target_xy(ax, result.target, extent)
    cb = fig.colorbar(im, ax=ax, ticks=[0,1], shrink=.8)
    cb.ax.set_yticklabels(["No accepted IK", "Collision-free IK"])
    ax.set(xlabel="Chassis world X (m)", ylabel="Chassis world Y (m)",
           title=f"Collision-filtered reachability — {target_label or ''}\n"
                 f"{format_target_pose(result.target)}")
    return fig


def draw_target_axes_xy(ax, target, extent):
    """Project the target's LOCAL X and Y axes onto the world XY plane."""
    from matplotlib.lines import Line2D

    p = target[:2, 3]
    if not (extent[0] <= p[0] <= extent[1]
            and extent[2] <= p[1] <= extent[3]):
        return

    # Columns 0 and 1 of R are the target's local X and Y directions,
    # expressed in world coordinates. Their first two components are
    # the XY projections. Do NOT normalize the projections: a tilted
    # axis should have a shorter arrow, and a vertical axis has length 0.
    length = .09 * min(extent[1]-extent[0], extent[3]-extent[2])
    handles, labels = ax.get_legend_handles_labels()
    for k, (color, label) in enumerate([("red", "TCP X"), ("green", "TCP Y")]):
        projected = target[:2, k]
        if np.linalg.norm(projected) < 1e-9:
            handles.append(Line2D([], [], color=color, marker="o", ls="none"))
            labels.append(f"{label} (vertical; zero projection)")
            continue
        # Slightly narrower green arrow lets the red arrow remain visible
        # if these two projections happen to be collinear.
        end = p + length * projected
        ax.annotate(
            "", xy=end, xytext=p,
            arrowprops=dict(arrowstyle="-|>", color=color,
                            lw=3.0 if k == 0 else 1.7,
                            linestyle="-" if k == 0 else "--",
                            mutation_scale=15, shrinkA=0, shrinkB=0,
                            connectionstyle="arc3,rad=0"),
            zorder=8+k,
        )
        handles.append(Line2D([], [], color=color, linewidth=2.5,
                              linestyle="-" if k == 0 else "--",
                              marker=">", markersize=6))
        labels.append(f"{label} XY")
    ax.legend(handles, labels, loc="upper right", fontsize=8,
              framealpha=.95)


def draw_target_axes(ax, target, length, origin=None, labels=True):
    """R's columns are target-frame +X,+Y,+Z expressed in world coordinates."""
    if origin is None:
        origin = target[:3,3]
    for k, (color, name) in enumerate(zip(
            ["red","green","blue"], ["TCP X","TCP Y","TCP Z"])):
        arrow = length * target[:3,k]
        ax.quiver(*origin, *arrow, color=color, linewidth=2,
                  arrow_length_ratio=.18)
        if labels:
            ax.text(*(origin+1.1*arrow), name, color=color, fontsize=9)


def orientation_inset(ax, target):
    """Orientation only: target is translated to the origin for readability."""
    origin = np.zeros(3)
    draw_target_axes(ax, target, .72, origin=origin)
    # Fixed world axes are the 3D grid axes; faint dashed world directions
    # help distinguish the TCP axes from the rotation-vector axis.
    for v in np.eye(3):
        ax.plot([0,v[0]], [0,v[1]], [0,v[2]], ls="--", color="gray", lw=.7)
    ax.set(xlim=(-1,1), ylim=(-1,1), zlim=(-1,1),
           xlabel="World X", ylabel="World Y", zlabel="World Z",
           title="Target orientation")
    ax.set_box_aspect((1,1,1))
    ax.set_xticks([-1,0,1]); ax.set_yticks([-1,0,1]); ax.set_zticks([-1,0,1])
    ax.tick_params(labelsize=7)
    # Conventional Z-up view: X on the left/front, Y on the right,
    # Z vertical. Only the camera changes; never permute R's rows.
    ax.view_init(elev=25, azim=-55)


# Fixed limits and color anchors from the supplied script: its actual
# range was 0..0.15, so the yellow midpoint is 0.075 (not 0.10).
# Change these settings in the plot cell without rerunning IK.
MANIP_COLOR_MAX = 0.15
MANIP_MID_COLOR = "yellow"


def plot_manipulability_map(result, target_label=None):
    """Plot best collision-free index with a separate 3D orientation panel."""
    cmap = LinearSegmentedColormap.from_list(
        "manipulation_colors", ["black", MANIP_MID_COLOR, "red"], N=257)
    cmap.set_bad("lightgray")
    cmap.set_over("magenta")
    fig = plt.figure(figsize=(12,7), layout="constrained")
    grid = fig.add_gridspec(1,2, width_ratios=[3.0,1.35])
    ax = fig.add_subplot(grid[0,0])
    side = fig.add_subplot(grid[0,1], projection="3d")
    extent = map_extent(result.x, result.y)
    im = ax.imshow(np.ma.masked_invalid(result.maximum_values),
                   origin="lower", extent=extent, cmap=cmap,
                   vmin=0, vmax=MANIP_COLOR_MAX,
                   interpolation="nearest", aspect="equal")
    mark_target_xy(ax, result.target, extent)
    draw_target_axes_xy(ax, result.target, extent)
    fig.colorbar(im, ax=ax, ticks=np.linspace(0, MANIP_COLOR_MAX, 4),
                 location="bottom", shrink=.85, aspect=30, pad=.13, extend="max",
                 label="Maximum collision-free Yoshikawa index")
    ax.set(xlabel="Chassis world X (m)", ylabel="Chassis world Y (m)",
           title="Maximum arm manipulability")
    orientation_inset(side, result.target)
    fig.suptitle(f"{target_label or 'Target'} — {format_target_pose(result.target)}")
    return fig


def get_parking_configuration(x, y, target_number=1, *, exact=False,
                              results=None):
    """Retrieve the best configuration at nearest grid cell (or exact XY).

    target_number is ONE-based. exact=False reads stored values only.
    exact=True solves only the requested parking pose, not the entire map.
    Returns a ParkingConfiguration or None when no candidate was accepted.
    """
    if results is None:
        results = map_results
    if not 1 <= target_number <= len(results):
        raise ValueError("target_number must be an existing 1-based target index.")
    if not np.all(np.isfinite([x,y])):
        raise ValueError("Parking coordinates must be finite.")
    r = results[target_number-1]
    if exact:
        return best_at_parking(x,y,r.yaws,r.target,r.base_function,
                               r.arm_function,r.mount,r.scene)
    if not (min(r.x) <= x <= max(r.x) and min(r.y) <= y <= max(r.y)):
        raise ValueError("Requested parking pose is outside the stored grid; use exact=True.")
    ix = int(np.argmin(np.abs(r.x-x)))
    iy = int(np.argmin(np.abs(r.y-y)))
    print(f"Requested ({x:.4f}, {y:.4f}); stored cell "
          f"({r.x[ix]:.4f}, {r.y[iy]:.4f}) m")
    if not r.reachable[iy,ix]:
        return None
    return ParkingConfiguration(float(r.x[ix]), float(r.y[iy]),
        float(r.best_yaws[iy,ix]), r.best_joints[iy,ix].copy(),
        float(r.maximum_values[iy,ix]), r.target.copy(), r.scene,
        r.base_function, r.mount.copy())


def print_parking_configuration(config):
    if config is None:
        print("No collision-free configuration found at the requested parking pose.")
        return
    print(f"Chassis XY (m): {config.x:.5f}, {config.y:.5f}")
    print(f"Chassis yaw (deg): {np.rad2deg(config.yaw):.3f}")
    print("Arm joints (rad):", np.round(config.joints, 6))
    print("Arm joints (deg):", np.round(config.joints_deg, 3))
    print(f"Yoshikawa index: {config.manipulability:.8g}")


# ============================================================
# WIRE FRAME VISUALIZATION
# ============================================================

def box_vertices(T, size):
    """Eight world-frame corners of a box with full side lengths size."""
    corners = np.array([[i,j,k] for i in (-1,1) for j in (-1,1)
                        for k in (-1,1)], float) * np.asarray(size)/2
    return corners @ T[:3,:3].T + T[:3,3]


def revolved_surface(T, rho, z, n=32):
    """Generate a surface of revolution in the given world-frame pose."""
    theta = np.linspace(0, 2*np.pi, n)
    rr, tt = np.meshgrid(rho, theta)
    zz = np.broadcast_to(z, rr.shape)
    local = np.stack([rr*np.cos(tt), rr*np.sin(tt), zz], axis=-1)
    return local @ T[:3,:3].T + T[:3,3]


def capsule_surface(T, radius, length):
    """Cylinder plus two hemispherical ends; length=0 gives a sphere."""
    a = np.linspace(-np.pi/2, 0, 10)
    b = np.linspace(0, np.pi/2, 10)
    rho = radius*np.cos(np.r_[a,b])
    z = np.r_[-length/2+radius*np.sin(a), length/2+radius*np.sin(b)]
    return revolved_surface(T, rho, z)


def plot_parking_configuration(config, *, show_capsules=True, show_keepouts=True,
                               title=None):
    """Return an interactive Plotly 3D figure; no IK or map recomputation.

    Use fig.show(renderer="browser") to open it in a browser. Drag to
    rotate, scroll to zoom, use the toolbar to pan or reset the view, and
    hover over the DH joint markers to see their angles and coordinates.
    """
    if config is None:
        raise ValueError("Cannot plot a parking pose with no accepted configuration.")
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError(
            "Interactive parking plots require Plotly: python -m pip install plotly"
        ) from exc
    from matplotlib.colors import to_hex

    fig = go.Figure()
    scene = config.scene
    T_base = np.asarray(config.base_function(config.x,config.y,config.yaw), float)
    T0 = T_base @ config.mount
    frames = arm_frames(config.joints)
    world_frames = T0 @ frames
    points = world_frames[:,:3,3]
    bounds = [points]

    def add_surface(world, color, name, group, showlegend=False, opacity=.20):
        """Add a transparent surface derived from the collision geometry."""
        fig.add_trace(go.Surface(
            x=world[:,:,0], y=world[:,:,1], z=world[:,:,2],
            surfacecolor=np.zeros(world.shape[:2]),
            colorscale=[[0,color],[1,color]], cmin=0, cmax=1,
            showscale=False, opacity=opacity, hoverinfo="skip",
            name=name, legendgroup=group, showlegend=showlegend,
        ))
        bounds.append(world.reshape(-1,3))

    def add_box(T, size, name, color, group, opacity, showlegend=True):
        corners = box_vertices(T,size)
        faces = np.array([[0,1,3,2],[4,5,7,6],[0,1,5,4],
                          [2,3,7,6],[0,2,6,4],[1,3,7,5]])
        triangles = np.concatenate([faces[:,[0,1,2]], faces[:,[0,2,3]]])
        fig.add_trace(go.Mesh3d(
            x=corners[:,0], y=corners[:,1], z=corners[:,2],
            i=triangles[:,0], j=triangles[:,1], k=triangles[:,2],
            color=color, opacity=opacity, hoverinfo="skip", flatshading=True,
            name=name, legendgroup=group, showlegend=showlegend,
        ))
        # Draw the twelve edges so the box is visually identifiable even
        # when its transparent faces are viewed from an oblique angle.
        edges = sorted({tuple(sorted((int(f[k]),int(f[(k+1)%4]))))
                        for f in faces for k in range(4)})
        edge_points = []
        for i,j in edges:
            edge_points.extend([corners[i], corners[j], [np.nan]*3])
        e = np.asarray(edge_points)
        fig.add_trace(go.Scatter3d(
            x=e[:,0], y=e[:,1], z=e[:,2], mode="lines",
            line=dict(color=color,width=3), name=name,
            legendgroup=group, showlegend=False, hoverinfo="skip",
        ))
        bounds.append(corners)

    # The black chain joins DH-frame origins and is the kinematic wireframe.
    # Joint q_i rotates about the Z axis of DH frame i-1. Its plotted
    # marker is therefore an axis origin, not necessarily a physical
    # joint-housing centroid. All seven DH origins are in the world frame.
    joint_names = [f"q{i}" for i in range(1,7)] + ["TCP"]
    hover = [f"Joint q{i+1}: {angle:.3f}°"
             for i,angle in enumerate(config.joints_deg)] + ["Achieved TCP"]
    fig.add_trace(go.Scatter3d(
        x=points[:,0], y=points[:,1], z=points[:,2],
        mode="lines+markers+text",
        line=dict(color="#111827", width=4, dash="dash"),
        marker=dict(size=5, color="#111827"),
        text=joint_names, textposition="top center",
        customdata=hover,
        hovertemplate=("%{customdata}<br>World X: %{x:.4f} m"
                       "<br>World Y: %{y:.4f} m"
                       "<br>World Z: %{z:.4f} m<extra></extra>"),
        name="DH joint origins",
    ))

    # Match the collision model exactly: use the same local capsule pose,
    # radius and centerline length. Toggle the transparent surfaces as one
    # group in the legend; their centerlines remain separately selectable.
    colors = plt.get_cmap("tab10")
    for idx,body in enumerate(scene.capsules):
        T = world_frames[body.frame] @ body.local_pose
        ends = np.array([[0,0,-body.length/2], [0,0,body.length/2]])
        ends = ends @ T[:3,:3].T + T[:3,3]
        color = to_hex(colors(body.frame))
        fig.add_trace(go.Scatter3d(
            x=ends[:,0], y=ends[:,1], z=ends[:,2],
            mode="lines+markers" if body.length < 1e-12 else "lines",
            line=dict(color=color, width=6), marker=dict(color=color,size=5),
            name="Capsule centerlines", legendgroup="centerlines",
            showlegend=(idx==0),
            hovertemplate=(f"{body.name}<br>Radius: {body.radius*1000:.1f} mm"
                           f"<br>Centerline: {body.length*1000:.1f} mm<extra></extra>"),
        ))
        bounds.append(ends)
        if show_capsules:
            add_surface(capsule_surface(T,body.radius,body.length),
                        color,"Collision capsules","capsules",idx==0)

    chassis_pose = T_base @ pose_transform([0,0,scene.size[2]/2])
    add_box(chassis_pose,scene.size,"Chassis","#758195","chassis",.15)

    # Desired target as a diamond marker, with its full orientation triad.
    # The achieved TCP is the last DH marker and can be inspected separately.
    p = config.target[:3,3]
    fig.add_trace(go.Scatter3d(
        x=[p[0]], y=[p[1]], z=[p[2]], mode="markers",
        marker=dict(color="#9333ea",size=7,symbol="diamond"),
        name="Desired TCP",
        hovertemplate="Desired TCP<br>X: %{x:.4f} m<br>Y: %{y:.4f} m<br>Z: %{z:.4f} m<extra></extra>",
    ))
    for k,(color,label) in enumerate([("red","TCP X"),("green","TCP Y"),("blue","TCP Z")]):
        direction = config.target[:3,k]
        end = p + .12*direction
        fig.add_trace(go.Scatter3d(
            x=[p[0],end[0]],y=[p[1],end[1]],z=[p[2],end[2]],
            mode="lines+text", text=["",label], textposition="top center",
            textfont=dict(color=color),
            line=dict(color=color,width=5),name=label,legendgroup=label,
            hoverinfo="skip",
        ))
        # Draw a small cone at the end of each axis. Unlike a screen-space
        # arrowhead this rotates together with the 3D scene.
        fig.add_trace(go.Cone(
            x=[end[0]],y=[end[1]],z=[end[2]],
            u=[direction[0]],v=[direction[1]],w=[direction[2]],
            anchor="tip",sizemode="absolute",sizeref=.022,
            colorscale=[[0,color],[1,color]],showscale=False,
            hoverinfo="skip",name=label,legendgroup=label,showlegend=False,
        ))
        bounds.append(np.vstack([p,end]))
    mount = T0[:3,3]
    fig.add_trace(go.Scatter3d(
        x=[mount[0]], y=[mount[1]], z=[mount[2]], mode="markers",
        marker=dict(color="gray",size=5,symbol="square"),
        name="Mount",hovertemplate="Mount<br>World Z: %{z:.4f} m<extra></extra>",
    ))

    if show_keepouts:
        for zone_idx,(zone,T,_) in enumerate(scene.obstacles):
            name = zone["name"]
            group = f"keepout_{zone_idx}"
            if zone["shape"] == "box":
                add_box(T,zone["size"],name,"#e68a28",group,.20)
            elif zone["shape"] == "sphere":
                add_surface(capsule_surface(T,zone["radius"],0),
                            "#e68a28",name,group,True,.23)
            else:
                # Revolve a rectangular profile with closed, flat end caps.
                radius, half = zone["radius"], zone["height"]/2
                world = revolved_surface(
                    T, np.array([0,radius,radius,0]),
                    np.array([-half,-half,half,half]),
                )
                add_surface(world,"#e68a28",name,group,True,.23)

    # Keep equal world scale and reserve a little room around the geometry.
    # aspectmode="data" keeps one meter the same length on all three axes.
    all_points = np.vstack(bounds)
    lo,hi = all_points.min(0),all_points.max(0)
    pad = max(.05,.06*float(np.max(hi-lo)))
    details = (
        f"<b>Parking pose</b><br>X = {config.x:.3f} m"
        f"<br>Y = {config.y:.3f} m<br>Yaw = {np.rad2deg(config.yaw):.1f}°"
        "<br><br><b>Arm joint angles</b><br>"
        + "<br>".join(f"q{i+1} = {angle:.2f}°"
                      for i,angle in enumerate(config.joints_deg))
        + f"<br><br><b>Manipulability</b><br>{config.manipulability:.6f}"
    )
    fig.update_layout(
        title=dict(text=title or "Collision-free UR5e configuration (approximate model)",
                   x=.5,xanchor="center"),
        template="plotly_white", autosize=True, height=740,
        margin=dict(l=10,r=10,t=65,b=65),
        scene=dict(
            domain=dict(x=[0,.77],y=[0,1]),
            xaxis=dict(title="World X (m)",range=[lo[0]-pad,hi[0]+pad]),
            yaxis=dict(title="World Y (m)",range=[lo[1]-pad,hi[1]+pad]),
            zaxis=dict(title="World Z (m)",range=[lo[2]-pad,hi[2]+pad]),
            aspectmode="data",
            camera=dict(eye=dict(x=1.45,y=-1.7,z=1.18),up=dict(x=0,y=0,z=1)),
            dragmode="orbit",
        ),
        annotations=[dict(x=.79,y=.95,xref="paper",yref="paper",
                          xanchor="left",yanchor="top",showarrow=False,
                          text=details,align="left",font=dict(size=13))],
        legend=dict(orientation="h",x=0,y=-.03,groupclick="togglegroup",
                    font=dict(size=11)),
        hoverlabel=dict(namelength=-1),
    )
    return fig

def show_parking_figure(fig, renderer="browser"):
    """Display a Plotly figure in a browser with orbit/zoom/pan controls."""
    fig.show(renderer=renderer, config=dict(scrollZoom=True,
                                            displaylogo=False,
                                            responsive=True))

# %% Initialize interactive parking selection

def enable_parking_selection(fig, result, target_number):

    ax = fig.axes[0]

    marker, = ax.plot(
        [], [],
        marker="o",
        markerfacecolor="none",
        markeredgecolor="cyan",
        markeredgewidth=2,
        markersize=10,
        linestyle="none",
    )

    # Coordinate display inside the figure.
    coordinate_text = ax.text(
        0.02, 0.98,
        "Click a parking position",
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=10,
        bbox=dict(facecolor="white", alpha=0.9),
        zorder=20,
    )

    def on_click(event):

        if event.inaxes != ax or event.button != 1:
            return

        # Find nearest evaluated grid cell.
        ix = np.argmin(np.abs(result.x - event.xdata))
        iy = np.argmin(np.abs(result.y - event.ydata))

        x = result.x[ix]
        y = result.y[iy]
        w = result.maximum_values[iy, ix]

        marker.set_data([x], [y])

        status = (
            f"Manipulability: {w:.6f}"
            if np.isfinite(w)
            else "Unreachable"
        )

        # Update the text within the figure.
        coordinate_text.set_text(
            f"Target: {target_number}\n"
            f"X: {x:.6f} m\n"
            f"Y: {y:.6f} m\n"
            f"{status}"
        )

        # Print coordinates for the parking query function.
        print(
            f"({target_number}, {x:.8f}, {y:.8f}),",
            flush=True
        )

        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)

# %% Calculate all maps -- run this cell once after model/target/grid changes

def calculate_all_maps(target_poses=TARGET_POSES):
    print("Building symbolic FK and reusable FCL geometry...",flush=True)
    base_function, arm_function, mount = build_kinematics()
    scene = CollisionScene()
    results = []
    for i,pose in enumerate(target_poses,1):
        target = make_target(pose)
        print(f"\nTarget {i}: {format_target_pose(target)}",flush=True)
        result = calculate_map(X_VALUES,Y_VALUES,YAW_VALUES,target,
                               base_function,arm_function,mount,scene)
        results.append(result)
        print(f"Green cells: {np.count_nonzero(result.reachable)}")
        for key,val in result.stats.items():
            if key != "collision_pairs":
                print(f"  {key}: {val}")
        # This diagnostic reports the first rejected pair for each branch.
        print("Most frequent collision pairs:",
              sorted(result.stats["collision_pairs"].items(),
                     key=lambda item:item[1],reverse=True)[:5])
    return results


# __name__ guard allows importing and testing helpers without running maps.
# When running individual VS Code/Spyder cells, run the first two cells
# (functions), then this calculation cell. It sets map_results for later cells.
if __name__ == "__main__":
    map_results = calculate_all_maps()
    targets = [r.target for r in map_results]
    reachable_maps = [r.reachable for r in map_results]
    winning_joints_maps = [r.best_joints for r in map_results]
    winning_yaw_maps = [r.best_yaws for r in map_results]
    manipulability_results = [
        (r.maximum_values,r.best_joints,r.best_yaws) for r in map_results
    ]
    # These aliases preserve the original final-target variable convention.
    map_x, map_y, map_yaws = map_results[-1].x, map_results[-1].y, map_results[-1].yaws
    map_target = targets[-1]
    reachable, winning_joints, winning_yaw = (
        reachable_maps[-1], winning_joints_maps[-1], winning_yaw_maps[-1])
    max_manipulability, max_manip_joints, max_manip_yaws = manipulability_results[-1]


# %% Plot stored reachability maps -- rerun without calculating IK

if __name__ == "__main__":
    reachability_figs = [plot_map(r, f"Target {i}")
                         for i,r in enumerate(map_results,1)]
    plt.show()


# %% Plot stored manipulability maps -- rerun without calculating IK

plt.close("all")

manipulability_figs = []

for i, result in enumerate(map_results, 1):

    fig = plot_manipulability_map(result, f"Target {i}")

    enable_parking_selection(fig, result, i)

    manipulability_figs.append(fig)

plt.show()

# %% Query parking poses and plot them separately -- edit coordinates here

# Each entry: (target number, chassis world x in meters, chassis world y in meters).
# Example: use positions of maximum manipulability for each target if this
# list is empty. Replace with your own parking positions of interest.
PARKING_POSES_OF_INTEREST = [
    # (1, 0.60, 1.00),
    # (3, 1.20, 0.70),

    # (1, 1.71, 0.46),
    # (2, 1.65, 0.52),
    # (3, 0.91, 0.42),
    # (4, 1.75, 0.85),
    # (5, 1.10, 0.58)

    (3, 1.57, 1.00),
    (3, 0.91, 1.55),
    (3, 0.24, 1.01),
    (3, 0.91, 0.38)

]
# False: use nearest grid cell; no new IK. True: solve only the exact XY.
EXACT_PARKING_QUERY = False
SHOW_COLLISION_CAPSULES = True
# "browser" opens each interactive figure in its own browser tab.
# Use "notebook_connected" or another installed Plotly renderer if desired.
PARKING_RENDERER = "browser"

if __name__ == "__main__":
    queries = PARKING_POSES_OF_INTEREST.copy()
    if not queries:
        for i,r in enumerate(map_results,1):
            if np.any(r.reachable):
                iy,ix = np.unravel_index(np.nanargmax(r.maximum_values),
                                         r.maximum_values.shape)
                queries.append((i,r.x[ix],r.y[iy]))
    parking_configurations = []
    parking_figs = []
    for i,x,y in queries:
        print(f"\nTarget {i} — parking query")
        config = get_parking_configuration(x,y,i,exact=EXACT_PARKING_QUERY)
        print_parking_configuration(config)
        if config is not None:
            parking_configurations.append(config)
            fig = plot_parking_configuration(
                config,show_capsules=SHOW_COLLISION_CAPSULES,
                title=f"Target {i} — parking ({config.x:.3f}, {config.y:.3f}) m")
            parking_figs.append(fig)
            show_parking_figure(fig, renderer=PARKING_RENDERER)

# %%
