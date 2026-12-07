# Standard-library modules for networking and parsing replies.
import ast
import ipaddress
import socket

# Numerical arrays, symbolic transforms, plotting, and rotation conversion.
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.spatial.transform import Rotation


# ========================= USER SETTINGS =========================

ROBOT_IP = "192.168.1.10"  # Replace with the robot or URSim IP.
PC_IP = "192.168.1.20"     # Replace with the PC address visible to the robot.
PC_PORT = 50010            # Python listens here; the robot connects to it.

# Test every combination of these X and Y coordinates.
X_VALUES = np.linspace(1.0, 100.0, 100)
Y_VALUES = np.linspace(1.0, 100.0, 100)

# 100 unique headings; exclude the duplicate heading at 2*pi.
YAW_VALUES = np.linspace(
    0.0, 2 * np.pi, 100, endpoint=False
)

# Fixed world-frame target: meters and rotation-vector radians.
TARGET_POSE = [
    50.0, 50.0, 2.0,
    np.pi / 2, np.pi / 2, np.pi / 2,
]

# Arm base origin above the floor-level chassis origin.
# Mount rotation is identity in this example.
MOUNT_HEIGHT = 0.515

# Flange-to-TCP offset: [x,y,z,rx,ry,rz].
# Passed explicitly to UR functions; zero means flange TCP.
TCP_OFFSET = [0.0] * 6

# Fixed joint reference used for solution selection.
Q_NEAR = np.deg2rad([
    40, -60, -60, 80, 40, 40
]).tolist()

# Python's acceptance tolerances for returned controller FK.
POSITION_TOL = 1e-5  # meters
ANGLE_TOL = 1e-4     # radians

# Maximum wait for a network connection or reply.
SOCKET_TIMEOUT = 30.0


def pose_to_matrix(pose):
    """Convert [x,y,z,rx,ry,rz] to a homogeneous transform."""
    T = np.eye(4)
    T[:3, 3] = pose[:3]
    T[:3, :3] = Rotation.from_rotvec(
        pose[3:]
    ).as_matrix()
    return T


def matrix_to_pose(T):
    """Convert a homogeneous transform to UR's six-number pose."""
    rotation_vector = Rotation.from_matrix(
        T[:3, :3]
    ).as_rotvec()

    # Join XYZ position and the three rotation-vector components.
    return np.r_[T[:3, 3], rotation_vector].tolist()


def build_base_transform():
    """Create a numerical world-to-arm-base pose function using SymPy."""

    x, y, yaw = sp.symbols("x y yaw", real=True)

    base = sp.Matrix([
        [sp.cos(yaw), -sp.sin(yaw), 0, x],
        [sp.sin(yaw),  sp.cos(yaw), 0, y],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])

    mount = sp.eye(4)
    mount[2, 3] = sp.Rational(str(MOUNT_HEIGHT))

    # The returned function accepts numerical x, y, yaw.
    # Its result is the arm base pose in the world frame.
    return sp.lambdify(
        (x, y, yaw),
        base * mount,
        modules="numpy",
        cse=True,
    )


def make_controller_program():
    """Generate the URScript calculation service."""

    # Validate the address before inserting it into URScript.
    ipaddress.IPv4Address(PC_IP)

    # Python builds this string; the UR controller executes its contents.
    #
    # Requests contain seven numbers:
    #   request ID, followed by the six target-pose components.
    #
    # Responses contain fourteen numbers:
    #   request ID, success flag, six joint angles, six FK pose components.
    #
    # Request ID -1 asks the service to finish.
    #
    # The controller uses tighter tolerances than Python's acceptance
    # checks, leaving margin for text-format rounding in the reply.
    return f"""def taspro_ik_service():
  qref = {Q_NEAR}
  tcp_offset = p{TCP_OFFSET}
  connected = socket_open("{PC_IP}", {PC_PORT}, "ik")
  if connected:
    running = True
    while running:
      request = socket_read_ascii_float(7, "ik", 10)
      if request[0] == 7:
        request_id = request[1]
        if request_id < 0:
          running = False
        else:
          target = p[request[2], request[3], request[4], request[5], request[6], request[7]]
          valid = get_inverse_kin_has_solution(target, qnear=qref, maxPositionError={POSITION_TOL / 10}, maxOrientationError={ANGLE_TOL / 10}, tcp=tcp_offset)
          if valid:
            qsol = get_inverse_kin(target, qnear=qref, maxPositionError={POSITION_TOL / 10}, maxOrientationError={ANGLE_TOL / 10}, tcp=tcp_offset)
            achieved = get_forward_kin(qsol, tcp=tcp_offset)
            reply = [request_id, 1, qsol[0], qsol[1], qsol[2], qsol[3], qsol[4], qsol[5], achieved[0], achieved[1], achieved[2], achieved[3], achieved[4], achieved[5]]
          else:
            reply = [request_id, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
          end
          socket_send_line(to_str(reply), "ik")
        end
      elif request[0] == 0:
        running = False
      else:
        textmsg("TASPRO IK service: incomplete request")
        running = False
      end
    end
    socket_close("ik")
  else:
    textmsg("TASPRO IK service: cannot connect to PC")
  end
end
"""


def query_controller(
    connection, reader, request_id, target_pose
):
    """Send one target and receive the UR checker's result."""

    # UR's ASCII reader expects comma-separated numbers in parentheses.
    values = [request_id, *target_pose]
    message = "(" + ",".join(
        format(float(value), ".17g")
        for value in values
    ) + ")\n"

    connection.sendall(message.encode("ascii"))

    # Read one complete newline-terminated controller response.
    line = reader.readline(4096)

    if not line.endswith(b"\n"):
        raise ConnectionError(
            "Incomplete controller reply. Check the robot log."
        )

    # literal_eval reads the returned numeric list without executing code.
    try:
        values = np.asarray(
            ast.literal_eval(line.decode("ascii").strip()),
            dtype=float,
        )
    except (ValueError, SyntaxError, TypeError) as exc:
        raise ConnectionError(
            "Malformed controller reply."
        ) from exc

    # Communication failures must abort rather than become red cells.
    if values.shape != (14,) or not np.all(np.isfinite(values)):
        raise ConnectionError("Invalid controller reply.")

    if values[0] != request_id or values[1] not in (0, 1):
        raise ConnectionError(
            "Reply ID or status does not match the query."
        )

    if values[1] == 0:
        return None

    joints = values[2:8]
    achieved_transform = pose_to_matrix(values[8:14])

    return joints, achieved_transform


def calculate_map(
    connection,
    reader,
    target,
    base_function,
    x_values,
    y_values,
    yaw_values,
):
    """Test fixed chassis poses using native controller IK."""

    # Array rows represent Y; columns represent X.
    shape = (len(y_values), len(x_values))
    reachable = np.zeros(shape, dtype=bool)

    # Keep the first verified solution for each green cell.
    winning_yaw = np.full(shape, np.nan)
    winning_joints = np.full(shape + (6,), np.nan)

    request_id = 0

    for iy, y in enumerate(y_values):
        for ix, x in enumerate(x_values):
            for yaw in yaw_values:

                # This is a hypothetical parking pose.
                # The physical chassis stays in place during calculations.
                T_world_arm = np.asarray(
                    base_function(x, y, yaw),
                    dtype=float,
                )

                R = T_world_arm[:3, :3]
                p = T_world_arm[:3, 3]

                # Convert the world target to the controller's arm Base frame.
                # This is inverse(T_world_arm) @ target.
                target_arm = np.eye(4)
                target_arm[:3, :3] = R.T @ target[:3, :3]
                target_arm[:3, 3] = (
                    R.T @ (target[:3, 3] - p)
                )

                request_id += 1

                answer = query_controller(
                    connection,
                    reader,
                    request_id,
                    matrix_to_pose(target_arm),
                )

                if answer is None:
                    continue

                joints, achieved = answer

                # Verify using the controller's returned calibrated FK pose.
                position_error = np.linalg.norm(
                    target_arm[:3, 3] - achieved[:3, 3]
                )

                R_err = (
                    target_arm[:3, :3]
                    @ achieved[:3, :3].T
                )
                angle_error = np.linalg.norm(
                    Rotation.from_matrix(R_err).as_rotvec()
                )

                if (
                    position_error <= POSITION_TOL
                    and angle_error <= ANGLE_TOL
                ):
                    reachable[iy, ix] = True
                    winning_yaw[iy, ix] = yaw
                    winning_joints[iy, ix] = joints

                    # A single successful heading establishes a green cell.
                    break

        print(
            f"Y row {iy + 1}/{len(y_values)}; "
            f"controller queries: {request_id}",
            flush=True,
        )

    return reachable, winning_yaw, winning_joints


def plot_map(reachable):
    """Plot the fixed-base XY grid as a binary heat map."""

    dx = X_VALUES[1] - X_VALUES[0]
    dy = Y_VALUES[1] - Y_VALUES[0]

    # Each sampled coordinate lies at its cell center.
    extent = [
        X_VALUES[0] - dx / 2,
        X_VALUES[-1] + dx / 2,
        Y_VALUES[0] - dy / 2,
        Y_VALUES[-1] + dy / 2,
    ]

    cmap = ListedColormap(["red", "green"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], 2)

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

    ax.plot(
        TARGET_POSE[0],
        TARGET_POSE[1],
        "k*",
        ms=12,
        label="Target XY projection",
    )

    ax.set(
        xlabel="Hypothetical chassis X (m)",
        ylabel="Hypothetical chassis Y (m)",
        title="UR controller IK: a solution at any sampled yaw",
    )

    bar = fig.colorbar(image, ax=ax, ticks=[0, 1])
    bar.ax.set_yticklabels([
        "No verified solution",
        "Verified solution",
    ])

    ax.legend()
    fig.tight_layout()
    plt.show()


def main():
    base_function = build_base_transform()
    target = pose_to_matrix(TARGET_POSE)

    # Start listening before launching the controller program.
    with socket.socket(
        socket.AF_INET, socket.SOCK_STREAM
    ) as server:

        server.setsockopt(
            socket.SOL_SOCKET, socket.SO_REUSEADDR, 1
        )

        # Listen on all local network interfaces.
        server.bind(("0.0.0.0", PC_PORT))
        server.listen(1)
        server.settimeout(SOCKET_TIMEOUT)

        # Upload the calculation service through the primary interface.
        # This replaces a currently running primary program.
        with socket.create_connection(
            (ROBOT_IP, 30001),
            timeout=SOCKET_TIMEOUT,
        ) as primary:
            primary.sendall(
                make_controller_program().encode("ascii")
            )

        print(
            "Waiting for the controller to connect...",
            flush=True,
        )

        connection, peer = server.accept()
        print("Controller connected:", peer, flush=True)

        with connection:
            connection.settimeout(SOCKET_TIMEOUT)

            # Send small query packets promptly.
            connection.setsockopt(
                socket.IPPROTO_TCP, socket.TCP_NODELAY, 1
            )

            with connection.makefile("rb") as reader:
                try:
                    result = calculate_map(
                        connection,
                        reader,
                        target,
                        base_function,
                        X_VALUES,
                        Y_VALUES,
                        YAW_VALUES,
                    )

                finally:
                    # Ask the calculation service to exit.
                    try:
                        connection.sendall(
                            b"(-1,0,0,0,0,0,0)\n"
                        )
                    except OSError:
                        pass

    reachable, winning_yaw, winning_joints = result

    print(
        f"Green cells: {np.count_nonzero(reachable)} "
        f"/ {reachable.size}"
    )

    plot_map(reachable)

    return reachable, winning_yaw, winning_joints


if __name__ == "__main__":
    main()