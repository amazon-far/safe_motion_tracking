#!/usr/bin/env python3
"""Minimal hardware smoke test for the Unitree G1."""

import math
import signal

import rclpy
from g1_control_msgs.msg import RobotCommand, RobotState
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Empty
from unitree_hg.msg import LowState

TEST_JOINT_INDEX = 4  # left_ankle_pitch_joint
AMPLITUDE = 0.2  # radians
PERIOD = 5.0  # seconds
CONTROL_PERIOD = 0.02  # 50 Hz
SELECT_MASK = 1 << 3

KP = [100.0, 100.0, 100.0, 150.0, 40.0, 40.0] * 2
KP += [150.0] * 3 + ([40.0] * 4 + [4.0] * 3) * 2
KD = [2.0, 2.0, 2.0, 4.0, 2.0, 2.0] * 2
KD += [4.0] * 3 + ([5.0] * 4 + [0.2] * 3) * 2


class HardwareDebuggingNode(Node):
    def __init__(self):
        super().__init__("hardware_debugging_node")

        best_effort = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        reliable = QoSProfile(depth=1)

        self.create_subscription(
            RobotState,
            "/g1_control/robot_state",
            self.robot_state_callback,
            best_effort,
        )
        self.create_subscription(
            LowState,
            "/lowstate",
            self.low_state_callback,
            best_effort,
        )
        self.robot_command_pub = self.create_publisher(
            RobotCommand,
            "/g1_control/robot_command",
            best_effort,
        )
        self.estop_pub = self.create_publisher(
            Empty,
            "/g1_control/emergency_stop",
            reliable,
        )

        self.last_robot_state = None
        self.start_time = None
        self.start_q = None
        self.previous_keys = 0
        self.killed = False
        self.create_timer(CONTROL_PERIOD, self.control_loop)

        self.get_logger().info(
            "Waiting for robot state; left ankle pitch will oscillate "
            "+/-0.2 rad. SELECT or Ctrl+C stops the robot."
        )

    def robot_state_callback(self, msg):
        self.last_robot_state = msg

    def low_state_callback(self, msg):
        keys = int(msg.wireless_remote[2]) | (int(msg.wireless_remote[3]) << 8)
        new_presses = keys & ~self.previous_keys
        self.previous_keys = keys
        if new_presses & SELECT_MASK:
            self.stop_robot("SELECT pressed; stopping robot")

    def stop_robot(self, reason):
        if self.killed:
            return
        self.get_logger().warn(reason)
        self.killed = True
        self.estop_pub.publish(Empty())

    def now_seconds(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def control_loop(self):
        if self.killed:
            return
        if self.last_robot_state is None:
            self.get_logger().info(
                "Waiting for robot state...", throttle_duration_sec=1.0
            )
            return
        if self.start_time is None:
            self.start_time = self.now_seconds()
            self.start_q = list(self.last_robot_state.q)
            self.get_logger().info(
                "Robot state received; holding the measured pose and "
                f"oscillating joint {TEST_JOINT_INDEX}"
            )
        elapsed = self.now_seconds() - self.start_time
        q_target = list(self.start_q)
        q_target[TEST_JOINT_INDEX] += AMPLITUDE * math.sin(
            2.0 * math.pi * elapsed / PERIOD
        )

        msg = RobotCommand()
        msg.q = q_target
        msg.kp = KP
        msg.kd = KD
        self.robot_command_pub.publish(msg)
        self.get_logger().info(
            f"commanded={q_target[TEST_JOINT_INDEX]:.3f}, "
            f"measured={self.last_robot_state.q[TEST_JOINT_INDEX]:.3f}",
            throttle_duration_sec=1.0,
        )


def main(args=None):
    rclpy.init(args=args)
    node = HardwareDebuggingNode()

    shutting_down = False

    def sigint_handler(signum, frame):
        nonlocal shutting_down
        if shutting_down:
            return
        shutting_down = True

        node.stop_robot("Ctrl+C received; stopping robot")
        rclpy.spin_once(node, timeout_sec=0.1)
        rclpy.shutdown()

    signal.signal(signal.SIGINT, sigint_handler)

    try:
        rclpy.spin(node)
    finally:
        if rclpy.ok():
            node.stop_robot("Node exiting; stopping robot")
            rclpy.spin_once(node, timeout_sec=0.1)
            rclpy.shutdown()
        node.destroy_node()


if __name__ == "__main__":
    main()
