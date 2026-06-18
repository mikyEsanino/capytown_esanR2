#!/usr/bin/env python3
"""CapyTown lane_controller — RC-2 Lane Following.

Entrada:
  /lane_error  std_msgs/Float32

Salida:
  /cmd_vel     geometry_msgs/Twist

Convencion:
  /lane_error > 0 significa que el centro del carril esta a la derecha del robot.
  Entonces el robot debe girar a la derecha.
  En ROS, girar derecha es angular.z negativo.
  Por eso se usa: w = -(P + I + D)
"""

import math

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
from geometry_msgs.msg import Twist


class LaneController(Node):
    def __init__(self):
        super().__init__('lane_controller')

        self.declare_parameters('', [
            ('kp', 1.8),
            ('ki', 0.0),
            ('kd', 0.05),
            ('linear_speed', 0.06),
            ('max_angular', 0.45),
            ('integral_limit', 0.5),
            ('error_timeout', 0.5),
            ('control_rate', 30.0),
        ])

        gp = self.get_parameter
        self.kp = gp('kp').value
        self.ki = gp('ki').value
        self.kd = gp('kd').value
        self.v = gp('linear_speed').value
        self.max_w = gp('max_angular').value
        self.i_limit = gp('integral_limit').value
        self.timeout = gp('error_timeout').value
        rate = gp('control_rate').value

        self.error = None
        self.last_error = 0.0
        self.i_acc = 0.0
        self.last_stamp = self.get_clock().now()
        self.last_rx = self.get_clock().now()

        self.sub = self.create_subscription(Float32, '/lane_error', self.on_error, 10)
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.timer = self.create_timer(1.0 / rate, self.control_loop)

        self.get_logger().info(
            f'lane_controller listo: kp={self.kp}, ki={self.ki}, kd={self.kd}, v={self.v}'
        )

    def on_error(self, msg):
        e = float(msg.data)

        if not math.isfinite(e):
            self.error = None
            self.i_acc = 0.0
            return

        self.error = e
        self.last_rx = self.get_clock().now()

    def control_loop(self):
        now = self.get_clock().now()
        dt = (now - self.last_stamp).nanoseconds * 1e-9
        self.last_stamp = now

        if dt <= 0.0:
            return

        age = (now - self.last_rx).nanoseconds * 1e-9

        if self.error is None or age > self.timeout:
            self.pub.publish(Twist())
            self.i_acc = 0.0
            return

        e = self.error

        p = self.kp * e

        self.i_acc += e * dt
        self.i_acc = max(-self.i_limit, min(self.i_limit, self.i_acc))
        i = self.ki * self.i_acc

        d = self.kd * ((e - self.last_error) / dt)

        w = -(p + i + d)
        w = max(-self.max_w, min(self.max_w, w))

        self.last_error = e

        cmd = Twist()
        cmd.linear.x = self.v
        cmd.angular.z = w
        self.pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = LaneController()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

