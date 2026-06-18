#!/usr/bin/env python3

import json
import math
from pathlib import Path

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32
from cv_bridge import CvBridge


class LaneDetector(Node):
    def __init__(self):
        super().__init__('lane_detector')

        self.declare_parameters('', [
            ('camera_topic', '/camera/image_raw'),
            ('ipm_config_path', ''),

            ('white_h_min', 0),
            ('white_h_max', 180),
            ('white_s_min', 0),
            ('white_s_max', 60),
            ('white_v_min', 195),
            ('white_v_max', 255),

            ('yellow_h_min', 15),
            ('yellow_h_max', 45),
            ('yellow_s_min', 70),
            ('yellow_s_max', 255),
            ('yellow_v_min', 110),
            ('yellow_v_max', 255),

            ('lane_width_m', 0.21),
            ('px_per_meter', 600.0),
            ('look_ahead_row', 0.78),
            ('min_pixels', 70),
            ('publish_debug', True),
        ])

        gp = self.get_parameter

        self.camera_topic = gp('camera_topic').value
        self.ipm_config_path = gp('ipm_config_path').value

        self.white_lower = np.array([
            gp('white_h_min').value,
            gp('white_s_min').value,
            gp('white_v_min').value
        ], dtype=np.uint8)

        self.white_upper = np.array([
            gp('white_h_max').value,
            gp('white_s_max').value,
            gp('white_v_max').value
        ], dtype=np.uint8)

        self.yellow_lower = np.array([
            gp('yellow_h_min').value,
            gp('yellow_s_min').value,
            gp('yellow_v_min').value
        ], dtype=np.uint8)

        self.yellow_upper = np.array([
            gp('yellow_h_max').value,
            gp('yellow_s_max').value,
            gp('yellow_v_max').value
        ], dtype=np.uint8)

        self.lane_width_m = float(gp('lane_width_m').value)
        self.px_per_meter = float(gp('px_per_meter').value)
        self.look_ahead_row = float(gp('look_ahead_row').value)
        self.min_pixels = int(gp('min_pixels').value)
        self.debug_enabled = bool(gp('publish_debug').value)

        self.src_norm = np.float32([
            [0.3969, 0.6625],
            [0.6266, 0.6542],
            [0.9313, 0.9896],
            [0.1203, 0.9854],
        ])

        self.dst_margin = 0.30
        self.M = None
        self.last_size = None

        self.load_ipm()

        self.bridge = CvBridge()

        self.error_pub = self.create_publisher(Float32, '/lane_error', 10)

        self.debug_pub = None
        if self.debug_enabled:
            self.debug_pub = self.create_publisher(Image, '/lane/debug_image', 10)

        self.sub = self.create_subscription(Image, self.camera_topic, self.on_image, 10)

        self.get_logger().info(
            f'lane_detector listo. camera_topic={self.camera_topic}, publica /lane_error'
        )

    def load_ipm(self):
        if not self.ipm_config_path:
            return

        path = Path(self.ipm_config_path)

        if not path.exists():
            self.get_logger().warn(f'No existe IPM JSON: {self.ipm_config_path}')
            return

        try:
            with path.open('r', encoding='utf-8') as f:
                cfg = json.load(f)

            if 'points_norm' in cfg:
                self.src_norm = np.float32(cfg['points_norm'])
            elif 'points_px' in cfg and 'image_size' in cfg:
                w0 = float(cfg['image_size']['w'])
                h0 = float(cfg['image_size']['h'])
                pts = cfg['points_px']
                self.src_norm = np.float32([[x / w0, y / h0] for x, y in pts])

            self.dst_margin = float(cfg.get('dst_margin', self.dst_margin))
            self.get_logger().info(f'IPM cargado desde {self.ipm_config_path}')

        except Exception as e:
            self.get_logger().warn(f'No se pudo leer IPM JSON: {e}')

    def build_ipm(self, w, h):
        src = np.float32([
            [self.src_norm[0][0] * w, self.src_norm[0][1] * h],
            [self.src_norm[1][0] * w, self.src_norm[1][1] * h],
            [self.src_norm[2][0] * w, self.src_norm[2][1] * h],
            [self.src_norm[3][0] * w, self.src_norm[3][1] * h],
        ])

        m = self.dst_margin
        dst = np.float32([
            [m * w, 0],
            [(1.0 - m) * w, 0],
            [(1.0 - m) * w, h],
            [m * w, h],
        ])

        self.M = cv2.getPerspectiveTransform(src, dst)
        self.last_size = (w, h)

    def clean_mask(self, mask):
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    def get_x_from_mask(self, mask, y, band=20):
        h, _ = mask.shape[:2]

        y1 = max(0, y - band)
        y2 = min(h, y + band)

        roi = mask[y1:y2, :]
        _, xs = np.where(roi > 0)

        if len(xs) < self.min_pixels:
            return None

        return float(np.median(xs))

    def estimate_center(self, x_white, x_yellow, robot_center):
        lane_width_px = self.lane_width_m * self.px_per_meter

        # Regla de pista: amarillo izquierda, blanco derecha.
        if x_white is not None and x_yellow is not None:
            if x_yellow < x_white:
                return 0.5 * (x_yellow + x_white)
            return None

        # Si solo ve amarillo, se asume como lado izquierdo.
        if x_yellow is not None:
            return x_yellow + lane_width_px / 2.0

        # Si solo ve blanco, se asume como lado derecho.
        if x_white is not None:
            return x_white - lane_width_px / 2.0

        return None

    def publish_nan(self):
        msg = Float32()
        msg.data = float('nan')
        self.error_pub.publish(msg)

    def on_image(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'Error convirtiendo imagen: {e}')
            self.publish_nan()
            return

        h, w = frame.shape[:2]

        if self.M is None or self.last_size != (w, h):
            self.build_ipm(w, h)

        bird = cv2.warpPerspective(frame, self.M, (w, h))
        hsv = cv2.cvtColor(bird, cv2.COLOR_BGR2HSV)

        white_mask = cv2.inRange(hsv, self.white_lower, self.white_upper)
        yellow_mask = cv2.inRange(hsv, self.yellow_lower, self.yellow_upper)

        white_mask = self.clean_mask(white_mask)
        yellow_mask = self.clean_mask(yellow_mask)

        y = int(np.clip(self.look_ahead_row, 0.0, 1.0) * (h - 1))
        robot_center = w / 2.0

        x_white = self.get_x_from_mask(white_mask, y)
        x_yellow = self.get_x_from_mask(yellow_mask, y)

        center_px = self.estimate_center(x_white, x_yellow, robot_center)

        if center_px is None or not math.isfinite(center_px):
            self.publish_nan()
            self.publish_debug(bird, y, x_white, x_yellow, None, float('nan'))
            return

        error_px = center_px - robot_center
        error_m = error_px / self.px_per_meter

        out = Float32()
        out.data = float(error_m)
        self.error_pub.publish(out)

        self.publish_debug(bird, y, x_white, x_yellow, center_px, error_m)

    def publish_debug(self, img, y, x_white, x_yellow, center_px, error_m):
        if not self.debug_enabled or self.debug_pub is None:
            return

        dbg = img.copy()
        h, w = dbg.shape[:2]

        cv2.line(dbg, (0, y), (w - 1, y), (255, 255, 255), 1)
        cv2.line(dbg, (w // 2, 0), (w // 2, h - 1), (255, 0, 0), 2)

        if x_white is not None:
            cv2.circle(dbg, (int(x_white), y), 7, (255, 255, 255), -1)

        if x_yellow is not None:
            cv2.circle(dbg, (int(x_yellow), y), 7, (0, 255, 255), -1)

        if center_px is not None:
            cv2.circle(dbg, (int(center_px), y), 8, (0, 255, 0), -1)

        text = 'error: nan' if not math.isfinite(error_m) else f'error: {error_m:.3f} m'
        cv2.putText(dbg, text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        try:
            dbg_msg = self.bridge.cv2_to_imgmsg(dbg, encoding='bgr8')
            self.debug_pub.publish(dbg_msg)
        except Exception:
            pass


def main(args=None):
    rclpy.init(args=args)
    node = LaneDetector()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

