"""Plays validation photos as a robot driving down the crop rows, and records what came back.

The next photo is sent only after the last one has been handled, so none is dropped on a slow computer.
"""
import json
import time
from pathlib import Path

import numpy as np
import rclpy
from cv_bridge import CvBridge
from PIL import Image as Picture
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, String

from sparecrop.data import field_passes, group_of


class FieldPlayer(Node):
    """/field/image out; spray map, timing and sprayer totals in."""

    def __init__(self):
        super().__init__("field_player")
        self.folder = Path(self.declare_parameter("photos", "").value)
        self.record = Path(self.declare_parameter("record", "").value)
        groups = self.declare_parameter("groups", ["06-05/P0037822"]).value
        names = sorted(p.name for p in self.folder.glob("*.png"))
        self.route = [n for g in groups for strip in field_passes([x for x in names if group_of(x) == g]) for n in strip]
        self.bridge, self.current, self.log, self.sent = CvBridge(), 0, [], None
        self.answer: dict = {}
        self.photo_out = self.create_publisher(Image, "/field/image", 10)
        self.create_subscription(Image, "/sparecrop/spray_map", lambda m: self.collect("map", m), 10)
        self.create_subscription(Float32MultiArray, "/sparecrop/timing_ms", lambda m: self.collect("timing", m), 10)
        self.create_subscription(String, "/sprayer/status", lambda m: self.collect("status", m), 10)
        self.timer = self.create_timer(0.5, self.start)

    def start(self) -> None:
        """Wait until the other two nodes are listening, then send the first photo."""
        if self.photo_out.get_subscription_count() and self.count_publishers("/sprayer/status"):
            self.timer.cancel()
            self.send()

    def send(self) -> None:
        name = self.route[self.current]
        message = self.bridge.cv2_to_imgmsg(np.array(Picture.open(self.folder / name).convert("RGB")), "rgb8")
        message.header.frame_id = name
        message.header.stamp = self.get_clock().now().to_msg()
        self.answer, self.sent = {}, time.perf_counter()
        self.photo_out.publish(message)

    def collect(self, key: str, message) -> None:
        """Keep the three replies to a photo. When all are here, save them and move on."""
        self.answer[key] = message
        if len(self.answer) < 3:
            return
        total = 1000 * (time.perf_counter() - self.sent)
        action = self.bridge.imgmsg_to_cv2(self.answer["map"], "mono8")
        name = self.answer["map"].header.frame_id
        assert name == self.route[self.current], "the reply belongs to another photo"
        model_ms, decide_ms = self.answer["timing"].data
        status = json.loads(self.answer["status"].data)
        self.log.append({"photo": name, "model_ms": round(model_ms, 1), "decide_ms": round(decide_ms, 1),
                         "round_trip_ms": round(total, 1), "unsure": int((action == 2).sum()), **status,
                         "action": action.tolist()})
        self.get_logger().info(f"{len(self.log)}/{len(self.route)} {name}: {total / 1000:.1f} s, {self.answer['status'].data}")
        self.current += 1
        if self.current < len(self.route):
            self.send()
        else:
            self.record.parent.mkdir(parents=True, exist_ok=True)
            self.record.write_text(json.dumps(self.log), encoding="utf-8")
            self.get_logger().info(f"saved {self.record}")
            raise SystemExit


def main() -> None:
    rclpy.init()
    try:
        rclpy.spin(FieldPlayer())
    except (KeyboardInterrupt, SystemExit, rclpy.executors.ExternalShutdownException):
        pass
