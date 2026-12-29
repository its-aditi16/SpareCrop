"""Takes field photos, decides where to spray, and sends the commands to the sprayer."""
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, MultiArrayDimension, UInt8MultiArray

from sparecrop.data import normalise
from sparecrop.decide import SPRAY, decide
from sparecrop.overlay import paint_decisions


class DecisionNode(Node):
    """/field/image in; spray map, overlay, nozzle commands and timing out."""

    def __init__(self):
        super().__init__("decision_node")
        self.rule = {"cell": self.declare_parameter("cell", 32).value,
                     "weed_min": self.declare_parameter("weed_min", 0.05).value,
                     "crop_limit": self.declare_parameter("crop_limit", 0.0).value,
                     "margin": self.declare_parameter("margin", 1).value}
        path = self.declare_parameter("model", "").value
        self.model = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.bridge = CvBridge()
        self.map_out = self.create_publisher(Image, "/sparecrop/spray_map", 10)
        self.overlay_out = self.create_publisher(Image, "/sparecrop/overlay", 10)
        self.command_out = self.create_publisher(UInt8MultiArray, "/sprayer/command", 10)
        self.timing_out = self.create_publisher(Float32MultiArray, "/sparecrop/timing_ms", 10)
        self.create_subscription(Image, "/field/image", self.on_photo, 10)
        self.get_logger().info(f"ready: {Path(path).name}, {json.dumps(self.rule)}")

    def on_photo(self, message: Image) -> None:
        """One photo in, one set of decisions out."""
        start = time.perf_counter()
        photo = self.bridge.imgmsg_to_cv2(message, "rgb8")
        p = self.model.run(None, {"photo": normalise(photo)[None]})[0][0]
        seen = time.perf_counter()
        action = decide(p[1], p[2], **self.rule).astype(np.uint8)
        done = time.perf_counter()

        command = UInt8MultiArray(data=(action == SPRAY).astype(np.uint8).ravel().tolist())
        command.layout.dim = [MultiArrayDimension(label=n, size=s) for n, s in zip(("rows", "nozzles"), action.shape)]
        self.command_out.publish(command)  # first, because the sprayer is what cannot wait
        self.timing_out.publish(Float32MultiArray(data=[1000 * (seen - start), 1000 * (done - seen)]))
        for publisher, picture, encoding in ((self.overlay_out, paint_decisions(photo, action, self.rule["cell"]), "rgb8"),
                                             (self.map_out, action, "mono8")):
            out = self.bridge.cv2_to_imgmsg(picture, encoding)
            out.header = message.header
            publisher.publish(out)


def main() -> None:
    rclpy.init()
    node = DecisionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
