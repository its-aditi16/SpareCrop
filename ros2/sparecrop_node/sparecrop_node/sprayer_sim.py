"""A pretend sprayer. It counts the spray it would use; no real sprayer is controlled."""
import json

import rclpy
from rclpy.node import Node
from std_msgs.msg import String, UInt8MultiArray


class SprayerSim(Node):
    """/sprayer/command in; running totals out."""

    def __init__(self):
        super().__init__("sprayer_sim")
        self.photos = self.sprayed = self.cells = 0
        self.status_out = self.create_publisher(String, "/sprayer/status", 10)
        self.create_subscription(UInt8MultiArray, "/sprayer/command", self.on_command, 10)

    def on_command(self, command: UInt8MultiArray) -> None:
        """Open the commanded nozzles and update the totals."""
        self.photos += 1
        self.sprayed += sum(command.data)
        self.cells += len(command.data)
        status = {"photos": self.photos, "cells_sprayed": self.sprayed, "cells": self.cells,
                  "spray_saved_percent": round(100 * (1 - self.sprayed / self.cells), 2)}
        self.status_out.publish(String(data=json.dumps(status)))


def main() -> None:
    rclpy.init()
    try:
        rclpy.spin(SprayerSim())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
