#!/usr/bin/env python3
import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2


class MapDownsamplerNode:
    def __init__(self):
        self.input_topic = rospy.get_param("~input_topic", "/map")
        self.output_topic = rospy.get_param("~output_topic", "/map_foxglove")
        self.stride = max(1, int(rospy.get_param("~stride", 8)))

        self.publisher = rospy.Publisher(self.output_topic, PointCloud2, queue_size=1)
        self.subscriber = rospy.Subscriber(self.input_topic, PointCloud2, self.callback, queue_size=1)

        rospy.loginfo(
            "map_downsampler_node started: %s -> %s (stride=%d)",
            self.input_topic,
            self.output_topic,
            self.stride,
        )

    def callback(self, message):
        if message.point_step <= 0 or len(message.data) == 0:
            return

        total_points = len(message.data) // message.point_step
        if total_points <= 0:
            return

        if self.stride == 1:
            self.publisher.publish(message)
            return

        try:
            raw_points = np.frombuffer(message.data, dtype=np.uint8)
            raw_points = raw_points.reshape(total_points, message.point_step)
            sampled_points = raw_points[:: self.stride]
        except Exception as error:
            rospy.logwarn_throttle(5.0, "map_downsampler_node reshape error: %s", str(error))
            return

        output = PointCloud2()
        output.header = message.header
        output.height = 1
        output.width = int(sampled_points.shape[0])
        output.fields = message.fields
        output.is_bigendian = message.is_bigendian
        output.point_step = message.point_step
        output.row_step = output.point_step * output.width
        output.is_dense = message.is_dense
        output.data = sampled_points.tobytes()

        self.publisher.publish(output)


def main():
    rospy.init_node("map_downsampler_node")
    MapDownsamplerNode()
    rospy.spin()


if __name__ == "__main__":
    main()