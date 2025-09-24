import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy
import sys
import termios
import tty
import threading
import time

# Teleop node for Habitat using rclpy
# Listens to WASD keypresses and publishes sensor_msgs/Joy messages
# Mapping:
#   W: axes[1]=1.0 (forward)
#   S: axes[1]=-1.0 (stop/back)
#   A: axes[0]=-1.0 (left)
#   D: axes[0]=1.0 (right)
# Usage: Run in a terminal with the correct ROS 2 environment sourced

class TeleopKeyNode(Node):
    def __init__(self):
        super().__init__('teleop_key_node')
        self.pub = self.create_publisher(Joy, '/teleop_key', 10)
        self.running = True
        self.key_thread = threading.Thread(target=self.key_loop)
        self.key_thread.daemon = True
        self.last_axes = [0.0, 0.0]
        self.key_thread.start()
        self.get_logger().info('TeleopKeyNode started. Use WASD keys to control. Press Q to quit.')

    def key_loop(self):
        while self.running:
            key = self.get_key()
            axes = [0.0, 0.0]
            if key == 'w':
                axes = [0.0, 1.0]
            elif key == 's':
                axes = [0.0, -1.0]
            elif key == 'a':
                axes = [-1.0, 0.0]
            elif key == 'd':
                axes = [1.0, 0.0]
            elif key == 'q':
                self.running = False
                self.get_logger().info('Quitting teleop.')
                rclpy.shutdown()
                break
            else:
                axes = [0.0, 0.0]
            self.last_axes = axes
            joy_msg = Joy()
            joy_msg.axes = axes
            joy_msg.buttons = [0, 0, 0, 0]
            self.pub.publish(joy_msg)
            time.sleep(0.05)

    def get_key(self):
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(sys.stdin.fileno())
            ch = sys.stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        return ch.lower()

def main(args=None):
    rclpy.init(args=args)
    node = TeleopKeyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.running = False
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()