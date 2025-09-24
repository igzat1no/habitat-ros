import roslibpy
import numpy as np
import time
import queue
from env.habitat_env import HabitatEnv
from omegaconf import OmegaConf
import threading

# This node connects to a running rosbridge_server and publishes/subscribes to ROS topics.

class HabitatRosBridgeNode:
    def __init__(self, habitat_cfg_path: str, ros_host='localhost', ros_port=9090):
        self.client = roslibpy.Ros(host=ros_host, port=ros_port)
        habitat_cfg = OmegaConf.load(habitat_cfg_path)
        self.env = HabitatEnv(habitat_cfg)
        self.last_episode_over = None
        self.last_instruction_text = None

        self.command_queue = queue.Queue()
        self._running = False

        self._setup_publishers()
        self._setup_subscribers()

    def _setup_publishers(self):
        # self.state_pub = roslibpy.Topic(self.client, '/habitat/state', 'geometry_msgs/TransformStamped')
        self.rgb_pub = roslibpy.Topic(self.client, '/habitat/rgb/image_raw', 'sensor_msgs/Image')
        self.depth_pub = roslibpy.Topic(self.client, '/habitat/depth/image_raw', 'sensor_msgs/Image')
        self.pointcloud_pub = roslibpy.Topic(self.client, '/registered_scan', 'sensor_msgs/PointCloud2')
        self.pose_pub = roslibpy.Topic(self.client, '/state_estimation', 'nav_msgs/Odometry')
        self.episode_over_pub = roslibpy.Topic(self.client, '/habitat/episode_over', 'std_msgs/Bool')
        self.tf_pub = roslibpy.Topic(self.client, '/tf', 'tf2_msgs/TFMessage')
        self.body_pos = None
        self.body_quat = None

    def start_high_freq_publishers(self, hz=100.0):
        period = 1.0 / hz

        def loop():
            next_time = time.perf_counter()
            while self._running:
                self.tf_pub.publish(roslibpy.Message({
                    'transforms': [self._make_transform_msg(self.body_pos, self.body_quat)]}))
                self.pose_pub.publish(roslibpy.Message(
                    self._make_pose_msg(self.body_pos, self.body_quat)))

                next_time += period
                sleep_time = next_time - time.perf_counter()
                if sleep_time > 0:
                    time.sleep(sleep_time)
                else:
                    next_time = time.perf_counter()

        threading.Thread(target=loop, daemon=True).start()

    def _setup_subscribers(self):
        self.joy_sub = roslibpy.Topic(self.client, '/teleop_key', 'sensor_msgs/Joy')
        self.joy_sub.subscribe(self._joy_callback)
        self.reset_sub = roslibpy.Topic(self.client, '/habitat/reset', 'std_msgs/Empty')
        self.reset_sub.subscribe(self._reset_callback)
        self.set_episode_sub = roslibpy.Topic(self.client, '/habitat/set_episode', 'std_msgs/Int32')
        self.set_episode_sub.subscribe(self._set_episode_callback)

    def _joy_callback(self, message):
        action = self._map_joy_to_action(message)
        if action is not None:
            # Put command in queue instead of executing directly
            self.command_queue.put(('step', action))

    def _map_joy_to_action(self, joy_msg):
        # axes[1] = 1.0 (W), -1.0 (S), axes[0] = 1.0 (D), -1.0 (A)
        axes = joy_msg.get('axes', [0, 0])
        buttons = joy_msg.get('buttons', [0, 0, 0, 0])
        # WASD: W=forward, S=stop, A=left, D=right
        if axes[1] > 0.5:
            return 1  # move_forward
        elif axes[1] < -0.5:
            return 0  # stop
        elif axes[0] < -0.5:
            return 2  # turn_left
        elif axes[0] > 0.5:
            return 3  # turn_right
        return None

    def _reset_callback(self, message):
        # Put command in queue instead of executing directly
        self.command_queue.put(('reset', None))

    def _set_episode_callback(self, message):
        episode_index = message['data']
        # Put command in queue instead of executing directly
        self.command_queue.put(('set_episode', episode_index))

    def process_commands(self):
        """Process all queued commands and publish state if any command was executed"""
        commands_executed = False

        # Process all queued commands
        while not self.command_queue.empty():
            try:
                command, data = self.command_queue.get_nowait()

                if command == 'step':
                    self.env.step(data)
                    commands_executed = True
                elif command == 'reset':
                    self.env.reset()
                    commands_executed = True
                elif command == 'set_episode':
                    self.env.set_episode(data)
                    commands_executed = True

                self.command_queue.task_done()
            except queue.Empty:
                break

        # Only publish if we executed any commands (state changed)
        if commands_executed:
            self.publish_state()

    def publish_state(self):
        # Get state
        body_pos, body_quat, raw_pos, raw_quat = self.env.get_state()
        self.body_pos = body_pos
        self.body_quat = body_quat

        rgb_image, depth_image = self.env.get_image()
        depth_image[np.where((depth_image < 0.51) | (depth_image > 4.99))] = 0
        self.rgb_pub.publish(roslibpy.Message(self._make_image_msg(rgb_image, 'rgb_camera', 'rgb8')))
        self.depth_pub.publish(roslibpy.Message(self._make_image_msg(depth_image, 'depth_camera', '32FC1')))
        self.pointcloud_pub.publish(roslibpy.Message(self._make_pointcloud_msg(raw_pos, raw_quat, depth_image)))

        episode_over = self.env.is_episode_over()
        if episode_over != self.last_episode_over:
            self.episode_over_pub.publish(roslibpy.Message({'data': episode_over}))
            self.last_episode_over = episode_over

    def _make_pose_msg(self, pos, quat):
        quat_x, quat_y, quat_z, quat_w = float(quat.x), float(quat.y), float(quat.z), float(quat.w)
        # print("pos", pos)
        # print("quat", quat)
        return {
            'header': {
                'stamp': self._ros_time(),
                'frame_id': 'map'
            },
            'child_frame_id': 'sensor',
            'pose': {
                'pose': {
                    'position': {'x': float(pos[0]), 'y': float(pos[1]), 'z': float(pos[2])},
                    'orientation': {'x': quat_x, 'y': quat_y, 'z': quat_z, 'w': quat_w}
                }
            }
        }

    def _make_transform_msg(self, pos, quat):
        quat_x, quat_y, quat_z, quat_w = float(quat.x), float(quat.y), float(quat.z), float(quat.w)
        return {
            'header': {
                'stamp': self._ros_time(),
                'frame_id': 'map'
            },
            'child_frame_id': 'sensor',
            'transform': {
                'translation': {'x': float(pos[0]), 'y': float(pos[1]), 'z': float(pos[2])},
                'rotation': {'x': quat_x, 'y': quat_y, 'z': quat_z, 'w': quat_w}
            }
        }

    def _make_image_msg(self, img, frame_id, encoding):
        # sensor_msgs/Image
        # img: numpy array (H, W, C) or (H, W)

        # Ensure image is contiguous in memory
        img = np.ascontiguousarray(img)

        # Calculate step size correctly
        if len(img.shape) == 3:
            # Color image (H, W, C)
            step = img.shape[2] * img.itemsize
        else:
            # Grayscale image (H, W)
            step = img.itemsize

        # Convert to bytes properly for ROS
        img_bytes = img.tobytes()

        img_msg = {
            'header': {
                'stamp': self._ros_time(),
                'frame_id': frame_id
            },
            'height': int(img.shape[0]),
            'width': int(img.shape[1]),
            'encoding': encoding,
            'is_bigendian': 0,
            'step': step,
            'data': list(img_bytes)  # Convert bytes to list of integers for ROS
        }
        return img_msg

    def _make_camera_info_msg(self, intrinsic, frame_id):
        # sensor_msgs/CameraInfo
        # intrinsic: 3x3 numpy array
        msg = {
            'header': {
                'stamp': self._ros_time(),
                'frame_id': frame_id
            },
            'height': int(self.env.habitat_config.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.height),
            'width': int(self.env.habitat_config.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.width),
            'distortion_model': 'plumb_bob',
            'd': [0.0, 0.0, 0.0, 0.0, 0.0],
            'k': [float(x) for x in intrinsic.flatten()],  # 3x3 intrinsic matrix flattened to 9 elements
            'r': [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],  # 3x3 rectification matrix (identity)
            'p': [float(intrinsic[0,0]), 0.0, float(intrinsic[0,2]), 0.0,
                  0.0, float(intrinsic[1,1]), float(intrinsic[1,2]), 0.0,
                  0.0, 0.0, 1.0, 0.0],  # 3x4 projection matrix
            'binning_x': 0,
            'binning_y': 0,
            'roi': {'x_offset': 0, 'y_offset': 0, 'height': 0, 'width': 0, 'do_rectify': False}
        }
        return msg

    def _make_pointcloud_msg(self, body_pos, body_quat, depth_image):
        pointcloud = self.env.get_pointcloud(depth_image, body_pos, body_quat)
        return self._numpy_to_pointcloud2(pointcloud)

    def _numpy_to_pointcloud2(self, points_np, frame_id='map'):
        """
        将n×3的numpy数组转换为PointCloud2消息

        Args:
            points_np: numpy数组，形状为(n, 3)，包含x, y, z坐标
            frame_id: 坐标系ID，默认为'map'

        Returns:
            dict: PointCloud2消息字典
        """
        import numpy as np

        # 确保输入是n×3的数组
        if points_np.shape[1] != 3:
            raise ValueError(f"Expected points_np to have shape (n, 3), got {points_np.shape}")

        # 确保数据类型为float32
        points_np = points_np.astype(np.float32)

        points_np = points_np[::8]

        # 添加intensity字段（设为0）
        points_with_intensity = np.column_stack([points_np, np.zeros(points_np.shape[0], dtype=np.float32)])

        msg = {
            'header': {
                'stamp': self._ros_time(),
                'frame_id': frame_id
            },
            'height': 1,
            'width': points_np.shape[0],
            'fields': [
                {'name': 'x', 'offset': 0, 'datatype': 7, 'count': 1},      # FLOAT32
                {'name': 'y', 'offset': 4, 'datatype': 7, 'count': 1},      # FLOAT32
                {'name': 'z', 'offset': 8, 'datatype': 7, 'count': 1},      # FLOAT32
                {'name': 'intensity', 'offset': 12, 'datatype': 7, 'count': 1}  # FLOAT32
            ],
            'is_bigendian': False,
            'point_step': 16,  # 4个float32 = 16字节
            'row_step': 16 * points_np.shape[0],
            'data': list(points_with_intensity.tobytes()),
            'is_dense': False,
        }
        print(points_np.shape[0], len(msg['data']))
        return msg

    def _ros_time(self):
        # Returns a dict with secs and nsecs
        t = time.time()
        secs = int(t)
        nsecs = int((t - secs) * 1e9)
        return {'sec': secs, 'nsecs': nsecs}

    def start(self):
        """Start the ROS client connection"""
        self.client.run()
        self._running = True

        # Publish initial state
        self.publish_state()
        self.start_high_freq_publishers(hz=50.0)
        while self._running:
            # Process any queued commands
            self.process_commands()

            # Small sleep to prevent busy waiting
            time.sleep(0.001)

    def stop(self):
        """Stop the node and close connections"""
        self._running = False
        self.client.terminate()