import roslibpy
import numpy as np
import time
import queue
from env.habitat_env import HabitatEnv
from omegaconf import OmegaConf

# This node connects to a running rosbridge_server and publishes/subscribes to ROS topics.

class HabitatRosBridgeNode:
    def __init__(self, habitat_cfg_path: str, ros_host='localhost', ros_port=9090, publish_rate=10):
        self.client = roslibpy.Ros(host=ros_host, port=ros_port)
        self.publish_rate = publish_rate
        habitat_cfg = OmegaConf.load(habitat_cfg_path)
        self.env = HabitatEnv(habitat_cfg)
        self.last_episode_over = None
        self.last_instruction_text = None

        self.command_queue = queue.Queue()
        self._running = False
        
        self._setup_publishers()
        self._setup_subscribers()

    def _setup_publishers(self):
        self.state_pub = roslibpy.Topic(self.client, '/habitat/state', 'geometry_msgs/TransformStamped')
        self.rgb_pub = roslibpy.Topic(self.client, '/habitat/rgb/image_raw', 'sensor_msgs/Image')
        self.depth_pub = roslibpy.Topic(self.client, '/habitat/depth/image_raw', 'sensor_msgs/Image')
        self.rgb_camera_info_pub = roslibpy.Topic(self.client, '/habitat/rgb/camera_info', 'sensor_msgs/CameraInfo')
        self.depth_camera_info_pub = roslibpy.Topic(self.client, '/habitat/depth/camera_info', 'sensor_msgs/CameraInfo')
        self.episode_over_pub = roslibpy.Topic(self.client, '/habitat/episode_over', 'std_msgs/Bool')
        self.instruction_pub = roslibpy.Topic(self.client, '/habitat/instruction_text', 'std_msgs/String')
        self.tf_pub = roslibpy.Topic(self.client, '/tf', 'tf2_msgs/TFMessage')

    def _setup_subscribers(self):
        self.joy_sub = roslibpy.Topic(self.client, '/joy', 'sensor_msgs/Joy')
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
        body_pos, body_quat, rgb_pos, rgb_quat, depth_pos, depth_quat = self.env.get_state()
        # Publish TFs for body, rgb, and depth
        tf_msgs = []
        tf_msgs.append(self._make_transform('map', 'base_link', body_pos, body_quat))
        tf_msgs.append(self._make_transform('map', 'rgb_camera', rgb_pos, rgb_quat))
        tf_msgs.append(self._make_transform('map', 'depth_camera', depth_pos, depth_quat))
        self.tf_pub.publish(roslibpy.Message({'transforms': tf_msgs}))
        # Publish state as TransformStamped (body)
        self.state_pub.publish(roslibpy.Message(self._make_transform('map', 'base_link', body_pos, body_quat)))
        # Publish images
        rgb_image, depth_image = self.env.get_image()
        self.rgb_pub.publish(roslibpy.Message(self._make_image_msg(rgb_image, 'rgb_camera', 'rgb8')))
        self.depth_pub.publish(roslibpy.Message(self._make_image_msg(depth_image, 'depth_camera', '32FC1')))
        # Publish camera info
        rgb_intrinsic = self.env.get_rgb_intrinsic()
        depth_intrinsic = self.env.get_depth_intrinsic()
        self.rgb_camera_info_pub.publish(roslibpy.Message(self._make_camera_info_msg(rgb_intrinsic, 'rgb_camera')))
        self.depth_camera_info_pub.publish(roslibpy.Message(self._make_camera_info_msg(depth_intrinsic, 'depth_camera')))
        # Publish episode_over if changed
        episode_over = self.env.is_episode_over()
        if episode_over != self.last_episode_over:
            self.episode_over_pub.publish(roslibpy.Message({'data': episode_over}))
            self.last_episode_over = episode_over
        # Publish instruction_text if changed
        instruction_text = self.env.get_instruction_text()
        if instruction_text != self.last_instruction_text:
            self.instruction_pub.publish(roslibpy.Message({'data': instruction_text}))
            self.last_instruction_text = instruction_text

    def _make_transform(self, parent, child, pos, quat):
        # geometry_msgs/TransformStamped
        quat_x, quat_y, quat_z, quat_w = float(quat.x), float(quat.y), float(quat.z), float(quat.w)
        
        # Handle position
        if hasattr(pos, '__len__') and len(pos) >= 3:
            pos_x, pos_y, pos_z = float(pos[0]), float(pos[1]), float(pos[2])
        else:
            pos_x, pos_y, pos_z = 0.0, 0.0, 0.0
        
        return {
            'header': {
                'stamp': self._ros_time(),
                'frame_id': parent
            },
            'child_frame_id': child,
            'transform': {
                'translation': {
                    'x': pos_x, 'y': pos_y, 'z': pos_z
                },
                'rotation': {
                    'x': quat_x, 'y': quat_y, 'z': quat_z, 'w': quat_w
                }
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

    def _ros_time(self):
        # Returns a dict with secs and nsecs
        t = time.time()
        secs = int(t)
        nsecs = int((t - secs) * 1e9)
        return {'secs': secs, 'nsecs': nsecs}

    def start(self):
        """Start the ROS client connection"""
        self.client.run()
        self._running = True
        
        # Publish initial state
        self.publish_state()
        
        while self._running:
            # Process any queued commands
            self.process_commands()
            
            # Small sleep to prevent busy waiting
            time.sleep(0.001)

    def stop(self):
        """Stop the node and close connections"""
        self._running = False
        self.client.terminate() 