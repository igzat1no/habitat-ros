# Habitat ROS2 Bridge

Start ROS Bridge Server (in a standard ROS2 workspace with system Python):

```bash
ros2 launch rosbridge_server rosbridge_websocket_launch.xml
```

Start Habitat Bridge in a Python 3.9 environment with Habitat Lab:

```bash
python3 run_habitat_bridge.py
```

(Optionally) start teleop terminal panel (in a standard ROS2 workspace with system Python):

```bash
source install/setup.bash
ros2 run habitat_bridge teleop_key
```
