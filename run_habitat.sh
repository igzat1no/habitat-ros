#!/bin/zsh

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"

cd $SCRIPT_DIR
source /home/zongtai/Project/Codes/autonomy_stack_mecanum_wheel_platform/install/setup.zsh
source ./install/setup.zsh

ros2 launch rosbridge_server rosbridge_websocket_launch.xml &
sleep 1
python run_habitat_bridge.py &
sleep 1
ros2 run habitat_bridge teleop_key