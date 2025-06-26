#!/usr/bin/env python3

import argparse
import sys
import os
import signal
import time

# Add the src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from habitat_bridge.ros_bridge_node import HabitatRosBridgeNode

def signal_handler(sig, frame):
    print('\nShutting down Habitat ROS Bridge...')
    if hasattr(signal_handler, 'node'):
        signal_handler.node.stop()
    sys.exit(0)

def main():
    parser = argparse.ArgumentParser(description='Start Habitat ROS Bridge Node')
    parser.add_argument('--config', '-c', 
                       default='configs/mp3d_r2r.yaml',
                       help='Path to configuration file (default: configs/mp3d_r2r.yaml)')
    parser.add_argument('--ros-host', 
                       default='localhost',
                       help='ROS bridge host (default: localhost)')
    parser.add_argument('--ros-port', 
                       type=int, default=9090,
                       help='ROS bridge port (default: 9090)')
    parser.add_argument('--publish-rate', 
                       type=int, default=10,
                       help='Command processing rate in Hz (default: 10)')
    
    args = parser.parse_args()
    
    # Resolve config path relative to script location
    if not os.path.isabs(args.config):
        args.config = os.path.join(os.path.dirname(__file__), args.config)
    
    if not os.path.exists(args.config):
        print(f"Error: Config file not found: {args.config}")
        sys.exit(1)
    
    print(f"Starting Habitat ROS Bridge with config: {args.config}")
    print(f"ROS Bridge: {args.ros_host}:{args.ros_port}")
    print(f"Command processing rate: {args.publish_rate} Hz")
    
    try:
        # Create and start the node
        node = HabitatRosBridgeNode(
            habitat_cfg_path=args.config,
            ros_host=args.ros_host,
            ros_port=args.ros_port,
            publish_rate=args.publish_rate
        )
        
        # Store node reference for signal handler
        signal_handler.node = node
        
        # Set up signal handler for graceful shutdown
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        print("Starting Habitat ROS Bridge Node...")
        node.start()
        
        # Run the main loop in the same thread as the environment
        node.run()
            
    except Exception as e:
        print(f"Error starting Habitat ROS Bridge: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main() 