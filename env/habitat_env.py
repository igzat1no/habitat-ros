import os
import time
from typing import Any

import cv2
import habitat
import habitat_sim
import numpy as np
import open3d as o3d
import quaternion
import torch
import imageio.v3 as imageio
from habitat.config.default_structured_configs import (
    CollisionsMeasurementConfig, FogOfWarConfig, TopDownMapMeasurementConfig)
from habitat.config.read_write import read_write
from omegaconf import DictConfig
from quaternion import from_rotation_matrix, rotate_vectors, as_rotation_matrix


def get_pointcloud_from_depth(depth:np.ndarray,intrinsic:np.ndarray):
    if len(depth.shape) == 3:
        depth = depth[:,:,0]

    # print min and max
    # print(f'Min: {np.min(depth)}')
    # print(f'Max: {np.max(depth)}')

    filter_z,filter_x = np.where(depth>0)
    depth_values = depth[filter_z,filter_x]
    pixel_z = (depth.shape[0] - 1 - filter_z - intrinsic[1][2]) * depth_values / intrinsic[1][1]
    pixel_x = (filter_x - intrinsic[0][2])*depth_values / intrinsic[0][0]
    pixel_y = depth_values
    point_values = np.stack([pixel_x,pixel_z,-pixel_y],axis=-1)
    return point_values

def translate_to_world(pointcloud,position,rotation):
    extrinsic = np.eye(4)
    extrinsic[0:3,0:3] = rotation
    extrinsic[0:3,3] = position
    world_points = np.matmul(extrinsic,np.concatenate((pointcloud,np.ones((pointcloud.shape[0],1))),axis=-1).T).T
    return world_points[:,0:3]

def habitat_camera_intrinsic(config):
    assert config.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.width == config.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.width, 'The configuration of the depth camera should be the same as rgb camera.'
    assert config.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.height == config.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.height, 'The configuration of the depth camera should be the same as rgb camera.'
    assert config.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.hfov == config.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.hfov, 'The configuration of the depth camera should be the same as rgb camera.'
    width = config.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.width
    height = config.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.height
    hfov = config.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.hfov
    xc = (width - 1.) / 2.
    zc = (height - 1.) / 2.
    f = (width / 2.) / np.tan(np.deg2rad(hfov / 2.))
    intrinsic_matrix = np.array([[f,0,xc],
                                 [0,f,zc],
                                 [0,0,1]],np.float32)
    return intrinsic_matrix

class HabitatEnv():
    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.habitat_config = habitat.get_config(cfg.env.habitat_config_path)
        self.set_config()
        self.env = habitat.Env(self.habitat_config)
        self.camera_intrinsic = habitat_camera_intrinsic(self.habitat_config)
        self.reset()
        self.num_episodes = self.env.number_of_episodes
        self.habitat2ros = from_rotation_matrix([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
        self.ros2cam = from_rotation_matrix([[0, -1, 0], [0, 0, -1], [1, 0, 0]])

        self.ind = 0

    def set_config(self):
        with read_write(self.habitat_config):
            data_path = "/home/zongtai/Project/Data/"
            self.habitat_config.habitat.dataset.split = self.cfg.env.split
            self.habitat_config.habitat.dataset.scenes_dir = os.path.join(data_path, "scene_datasets")
            self.habitat_config.habitat.dataset.data_path = os.path.join(data_path, "objectnav_hm3d_v2/{split}/{split}.json.gz")
            self.habitat_config.habitat.simulator.scene_dataset = os.path.join(data_path, "scene_datasets/hm3d_v0.2/hm3d_annotated_basis.scene_dataset_config.json")

            self.habitat_config.habitat.environment.iterator_options.num_episode_sample = self.cfg.pipeline.total_episodes
            self.habitat_config.habitat.environment.iterator_options.shuffle = False
            self.habitat_config.habitat.environment.iterator_options.group_by_scene = False

            self.habitat_config.habitat.task.measurements.update(
                {
                    "top_down_map": TopDownMapMeasurementConfig(
                        map_padding=3,
                        map_resolution=1024,
                        draw_source=True,
                        draw_border=True,
                        draw_shortest_path=False,
                        draw_view_points=True,
                        draw_goal_positions=True,
                        draw_goal_aabbs=True,
                        fog_of_war=FogOfWarConfig(
                            draw=True,
                            visibility_dist=5.0,
                            fov=79,
                        ),
                    ),
                    "collisions": CollisionsMeasurementConfig(),
                }
            )

            self.habitat_config.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.max_depth = 5.0
            self.habitat_config.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.normalize_depth = False
            self.habitat_config.habitat.task.measurements.success.success_distance = 0.25

        return self.habitat_config

    def get_distance(self, pos1: np.ndarray, pos2: np.ndarray) -> float:
        return self.env.sim.geodesic_distance(pos1, pos2)

    def is_navigable(self, pos: list[float]) -> bool:
        return self.env.sim.is_navigable(pos)

    def has_path(self, start_pos: list[float], end_pos: list[float]) -> bool:
        path = habitat_sim.ShortestPath()
        path.requested_start = start_pos
        path.requested_end = end_pos
        return self.env.sim.pathfinder.find_path(path)

    def habitat_translation(self, pos):
        return [pos[0], pos[2], pos[1]]

    def habitat_rotation(self, quat):
        rotation = as_rotation_matrix(quat)
        transform_matrix = np.array([[1,0,0],
                                    [0,0,1],
                                    [0,1,0]])
        rotation = np.matmul(transform_matrix,rotation)
        print("rotation", rotation)
        quat = from_rotation_matrix(rotation)
        print("quat", quat)
        print("new_rot", as_rotation_matrix(quat))
        return quat

    def get_state(self) -> tuple[np.ndarray, Any, np.ndarray, Any, np.ndarray, Any]:
        agent_state = self.env.sim.get_agent_state()
        print("agent_state", agent_state)
        body_pos = rotate_vectors(self.habitat2ros, agent_state.position)
        body_quat = self.habitat_rotation(agent_state.rotation)
        raw_pos = rotate_vectors(self.habitat2ros, agent_state.sensor_states['depth'].position)
        raw_quat = agent_state.sensor_states['depth'].rotation
        return body_pos, body_quat, raw_pos, raw_quat

    def reset(self):
        self.obs = self.env.reset()

    def step(self, action: int):
        """
        habitat.sims.habitat_simulator.actions.HabitatSimActions
        stop = 0
        move_forward = 1
        turn_left = 2
        turn_right = 3
        look_up = 4
        look_down = 5
        """
        self.obs = self.env.step(action)

    # def get_instruction_text(self) -> str:
    #     return self.env.current_episode.instruction.instruction_text

    def get_metrics(self) -> dict:
        return self.env.get_metrics()

    def is_episode_over(self) -> bool:
        return self.env.episode_over

    def get_image(self) -> tuple[np.ndarray, np.ndarray]:
        rgb_image = self.obs['rgb']
        depth_image = self.obs['depth']
        return rgb_image, depth_image

    def set_episode(self, episode_index: int):
        self.env.episode_iterator.set_next_episode_by_index(episode_index)

    def get_depth_intrinsic(self) -> np.ndarray:
        width = self.habitat_config.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.width
        height = self.habitat_config.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.height
        hfov = self.habitat_config.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.hfov
        xc = (width - 1.) / 2.
        zc = (height - 1.) / 2.
        f = (width / 2.) / np.tan(np.deg2rad(hfov / 2.))
        intrinsic_matrix = np.array([[f,0,xc],
                                    [0,f,zc],
                                    [0,0,1]],np.float32)
        return intrinsic_matrix

    def get_rgb_intrinsic(self) -> np.ndarray:
        width = self.habitat_config.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.width
        height = self.habitat_config.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.height
        hfov = self.habitat_config.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.hfov
        xc = (width - 1.) / 2.
        zc = (height - 1.) / 2.
        f = (width / 2.) / np.tan(np.deg2rad(hfov / 2.))
        intrinsic_matrix = np.array([[f,0,xc],
                                    [0,f,zc],
                                    [0,0,1]],np.float32)
        return intrinsic_matrix

    def get_pointcloud(self, depth_image, raw_pos, raw_quat) -> np.ndarray:
        pcd = get_pointcloud_from_depth(depth_image, self.camera_intrinsic)
        depth_image_vis = (depth_image / 5.0 * 255).astype(np.uint8)
        depth_image_vis = np.concatenate([depth_image_vis, depth_image_vis, depth_image_vis], axis=-1)
        imageio.imwrite(f'depth_image_{self.ind}.png', depth_image_vis)
        o3d.io.write_point_cloud(f'pcd_original_{self.ind}.ply', o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pcd)))

        rotation = as_rotation_matrix(raw_quat)
        transform_matrix = np.array([[1,0,0],
                                    [0,0,1],
                                    [0,1,0]])
        rotation = np.matmul(transform_matrix,rotation)
        pcd = translate_to_world(pcd, raw_pos, rotation)
        # save pcd
        o3d.io.write_point_cloud(f'pcd_{self.ind}.ply', o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pcd)))
        self.ind += 1
        return pcd