import os
from typing import Any

import habitat
import habitat_sim
import numpy as np
from habitat.config.default_structured_configs import (
    CollisionsMeasurementConfig, FogOfWarConfig, TopDownMapMeasurementConfig)
from habitat.config.read_write import read_write
from omegaconf import DictConfig
from quaternion import from_rotation_matrix, rotate_vectors


class HabitatEnv():
    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.habitat_config = habitat.get_config(cfg.env.habitat_config_path)
        self.set_config()
        self.env = habitat.Env(self.habitat_config)
        self.reset()
        self.num_episodes = self.env.number_of_episodes
        self.habitat2ros = from_rotation_matrix([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
        self.ros2cam = from_rotation_matrix([[0, -1, 0], [0, 0, -1], [1, 0, 0]])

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

    def get_state(self) -> tuple[np.ndarray, Any, np.ndarray, Any, np.ndarray, Any]:
        agent_state = self.env.sim.get_agent_state()
        body_pos = rotate_vectors(self.habitat2ros, agent_state.position)
        body_quat = self.habitat2ros * agent_state.rotation * self.habitat2ros.conjugate()
        rgb_pos = rotate_vectors(self.habitat2ros, agent_state.sensor_states['rgb'].position)
        rgb_quat = self.habitat2ros * agent_state.sensor_states['rgb'].rotation *  self.habitat2ros.conjugate() * self.ros2cam.conjugate()
        depth_pos = rotate_vectors(self.habitat2ros, agent_state.sensor_states['depth'].position)
        depth_quat = self.habitat2ros * agent_state.sensor_states['depth'].rotation * self.habitat2ros.conjugate() * self.ros2cam.conjugate()
        return body_pos, body_quat, rgb_pos, rgb_quat, depth_pos, depth_quat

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