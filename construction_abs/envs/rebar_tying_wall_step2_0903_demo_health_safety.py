import random
import torch
from numpy.distutils.fcompiler import none

import env.tasks.humanoid as humanoid
import env.tasks.humanoid_amp as humanoid_amp
import env.tasks.humanoid_amp_task as humanoid_amp_task
from utils import torch_utils

from isaacgym import gymapi
from isaacgym import gymtorch
from isaacgym.torch_utils import *

#new
import xml.etree.ElementTree as ET
import os
import math

import csv
import datetime
import sys

class rebar_tying_wall_demo(humanoid_amp_task.HumanoidAMPTask):
    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        self.debug= cfg['args'].test

        self._tar_speed = cfg["env"]["tarSpeed"]
        self._tar_dist_max = cfg["env"]["tarDistMax"]
        self._tar_height_min = cfg["env"]["tarHeightMin"]
        self._tar_height_max = cfg["env"]["tarHeightMax"]




        # 0827
        self.obstacle_urdf_dirs=[
            "construction_abs/env_assets/rebar_cage_2/H800_W2100_D210_m10_h200_v300.urdf",
            "construction_abs/env_assets/rebar_cage_2/H1000_W2100_D210_m10_h200_v300.urdf",
            "construction_abs/env_assets/rebar_cage_2/H1000_W2100_D210_m10_h250_v300.urdf"
        ]

        self.obstacle_urdf_dirs= [
            "construction_abs/env_assets/rebar_cage_demo/rebar_cage_type1_h1000_w2250_d210.urdf",
            #"construction_abs/env_assets/rebar_cage_demo/rebar_cage_type2_h1000_w1800_d210.urdf",
            #"construction_abs/env_assets/rebar_cage_demo/rebar_cage_type3_h800_w2250_d210.urdf",
            #"construction_abs/env_assets/rebar_cage_demo/rebar_cage_type4_h800_w1800_d210.urdf",
            #"construction_abs/env_assets/rebar_cage_demo/rebar_cage_type5_h600_w2250_d210.urdf",
            #"construction_abs/env_assets/rebar_cage_demo/rebar_cage_type6_h600_w1800_d210.urdf",
        ]

        self.num_obstacle= len(self.obstacle_urdf_dirs)
        self._obstacle_actor_ids=[]
        # ray parameters before env_init
        self._ray_num_rays_per_layer = 24
        self._ray_max_dist = 10.0
        # self._ray_height_offsets= torch.tensor([-0.5, 0.0, 0.5], device=self.device, dtype=torch.float)
        self._ray_height_offsets = [-0.5, 0, 0.5]

        ####===========================================================
        # SIMULATION SETTINGS -- every tunable parameter of the task, the run and the logs
        # (plain values only; the tensors that use them are created after super().__init__)
        ####===========================================================
        # ---- episode / run length (1 step = 1/30 s at the default control rate) ----
        self.episode_max_steps = 5000          # steps per episode (60 s); None -> use episodeLength from the yaml
        self.task_timeout_steps = 300          # reset the episode if the current node is not done within this many steps (10 s); <= 0 -> off
        self.task_timeout_until = "finish"     # "finish": node tied (hold time completed) | "reach": hands reached the node
        self._max_episode_before_exit = 100     # test mode: stop the run after this many finished episodes
        self._max_tasks_before_exit = -1       # test mode: stop the run after this many generated tasks; <= 0 -> off

        # ---- task duration (hold time at each node), re-drawn for every new node ----
        self.task_duration_mode = "normal"    # "fixed" | "uniform" | "normal"
        self.task_duration = 1.0               # "fixed": the hold time; "uniform": lower bound (s)
        self.task_duration_max = 3.0           # "uniform": upper bound (s)
        self.task_duration_mean = 3.0          # "normal": mean (s)
        self.task_duration_std = 1.0           # "normal": standard deviation (s)
        self.task_duration_min_clamp = 1.0     # "normal": floor, so a low draw can't go near 0 / negative (s)
        self.task_renew_buff = 0.15            # seconds of buffer after the hold before advancing to the next node
        self.task_reach_dist = 0.15            # both hands within this distance (m) of the node -> hold timer runs

        # ---- node sequence on the cage ----
        self.max_height_considered = 1.0       # nodes taken from this height band of the near layer (m)
        self.min_height_considered = 0.5
        self.horizontal_order = True           # order of the generated node list (True: reversed)
        self.vertical_order = True
        self.random_node = False               # True: random skip step; False: always advance by exactly 1
        self.random_reverse_rate = 0           # 0: no reverse | 0.5: random | 1: always reverse the traversal
        self.horizontal_random = True         # True: at episode start, 50 % start at the left end, 50 % at the right
                                               #       end of the cage; every column still tied top to bottom
        self.random_node_min = 1               # random_node: skip between min and max nodes
        self.random_node_max = 7
        self.reset_on_overflow = True          # end the episode when the sequence runs past its last node
        self.overflow_as_terminal = True       # ... and mark that as terminal
        self.active_random_height = 0          # > 0: add a random height offset (m) to each node; <= 0: off

        # ---- cage placement at episode start ----
        self._near_prob = 0.                   # probability of placing the cage 0.3-0.5 m in front of the agent
        self._center_near_task_prob = 0.5
        self._back_prob = 0.                   # probability of placing a far cage behind the agent

        # ---- printing and logging (logs are written in test mode only) ----
        self.print_reward = False              # print the reward terms of env 0 every step
        self.print_monitor = False             # print the posture angles of every env every step (slow)
        self.logging = True                    # write the monitoring + validation logs in test mode
        self.monitor_log_dir = "construction_abs/ABS_output/Wall/monitor"    # angles + reward terms
        self.validation_log_dir = "construction_abs/ABS_output/Wall/validation"  # episode log, task durations, summary
        ####===========================================================

        super().__init__(cfg=cfg,
                         sim_params=sim_params,
                         physics_engine=physics_engine,
                         device_type=device_type,
                         device_id=device_id,
                         headless=headless)

        # ---- traversal tensors, created after node_seq_padded exists (set inside _load_obstacle_asset_urdf) ----
        self._current_node_idx = torch.zeros([self.num_envs], device=self.device,
                                             dtype=torch.long)  # traversal POSITION

        # 0: no reverse
        # 0.5: random reverse
        # 1.: always reverse
        self._obstacle_reversed = torch.zeros([self.num_envs], device=self.device, dtype=torch.bool)
        # horizontal_random: True -> columns visited from the other end of the cage (order within a column kept)
        self._obstacle_h_flipped = torch.zeros([self.num_envs], device=self.device, dtype=torch.bool)

        M_max = self._obstacle_node_seq_padded.shape[1]
        self._node_finished = torch.zeros([self.num_envs, M_max], device=self.device, dtype=torch.bool)
        """---"""
        self._node_overflow = torch.zeros([self.num_envs],device=self.device, dtype=torch.bool)

        # base Humanoid resets when progress_buf >= max_episode_length - 1, so +1 gives exactly episode_max_steps
        if self.episode_max_steps is not None:
            self.max_episode_length = self.episode_max_steps + 1
        else:
            self.episode_max_steps = int(self.max_episode_length) - 1     # from episodeLength in the yaml

        #self._tar_change_steps = torch.zeros([self.num_envs], device=self.device, dtype=torch.int64)
        self._tar_pos = torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)
        self._tar_rot = torch.zeros([self.num_envs, 4], device=self.device, dtype=torch.float)

        self._tar_progress = torch.zeros([self.num_envs], device=self.device, dtype=torch.float)

        # hold time of the current node, per env (re-drawn in _reset_task for every new node)
        self._task_duration = torch.full([self.num_envs], self.task_duration, device=self.device, dtype=torch.float)
        self._task_on_work = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        # index of the current node in its cage's node list (for the task-duration log)
        self._cur_node_actual_idx = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)


        # todo: the followings are new parameters [x]
        # add previous root pos
        self._prev_root_pos = torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)

        reach_body_name = cfg["env"]["reachBodyName"]
        #todo: [hys|o] defining the rbody part name from conf file and get the unique id from the simulator
        # in our case, it is "left_hand" "right_hand" as a list
        # we have update the self.__build_reach_body_id_tensor to meed the need
        self._reach_body_id = self._build_reach_body_id_tensor(self.envs[0], self.humanoid_handles[0], reach_body_name)

        for env_id, env_ptr in enumerate(self.envs):
            self._disable_reach_body_obstacle_collision(env_id, env_ptr)
            self._register_root_and_torso(env_id, env_ptr)
        self._register_posture_bodies()

        # Initialize Ray tensors
        self._ray_height_offsets= torch.tensor(self._ray_height_offsets, device=self.device, dtype=torch.float)

        # Initialize obstacle tensors
        self._obstacle_center_pos = torch.zeros([self.num_envs, self.num_obstacle, 2], device=self.device,
                                                dtype=torch.float)
        self._obstacle_active_mask = torch.zeros([self.num_envs, self.num_obstacle], device=self.device,
                                                 dtype=torch.bool)
        self._obstacle_active_idx = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._obstacle_park_z = -50.0  # deep underground, out of reach of any ray/collision

        self.obstacle_offset = torch.zeros([self.num_envs, self.num_obstacle, 2], device=self.device, dtype=torch.float)
        self.obstacle_quat = torch.zeros([self.num_envs, self.num_obstacle, 4], device=self.device, dtype=torch.float)
        self._build_obstacle_state_tensors()


        # counters, episode ids and log files (monitoring + validation)
        self._init_eval_logging(cfg)


        #define if it is headless
        if (not self.headless):
            self._build_marker_state_tensors()

        return

    # NEW
    def _sample_task_duration(self, n):
        """Draws n new task durations according to self.task_duration_mode:
        "fixed":   every env gets exactly self.task_duration
        "uniform": uniform in [self.task_duration, self.task_duration_max] (same as before)
        "normal":  N(self.task_duration_mean, self.task_duration_std), clamped to
                   self.task_duration_min_clamp so a rare very-negative draw can't
                   produce a near-zero/negative task duration
        """
        if self.task_duration_mode == "fixed":
            return torch.full([n], self.task_duration, device=self.device, dtype=torch.float)
        elif self.task_duration_mode == "uniform":
            return torch.rand([n], device=self.device) * (self.task_duration_max - self.task_duration) + self.task_duration
        elif self.task_duration_mode == "normal":
            return torch.clamp(
                torch.randn([n], device=self.device) * self.task_duration_std + self.task_duration_mean,
                min=self.task_duration_min_clamp)
        else:
            raise ValueError(f"Unknown task_duration_mode: {self.task_duration_mode!r} (expected 'fixed', 'uniform', or 'normal')")


    def _compute_reset(self):
        # base class: fall-based early termination + max episode length
        super()._compute_reset()
        fell = self._terminate_buf.bool().clone()   # base terminate flag = humanoid fell

        hit_max = self._ep_steps >= self.episode_max_steps

        if self.task_timeout_steps is not None and self.task_timeout_steps > 0:
            not_done = ~self._task_reached if self.task_timeout_until == "reach" else ~self._task_finished
            task_timeout = not_done & (self._task_steps > self.task_timeout_steps)
        else:
            task_timeout = torch.zeros_like(fell)

        overflow = self._node_overflow.clone() if self.reset_on_overflow else torch.zeros_like(fell)

        done = fell | hit_max | task_timeout | overflow
        self.reset_buf[:] = torch.where(done, torch.ones_like(self.reset_buf), self.reset_buf)

        if self.reset_on_overflow and self.overflow_as_terminal:
            self._terminate_buf[:] = torch.where(overflow, torch.ones_like(self._terminate_buf),
                                                 self._terminate_buf)

        if self.debug and bool(overflow[0]):
            print("env 0: node sequence overflow -> episode reset")

        # logging happens at the end of post_physics_step
        self._last_reset_flags = (fell, task_timeout, hit_max, overflow)
        return


    #super functions
    def post_physics_step(self):
        # count this step before the base class computes rewards / resets
        self._task_steps += 1
        self._ep_steps += 1

        super().post_physics_step()   # rewards, _compute_reset, observations

        if self._eval_logging:
            self._log_finished_episodes(*self._last_reset_flags)

            # ---- end criterion: total node tasks generated across the whole run ----
            if self._max_tasks_before_exit is not None and self._max_tasks_before_exit > 0:
                in_progress = ~self._ep_logged
                total_tasks = self._eval_totals["tasks"] + int(self._ep_tasks_generated[in_progress].sum().item())
                if total_tasks > self._max_tasks_before_exit:
                    self._end_simulation("task_limit")

        # update objects in the simulation env
        self._update_obstacle()

        if (not self.headless):
            self._update_marker()
            to_update_ids = torch.cat([
                self._marker_actor_ids,
                self._obstacle_actor_ids
            ])

        else:
            to_update_ids = self._obstacle_actor_ids

        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self._root_states),
            gymtorch.unwrap_tensor(to_update_ids), len(to_update_ids))

        if (not self.headless):
            self._update_torso_danger_color()

        return

    #todo: [hys|o] register the previous root pos in pre_physics_step
    def pre_physics_step(self, actions):
        super().pre_physics_step(actions)
        if self._eval_logging:
            self._monitor_actions()   # posture angles at the start of this step

        self._prev_root_pos[:] = self._humanoid_root_states[..., 0:3]
        return

    #todo: [hys| x] observation size to be set [x]
    def get_task_obs_size(self):
        obs_size = 0
        if (self._enable_task_obs):
            #task_obs (from compute_location_observations3): local_tar_pos2 (2) + target_height (1) + tar_speed_2_root (2) + tar_progress_2d (1) = 6
            #tar_orient_obs (from compute_target_orientation_obs): 2

            obs_size = 6+2
            obs_size += self._ray_num_rays_per_layer * len(self._ray_height_offsets)

        return obs_size


    def _create_envs(self, num_envs, spacing, num_per_row):
        if (not self.headless):
            self._marker_handles = []
            self._load_marker_asset()

        # for obstacles
        self._obstacle_handles= [None]*num_envs
        self.obstacle_number = self._load_obstacle_asset_urdf()

        super()._create_envs(num_envs, spacing, num_per_row)
        return

    def _build_env(self, env_id, env_ptr, humanoid_asset):
        super()._build_env(env_id, env_ptr, humanoid_asset)

        if (not self.headless):
            self._build_marker(env_id, env_ptr)

        self._build_obstacle(env_id, env_ptr)
        return

    def _disable_reach_body_obstacle_collision(self, env_id, env_ptr):
        IGNORE_BIT = 1  # any nonzero bit; shared value disables collision between the two

        # ---- give the reach body's shape(s) the ignore bit ----
        humanoid_handle = self.humanoid_handles[env_id]
        shape_props = self.gym.get_actor_rigid_shape_properties(env_ptr, humanoid_handle)
        body_shape_ranges = self.gym.get_actor_rigid_body_shape_indices(env_ptr, humanoid_handle)

        for reach_id in self._reach_body_id:
            reach_id = int(reach_id)
            rng = body_shape_ranges[reach_id]
            for i in range(rng.start, rng.start + rng.count):
                shape_props[i].filter = IGNORE_BIT

        self.gym.set_actor_rigid_shape_properties(env_ptr, humanoid_handle, shape_props)

        # ---- give the obstacle's own shape(s) the same ignore bit ----
        for obstacle_handle in self._obstacle_handles[env_id]:
            obs_shape_props = self.gym.get_actor_rigid_shape_properties(env_ptr, obstacle_handle)
            for p in obs_shape_props:
                p.filter = IGNORE_BIT
            self.gym.set_actor_rigid_shape_properties(env_ptr, obstacle_handle, obs_shape_props)

        return

    #todo: [hys|o] this part is updated to create the list of body_id according to what is received from the argument
    # cfg["env"]["reachBodyName"] is str
    # or
    # cfg["env"]["reachBodyName"] is a list of str
    def _build_reach_body_id_tensor(self, env_ptr, actor_handle, body_name):
        if type(body_name)==str:        #single stirng
            print("single string")
            body_id = self.gym.find_actor_rigid_body_handle(env_ptr, actor_handle, body_name)
            assert(body_id != -1)
            body_id = to_torch(body_id, device=self.device, dtype=torch.long)
            print(f"get body_id: {body_id}| type: {type(body_id)}")
            return [body_id]
        else:   #multiple strings in a list
            print("list")
            body_id = []
            for bd_name in body_name:
                b_id = self.gym.find_actor_rigid_body_handle(env_ptr, actor_handle, bd_name)
                assert(body_id != -1)
                b_id=to_torch(b_id, device=self.device, dtype=torch.long)
                body_id.append(b_id)
            #body_id = to_torch(body_id, device=self.device, dtype=torch.long)
            return body_id
        """
        body_id = self.gym.find_actor_rigid_body_handle(env_ptr, actor_handle, body_name)
        assert(body_id != -1)
        body_id = to_torch(body_id, device=self.device, dtype=torch.long)
        return body_id
        """

    # ====================================Marker=====================================
    def _load_marker_asset(self):
        asset_root = "ase/data/assets/mjcf/"
        asset_file = "location_marker.urdf"

        asset_options = gymapi.AssetOptions()
        asset_options.angular_damping = 0.01
        asset_options.linear_damping = 0.01
        asset_options.max_angular_velocity = 100.0
        asset_options.density = 1.0
        asset_options.fix_base_link = True
        asset_options.default_dof_drive_mode = gymapi.DOF_MODE_NONE

        self._marker_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)

        return

    def _build_marker(self, env_id, env_ptr):
        col_group = env_id
        col_filter = 2
        segmentation_id = 0

        default_pose = gymapi.Transform()

        marker_handle = self.gym.create_actor(env_ptr, self._marker_asset, default_pose, "marker", col_group, col_filter, segmentation_id)
        self.gym.set_rigid_body_color(env_ptr, marker_handle, 0, gymapi.MESH_VISUAL, gymapi.Vec3(0.8, 0.0, 0.0))
        self._marker_handles.append(marker_handle)

        return

    def _build_marker_state_tensors(self):
        num_actors = self._root_states.shape[0] // self.num_envs
        self._marker_states = self._root_states.view(self.num_envs, num_actors, self._root_states.shape[-1])[..., 1, :]
        self._marker_pos = self._marker_states[..., :3]
        self._marker_rot = self._marker_states[..., 3:7]
        self._marker_actor_ids = self._humanoid_actor_ids + 1

        return

    #todo:[hys]
    # 1.change color according to the task progress,[x]
    # 2.change the size of the marker accordingly [x]
    def _update_marker(self):
        self._marker_pos[..., :] = self._tar_pos
        self._marker_rot[..., :] = self._tar_rot
        self.gym.set_actor_root_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self._root_states),
                                                     gymtorch.unwrap_tensor(self._marker_actor_ids), len(self._marker_actor_ids))
        return


    # ====================================Obstacle=====================================
    def _parse_urdf_geometry_backup(self, urdf_path):
        """Single XML pass: returns (half_extents [3], top_surface_node_local_positions [[x,y,height], ...])
        half_extents: from <collision><geometry><box size="thickness width height"/></collision>
        top_surface_node_local_positions: local-frame (x, y, height) for every full-height vertical
        rebar post's top point  i.e. all nodes on the top surface of the cage, not restricted to
        the outer edges. Identified as a <visual><cylinder> with rpyH(0,0,0) (axis along Z) and
        length H cage height."""
        tree = ET.parse(urdf_path)
        root = tree.getroot()

        box = root.find(".//collision/geometry/box")
        if box is None:
            raise ValueError(f"No <collision><geometry><box> found in {urdf_path}")
        size_str = box.get("size")
        sx, sy, sz = [float(v) for v in size_str.split()]
        half_extents = [sx / 2.0, sy / 2.0, sz / 2.0]
        height = sz

        tol_angle = 1e-3
        tol_len = 1e-2
        positions = []

        for visual in root.findall(".//visual"):
            geom = visual.find("geometry/cylinder")
            if geom is None:
                continue
            length = float(geom.get("length"))

            origin = visual.find("origin")
            xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()]
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]

            is_vertical = all(abs(v) < tol_angle for v in rpy)
            is_full_height = abs(length - height) < tol_len

            if is_vertical and is_full_height:
                x, y, _ = xyz  # every vertical post's top counts  no edge-only filtering
                positions.append((round(x, 4), round(y, 4)))

        unique_xy = sorted(set(positions))
        top_surface_node_local_positions = [[x, y, height] for (x, y) in unique_xy]

        if len(top_surface_node_local_positions) == 0:
            raise ValueError(f"No full-height vertical posts found in {urdf_path}  check generator convention")

        return half_extents, top_surface_node_local_positions

    def _parse_urdf_geometry_backup2(self, urdf_path):
        """Single XML pass: returns (half_extents [3], node_local_positions [[x,y,z], ...])

        node_local_positions: local-frame grid-intersection points on the rebar LAYER NEAREST
        x=0 (the side facing the agent), restricted to height < 1.5m.

        - Vertical posts (rpyH(0,0,0), lengthHcage height) give the layer's x-value and the
          column y-positions.
        - Horizontal bars (rpyH(pi/2,0,0), lengthHcage width) give the row z-positions on
          that same layer.
        - The "near" layer is the vertical-post x-value with the smallest |x|. If two layers
          are symmetric (tied |x|, e.g. front/back at �thickness/2), one is picked
          deterministically (the smaller signed x of the tied candidates).

        Sorted by y ascending (left -> right, primary key), then z descending
        (high -> low, secondary key).
        """
        tree = ET.parse(urdf_path)
        root = tree.getroot()

        box = root.find(".//collision/geometry/box")
        if box is None:
            raise ValueError(f"No <collision><geometry><box> found in {urdf_path}")
        size_str = box.get("size")
        sx, sy, sz = [float(v) for v in size_str.split()]
        half_extents = [sx / 2.0, sy / 2.0, sz / 2.0]
        height = sz
        width = 2.0 * half_extents[1]

        tol_angle = 1e-3
        tol_len = 1e-2

        vertical_xy = []  # (x, y) of each full-height vertical post
        horizontal_xz = []  # (x, z) of each full-width horizontal bar

        for visual in root.findall(".//visual"):
            geom = visual.find("geometry/cylinder")
            if geom is None:
                continue
            length = float(geom.get("length"))

            origin = visual.find("origin")
            xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()]
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]

            is_vertical = all(abs(v) < tol_angle for v in rpy)  # cylinder axis along Z
            is_full_height = abs(length - height) < tol_len

            # horizontal-along-Y bars: rotated 90deg about X -> rpy ~ (pi/2, 0, 0)
            is_horizontal_y = (abs(rpy[0] - math.pi / 2.0) < tol_angle
                               and abs(rpy[1]) < tol_angle
                               and abs(rpy[2]) < tol_angle)
            is_full_width = abs(length - width) < tol_len

            if is_vertical and is_full_height:
                x, y, _ = xyz
                vertical_xy.append((round(x, 4), round(y, 4)))
            elif is_horizontal_y and is_full_width:
                x, _, z = xyz
                horizontal_xz.append((round(x, 4), round(z, 4)))

        if len(vertical_xy) == 0:
            raise ValueError(f"No full-height vertical posts found in {urdf_path}  check generator convention")
        if len(horizontal_xz) == 0:
            raise ValueError(f"No full-width horizontal bars found in {urdf_path}  check generator convention")

        # ---- pick the layer nearest to x=0 ----
        layer_xs = sorted(set(x for (x, _) in vertical_xy))
        min_abs_x = min(abs(x) for x in layer_xs)
        candidate_xs = [x for x in layer_xs if abs(abs(x) - min_abs_x) < tol_len]
        near_x = candidate_xs[0]  # deterministic pick if multiple layers tie (e.g. symmetric front/back)

        node_y = sorted(set(y for (x, y) in vertical_xy if abs(x - near_x) < tol_len))
        node_z_all = sorted(set(z for (x, z) in horizontal_xz if abs(x - near_x) < tol_len), reverse=True)
        node_z = [z for z in node_z_all if self.min_height_considered<z <= self.max_height_considered]

        if len(node_z) == 0:
            raise ValueError(f"No horizontal bars below height={self.max_height_considered}m on the near layer in {urdf_path}")

        # y ascending (left->right) outer, z descending (high->low) inner
        node_local_positions = [[near_x, y, z] for y in node_y for z in node_z]

        return half_extents, node_local_positions

    def _parse_urdf_geometry(self, urdf_path):
        """Single XML pass: returns (half_extents [3], node_local_positions [[x,y,z], ...], near_layer_x)

        node_local_positions: local-frame grid-intersection points on the rebar LAYER NEAREST
        x=0 (the side facing the agent), restricted to
        self.min_height_considered < z <= self.max_height_considered.

        - Vertical posts (rpyH(0,0,0), lengthHcage height) give the layer's x-value and the
          column y-positions.
        - Horizontal bars (rpyH(pi/2,0,0), lengthHcage width) give the row z-positions on
          that same layer.
        - The "near" layer is the vertical-post x-value with the smallest |x|. If two layers
          are symmetric (tied |x|, e.g. front/back at �thickness/2), one is picked
          deterministically (the smaller signed x of the tied candidates).

        Sorted by y ascending (left -> right, primary key), then z descending
        (high -> low, secondary key).

        near_layer_x: the local x-offset of the near-facing rebar layer (shared by every returned node)."""
        tree = ET.parse(urdf_path)
        root = tree.getroot()

        box = root.find(".//collision/geometry/box")
        if box is None:
            raise ValueError(f"No <collision><geometry><box> found in {urdf_path}")
        size_str = box.get("size")
        sx, sy, sz = [float(v) for v in size_str.split()]
        half_extents = [sx / 2.0, sy / 2.0, sz / 2.0]
        height = sz
        width = 2.0 * half_extents[1]

        tol_angle = 1e-3
        tol_len = 1e-2

        vertical_xy = []
        horizontal_xz = []

        for visual in root.findall(".//visual"):
            geom = visual.find("geometry/cylinder")
            if geom is None:
                continue
            length = float(geom.get("length"))

            origin = visual.find("origin")
            xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()]
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]

            is_vertical = all(abs(v) < tol_angle for v in rpy)
            is_full_height = abs(length - height) < tol_len

            is_horizontal_y = (abs(rpy[0] - math.pi / 2.0) < tol_angle
                               and abs(rpy[1]) < tol_angle
                               and abs(rpy[2]) < tol_angle)
            is_full_width = abs(length - width) < tol_len

            if is_vertical and is_full_height:
                x, y, _ = xyz
                vertical_xy.append((round(x, 4), round(y, 4)))
            elif is_horizontal_y and is_full_width:
                x, _, z = xyz
                horizontal_xz.append((round(x, 4), round(z, 4)))

        if len(vertical_xy) == 0:
            raise ValueError(f"No full-height vertical posts found in {urdf_path}  check generator convention")
        if len(horizontal_xz) == 0:
            raise ValueError(f"No full-width horizontal bars found in {urdf_path}  check generator convention")

        layer_xs = sorted(set(x for (x, _) in vertical_xy))
        min_abs_x = min(abs(x) for x in layer_xs)
        candidate_xs = [x for x in layer_xs if abs(abs(x) - min_abs_x) < tol_len]
        near_x = candidate_xs[0]

        #node_y = sorted(set(y for (x, y) in vertical_xy if abs(x - near_x) < tol_len))
        node_y = sorted(set(y for (x, y) in vertical_xy if abs(x - near_x) < tol_len), reverse = self.horizontal_order)

        node_z_all = sorted(set(z for (x, z) in horizontal_xz if abs(x - near_x) < tol_len), reverse=self.vertical_order)
        node_z = [z for z in node_z_all if self.min_height_considered <= z <= self.max_height_considered]

        if len(node_z) == 0:
            raise ValueError(
                f"No horizontal bars in height range ({self.min_height_considered}, "
                f"{self.max_height_considered}] on the near layer in {urdf_path}"
            )

        node_local_positions = [[near_x, y, z] for y in node_y for z in node_z]

        return half_extents, node_local_positions, near_x


    def _load_obstacle_asset_urdf_backup(self):
        self._obstacle_assets = []
        urdf_paths = self.obstacle_urdf_dirs
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.disable_gravity = True

        half_extents_list = []
        top_nodes_list = []
        near_layer_x_list = []  # one scalar x-offset per obstacle type

        for urdf_path in urdf_paths:
            asset_root, asset_file = os.path.split(urdf_path)
            obstacle_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
            self._obstacle_assets.append(obstacle_asset)

            half_extents, top_node_positions, near_x = self._parse_urdf_geometry(urdf_path)
            half_extents_list.append(half_extents)
            top_nodes_list.append(torch.tensor(top_node_positions, device=self.device, dtype=torch.float))
            near_layer_x_list.append(near_x)

        half_extents_tensor = torch.tensor(half_extents_list, device=self.device, dtype=torch.float)
        self._obstacle_half_extents = half_extents_tensor.unsqueeze(0).expand(self.num_envs, -1, -1)

        self._obstacle_top_nodes_local = top_nodes_list
        self._obstacle_near_layer_x = torch.tensor(near_layer_x_list, device=self.device, dtype=torch.float)  # [K]

        return len(urdf_paths)

    def _load_obstacle_asset_urdf(self):
        self._obstacle_assets = []
        urdf_paths = self.obstacle_urdf_dirs
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.disable_gravity = True

        half_extents_list = []
        top_nodes_list = []
        near_layer_x_list = []

        for urdf_path in urdf_paths:
            asset_root, asset_file = os.path.split(urdf_path)
            obstacle_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
            self._obstacle_assets.append(obstacle_asset)

            half_extents, top_node_positions, near_x = self._parse_urdf_geometry(urdf_path)
            half_extents_list.append(half_extents)
            top_nodes_list.append(torch.tensor(top_node_positions, device=self.device, dtype=torch.float))
            near_layer_x_list.append(near_x)

        half_extents_tensor = torch.tensor(half_extents_list, device=self.device, dtype=torch.float)
        self._obstacle_half_extents = half_extents_tensor.unsqueeze(0).expand(self.num_envs, -1, -1)

        self._obstacle_top_nodes_local = top_nodes_list
        self._obstacle_near_layer_x = torch.tensor(near_layer_x_list, device=self.device, dtype=torch.float)  # [K]

        # ---- pad node sequences to a common length so we can gather without a per-type loop ----
        num_nodes_list = [t.shape[0] for t in top_nodes_list]
        M_max = max(num_nodes_list)
        K = len(top_nodes_list)

        node_seq_padded = torch.zeros([K, M_max, 3], device=self.device, dtype=torch.float)
        for k, t in enumerate(top_nodes_list):
            node_seq_padded[k, :t.shape[0]] = t

        self._obstacle_node_seq_padded = node_seq_padded  # [K, M_max, 3]
        self._obstacle_num_nodes_tensor = torch.tensor(num_nodes_list, device=self.device, dtype=torch.long)  # [K]
        # nodes per column (= number of heights): the list is column by column, so
        # node index = column * num_heights + height index
        num_heights_list = [len({round(float(z), 4) for z in t[:, 2].tolist()}) for t in top_nodes_list]
        self._obstacle_num_heights_tensor = torch.tensor(num_heights_list, device=self.device, dtype=torch.long)  # [K]

        return len(urdf_paths)

    def _build_obstacle(self,env_id, env_ptr):
        #self._obstacle_handles.append([])

        col_group = env_id
        col_filter = 2  # 0 so it collides with the humanoid (unlike markers, which use col_filter=2 to be non-collidable)
        segmentation_id = 0

        env_obstacle_handles = []

        for slot_id, obstacle_asset in enumerate(self._obstacle_assets):
            default_pose = gymapi.Transform()
            default_pose.p = gymapi.Vec3(10., 10., 10.)
            obstacle_handle = self.gym.create_actor(env_ptr, obstacle_asset, default_pose,
                                                    f"obstacle_{env_id}_{slot_id}", col_group, col_filter, segmentation_id)
            self.gym.set_rigid_body_color(env_ptr, obstacle_handle, 0, gymapi.MESH_VISUAL,
                                          gymapi.Vec3(0.5, 0.5, 0.5))
            env_obstacle_handles.append(obstacle_handle)

            idx = self.gym.get_actor_index(env_ptr, obstacle_handle, gymapi.DOMAIN_SIM)
            #self._obstacle_actor_idx[slot_id,env_id]=idx
            self._obstacle_actor_ids.append(idx)

        self._obstacle_handles[env_id]=env_obstacle_handles
        return

    def _build_obstacle_state_tensors(self):

        #self._root_states will give a tensor of [number of actor, 13]
        #13 refers to
        #   position (3)
        #   orientation quaternion (4)
        #   linear velocity (3)
        #   angular velocity (3)
        num_actors = self._root_states.shape[0] // self.num_envs #the number of actor per environment

        num_actors = self.get_num_actors_per_env()
        num_non_obstacle=num_actors-self.obstacle_number

        num_types = len(self._obstacle_assets)

        # The "view" function divide the tensor of self._root_states with size: [(1+number_of_nodes)*num_envs), number_of_states_attr]
        # into --->  a new tensor with a new size: [num_envs,(1+number_of_nodes), number_of_states_attr]
        all_actor_states = self._root_states.view(self.num_envs, num_actors, self._root_states.shape[-1])
        self._obstacle_states  = all_actor_states[..., num_non_obstacle:num_non_obstacle + self.obstacle_number, :]

        #idx = self._obstacle_actor_idx.unsqueeze(-1).expand(-1, -1, self._root_states.shape[-1])  # [num_type, num_env, D]
        #self._obstacle_states = torch.gather(all_actor_states, 1, idx)  # [num_type, num_env, D]
        self._obstacle_pos = self._obstacle_states[..., 0:3]#[num_env, number of obstacles,3]
        self._obstacle_rot = self._obstacle_states[..., 3:7]#[num_env, number of obstacles,4]

        self._obstacle_actor_ids=torch.tensor(self._obstacle_actor_ids, device=self.device,dtype=torch.int32)
        return

    def _update_obstacle(self):  # Obstacle 4
        """
        self._obstacle_pos[..., 0:2] = self._obstacle_center_pos.unsqueeze(1)
        self._obstacle_pos[..., 2] = 0.
        self._obstacle_rot[..., :] = self.obstacle_quat
        """
        self._obstacle_pos[..., 0:2] = self._obstacle_center_pos  # [N, K, 2], no unsqueeze needed now
        z_active = torch.zeros_like(self._obstacle_active_mask, dtype=torch.float)
        z_parked = torch.full_like(z_active, self._obstacle_park_z)
        self._obstacle_pos[..., 2] = torch.where(self._obstacle_active_mask, z_active, z_parked)
        self._obstacle_rot[..., :] = self.obstacle_quat

        return

    # ====================================Task=====================================
    # 1. reset task
    #hys
    # this function is called in the pre_physics_steps:
    # - when a new environment is generated at the very begining of the training
    # - if the task in the environment is finished and the
    # - reset task is run after reseting the  actor, env tensors, sim tensors, obs of the agent body
    # ===============================

    def _reset_task(self, env_ids, sys_reset_env=True):
        n = len(env_ids)
        if n == 0:
            return
        if self.debug and self.print_reward:
            print(f"number of envs: {n}")
            if torch.any(env_ids == 0):
                print(f"============reset env 0============")

        if sys_reset_env:
            long_dist_min = 0.5
            long_dist_max = 10.0
            short_dist_min = 0.3
            short_dist_max = 0.5

            root_pos = self._humanoid_root_states[env_ids, 0:3]
            near_task_mask = (torch.rand([n], dtype=torch.float, device=self.device) < self._near_prob)
            back_task_indice = torch.rand([n], dtype=torch.float, device=self.device)
            task_direction = torch.where(back_task_indice < self._back_prob, -1, 1)

            near_rand_dist_ratio = torch.rand([n], dtype=torch.float, device=self.device)
            long_rand_dist_ratio = torch.randn([n], dtype=torch.float, device=self.device) * 0.15 + 0.5
            long_rand_dist_ratio = torch.clamp(long_rand_dist_ratio, 0.0, 1.0)
            rand_distance = torch.where(near_task_mask,
                                        near_rand_dist_ratio * (short_dist_max - short_dist_min) + short_dist_min,
                                        task_direction * (long_rand_dist_ratio * (
                                                long_dist_max - long_dist_min) + long_dist_min)
                                        )

            rand_sin = (torch.rand([n], device=self.device) * 2. - 1.) * 0.7
            rand_cos = torch.sqrt(1 - rand_sin * rand_sin)

            obstacle_xy = torch.stack([
                rand_distance * rand_cos + root_pos[..., 0],
                rand_distance * rand_sin + root_pos[..., 1]
            ], dim=-1)  # [n, 2]

            active_idx = torch.randint(0, self.num_obstacle, [n], device=self.device)

            self._obstacle_active_mask[env_ids] = False
            self._obstacle_active_mask[env_ids, active_idx] = True
            self._obstacle_active_idx[env_ids] = active_idx
            self._obstacle_center_pos[env_ids, active_idx] = obstacle_xy

            rand_angle_deg = torch.where(
                near_task_mask,
                torch.zeros([n], device=self.device),
                (torch.rand([n], device=self.device) * 2.0 - 1.0) * 45.0
            )
            rand_angle_rad = (rand_angle_deg / 180.0) * math.pi
            axis = torch.zeros([n, 3], device=self.device)
            axis[..., 2] = 1.0
            self.obstacle_quat[env_ids, active_idx] = quat_from_angle_axis(rand_angle_rad, axis)

            # ---- randomly reverse traversal direction ----
            self._obstacle_reversed[env_ids] = torch.rand([n], device=self.device) < self.random_reverse_rate
            #self._obstacle_reversed[env_ids] = torch.zeros([n], device=self.device)
            # ---- horizontal_random: 50 % start at the other end of the cage ----
            if self.horizontal_random:
                self._obstacle_h_flipped[env_ids] = torch.rand([n], device=self.device) < 0.5
            else:
                self._obstacle_h_flipped[env_ids] = False
            # ---- reset per-node finished tracking, start at traversal position 0 ----
            self._node_finished[env_ids] = False
            self._current_node_idx[env_ids] = 0
            self._node_overflow[env_ids]=False

            # new episode: clear the evaluation counters, new episode id, reset row in the monitoring log
            self._reset_episode_eval(env_ids, n)

        else:
            active_idx = self._obstacle_active_idx[env_ids]
            num_nodes = self._obstacle_num_nodes_tensor[active_idx]

            cur_pos = self._current_node_idx[env_ids]
            self._node_finished[env_ids, cur_pos] = True

            if self.random_node:
                step = torch.randint(self.random_node_min, self.random_node_max + 1, [n], device=self.device)
                self._obstacle_reversed[env_ids] = torch.rand([n], device=self.device) < self.random_reverse_rate
            else:
                step = torch.ones([n], dtype=torch.long, device=self.device)

            next_pos = cur_pos + step
            overflow_mask = next_pos >= num_nodes
            self._node_overflow[env_ids] = self._node_overflow[env_ids] | overflow_mask   # NEW

            M_max = self._node_finished.shape[1]
            pos_range = torch.arange(M_max, device=self.device).unsqueeze(0).expand(n, M_max)
            valid_mask = (pos_range < num_nodes.unsqueeze(-1)) & (~self._node_finished[env_ids])
            any_valid = valid_mask.any(dim=-1)
            first_unfinished = torch.argmax(valid_mask.float(), dim=-1)
            first_unfinished = torch.where(any_valid, first_unfinished, torch.zeros_like(first_unfinished))

            next_pos = torch.where(overflow_mask, first_unfinished, next_pos)
            self._current_node_idx[env_ids] = next_pos

        # ---- compute world target position from current traversal position ----
        active_idx = self._obstacle_active_idx[env_ids]
        pos = self._current_node_idx[env_ids]
        num_nodes = self._obstacle_num_nodes_tensor[active_idx]
        # ---- randomly reverse traversal direction ----
        reversed_flag = self._obstacle_reversed[env_ids]

        actual_idx = torch.where(reversed_flag, num_nodes - 1 - pos, pos)

        # ---- horizontal_random: mirror the column, keep the height (still top to bottom) ----
        n_h = self._obstacle_num_heights_tensor[active_idx]
        n_cols = num_nodes // n_h
        col, row = actual_idx // n_h, actual_idx % n_h
        actual_idx = torch.where(self._obstacle_h_flipped[env_ids], (n_cols - 1 - col) * n_h + row, actual_idx)

        obstacle_xy = self._obstacle_center_pos[env_ids, active_idx]
        obstacle_quat_flat = self.obstacle_quat[env_ids, active_idx]
        obstacle_origin_world = torch.cat([obstacle_xy, torch.zeros([n, 1], device=self.device)], dim=-1)

        selected_local_node = self._obstacle_node_seq_padded[active_idx, actual_idx]  # [n, 3]

        world_node_pos = obstacle_origin_world + quat_rotate(obstacle_quat_flat, selected_local_node)

        if self.active_random_height > 0:
            random_height_offset = torch.rand([n], device=self.device) * self.active_random_height
            world_node_pos[..., 2] = world_node_pos[..., 2] + random_height_offset

        self._tar_pos[env_ids] = world_node_pos
        self._tar_rot[env_ids] = obstacle_quat_flat
        self._tar_progress[env_ids] = torch.zeros([n], dtype=torch.float, device=self.device)
        self._cur_node_actual_idx[env_ids] = actual_idx

        # ---- a new node task has been generated ----
        # with reset_on_overflow, an env whose sequence just ran past its last node ends its episode
        # instead, so no new task is counted (or logged) for it
        if (not sys_reset_env) and self.reset_on_overflow:
            new_ids = env_ids[~self._node_overflow[env_ids]]
        else:
            new_ids = env_ids
        if len(new_ids) > 0:
            self._task_duration[new_ids] = self._sample_task_duration(len(new_ids))
            self._task_steps[new_ids] = 0
            self._task_reached[new_ids] = False
            self._task_finished[new_ids] = False
            self._ep_tasks_generated[new_ids] += 1
            if self._eval_logging:
                self._log_task_durations(new_ids)

        return

    def _reset_task_backup(self, env_ids, sys_reset_env=True):
        n = len(env_ids)
        if self.debug:
            if n != 0:
                print(f"number of envs: {n}")
                if torch.any(env_ids == 0):
                    print(f"============reset env 0============")

        if self.random_duration:
            self._task_duration[env_ids] = torch.rand([n], device=self.device) * (
                        self.task_duration_max - self.task_duration) + self.task_duration

        if sys_reset_env:
            long_dist_min = 0.5
            long_dist_max = 10.0
            short_dist_min = 0.3
            short_dist_max = 0.5

            root_pos = self._humanoid_root_states[env_ids, 0:3]
            near_task_mask = (torch.rand([n], dtype=torch.float, device=self.device) < self._near_prob)
            back_task_indice = torch.rand([n], dtype=torch.float, device=self.device)
            task_direction = torch.where(back_task_indice < self._back_prob, -1, 1)

            near_rand_dist_ratio = torch.rand([n], dtype=torch.float, device=self.device)
            long_rand_dist_ratio = torch.randn([n], dtype=torch.float, device=self.device) * 0.15 + 0.5
            long_rand_dist_ratio = torch.clamp(long_rand_dist_ratio, 0.0, 1.0)
            rand_distance = torch.where(near_task_mask,
                                        near_rand_dist_ratio * (short_dist_max - short_dist_min) + short_dist_min,
                                        task_direction * (long_rand_dist_ratio * (
                                                long_dist_max - long_dist_min) + long_dist_min)
                                        )

            rand_sin = (torch.rand([n], device=self.device) * 2. - 1.) * 0.7
            rand_cos = torch.sqrt(1 - rand_sin * rand_sin)

            obstacle_xy = torch.stack([
                rand_distance * rand_cos + root_pos[..., 0],
                rand_distance * rand_sin + root_pos[..., 1]
            ], dim=-1)  # [n, 2]

            active_idx = torch.randint(0, self.num_obstacle, [n], device=self.device)

            self._obstacle_active_mask[env_ids] = False
            self._obstacle_active_mask[env_ids, active_idx] = True
            self._obstacle_active_idx[env_ids] = active_idx
            self._obstacle_center_pos[env_ids, active_idx] = obstacle_xy

            rand_angle_deg = torch.where(
                near_task_mask,
                torch.zeros([n], device=self.device),
                (torch.rand([n], device=self.device) * 2.0 - 1.0) * 45.0
            )
            rand_angle_rad = (rand_angle_deg / 180.0) * math.pi
            axis = torch.zeros([n, 3], device=self.device)
            axis[..., 2] = 1.0
            self.obstacle_quat[env_ids, active_idx] = quat_from_angle_axis(rand_angle_rad, axis)

            # ---- randomly reverse traversal direction ----
            self._obstacle_reversed[env_ids] = torch.rand([n], device=self.device) < self.random_reverse_rate

            # ---- reset per-node finished tracking, start at traversal position 0 ----
            self._node_finished[env_ids] = False
            self._current_node_idx[env_ids] = 0

        else:
            active_idx = self._obstacle_active_idx[env_ids]
            num_nodes = self._obstacle_num_nodes_tensor[active_idx]

            cur_pos = self._current_node_idx[env_ids]
            self._node_finished[env_ids, cur_pos] = True

            if self.random_node:
                step = torch.randint(self.random_node_min, self.random_node_max + 1, [n], device=self.device)
            else:
                step = torch.ones([n], dtype=torch.long, device=self.device)

            next_pos = cur_pos + step
            overflow_mask = next_pos >= num_nodes

            M_max = self._node_finished.shape[1]
            pos_range = torch.arange(M_max, device=self.device).unsqueeze(0).expand(n, M_max)
            valid_mask = (pos_range < num_nodes.unsqueeze(-1)) & (~self._node_finished[env_ids])
            any_valid = valid_mask.any(dim=-1)
            first_unfinished = torch.argmax(valid_mask.float(), dim=-1)
            first_unfinished = torch.where(any_valid, first_unfinished, torch.zeros_like(first_unfinished))

            next_pos = torch.where(overflow_mask, first_unfinished, next_pos)
            self._current_node_idx[env_ids] = next_pos

        # ---- compute world target position from current traversal position ----
        active_idx = self._obstacle_active_idx[env_ids]
        pos = self._current_node_idx[env_ids]
        num_nodes = self._obstacle_num_nodes_tensor[active_idx]
        reversed_flag = self._obstacle_reversed[env_ids]

        actual_idx = torch.where(reversed_flag, num_nodes - 1 - pos, pos)

        obstacle_xy = self._obstacle_center_pos[env_ids, active_idx]
        obstacle_quat_flat = self.obstacle_quat[env_ids, active_idx]
        obstacle_origin_world = torch.cat([obstacle_xy, torch.zeros([n, 1], device=self.device)], dim=-1)

        selected_local_node = self._obstacle_node_seq_padded[active_idx, actual_idx]  # [n, 3]

        world_node_pos = obstacle_origin_world + quat_rotate(obstacle_quat_flat, selected_local_node)

        if self.active_random_height > 0:
            random_height_offset = torch.rand([n], device=self.device) * self.active_random_height
            world_node_pos[..., 2] = world_node_pos[..., 2] + random_height_offset

        self._tar_pos[env_ids] = world_node_pos
        self._tar_rot[env_ids] = obstacle_quat_flat
        self._tar_progress[env_ids] = torch.zeros([n], dtype=torch.float, device=self.device)

        return


    #todo [hys|x]:
    # change the reset task mask according to the progress of the task
    # if task progress is 1 trigger reset task
    # update task is called at pre_physics_step

    def _update_task(self):
        max_timer_dura = self._task_duration + self.task_renew_buff + 0.001
        task_finish_mask = self._tar_progress >= self._task_duration

        self._tar_progress = torch.where(
            torch.logical_or(self._task_on_work, task_finish_mask),
            #torch.clamp(self._tar_progress + self.dt, max=max_timer_dura),
            torch.minimum(self._tar_progress + self.dt, max_timer_dura),
            self._tar_progress
        )

        # ---- evaluation: first reach and completion of the current node ----
        zero_steps = torch.zeros_like(self._task_steps)

        newly_reached = self._task_on_work & (~self._task_reached)
        self._task_reached |= newly_reached
        self._ep_reach_steps_sum += torch.where(newly_reached, self._task_steps, zero_steps)
        self._ep_reach_count += newly_reached.long()

        newly_finished = (self._tar_progress >= self._task_duration) & (~self._task_finished)
        self._task_finished |= newly_finished
        self._ep_nodes_finished += newly_finished.long()
        self._ep_completion_steps_sum += torch.where(newly_finished, self._task_steps, zero_steps)

        if (not self.headless):
            for env_id, env_ptr in enumerate(self.envs):
                marker_handle = self._marker_handles[env_id]
                if (self._tar_progress[env_id] >= self._task_duration[env_id]):
                    self.gym.set_rigid_body_color(env_ptr, marker_handle, 0, gymapi.MESH_VISUAL,
                                                  gymapi.Vec3(0.0, 0.5, 0.0))
                else:
                    self.gym.set_rigid_body_color(env_ptr, marker_handle, 0, gymapi.MESH_VISUAL,
                                                  gymapi.Vec3(0.8, 0.0, 0.0))

        reset_task_mask = self._tar_progress >= max_timer_dura
        rest_env_ids = reset_task_mask.nonzero(as_tuple=False).flatten()
        if len(rest_env_ids) > 0:
            self._reset_task(rest_env_ids, sys_reset_env=False)

        return

    #todo:[hys]
    # 1. observe the task progress[x]
    # 2.register the task on work to self._task_on_work [x]
    # observations include the position of the tar poisiton, and the root states
    def _compute_task_obs(self, env_ids=None):
        #reach_distance = 0.3
        reach_distance = self.task_reach_dist
        if (env_ids is None):
            root_states = self._humanoid_root_states
            tar_pos = self._tar_pos
            tar_rot= self._tar_rot
            reach_body_pos=self._rigid_body_pos[:, self._reach_body_id, :]
            #_tar_progress=self._tar_progress
            _tar_progress=self._tar_progress/self._task_duration
            pre_root_pos = self._prev_root_pos
            reach_body_pos_diff = (reach_body_pos-tar_pos.unsqueeze(1))
            reach_body_pos_err = torch.sum(reach_body_pos_diff*reach_body_pos_diff, dim=-1)
            reach_body_pos_distance=torch.sqrt(reach_body_pos_err)
            #touching_mask = torch.all(reach_body_pos_distance <= 0.2, dim=1)
            task_on_work=torch.all(reach_body_pos_distance <= reach_distance, dim=1)
            self._task_on_work=task_on_work

            obstacle_pos = self._obstacle_pos
            obstacle_rot = self._obstacle_rot
            obstacle_half_extents = self._obstacle_half_extents

        else:
            root_states = self._humanoid_root_states[env_ids]
            tar_pos = self._tar_pos[env_ids]
            tar_rot = self._tar_rot[env_ids]
            reach_body_pos=self._rigid_body_pos[env_ids]
            reach_body_pos=reach_body_pos[:,self._reach_body_id,:]
            #_tar_progress=self._tar_progress[env_ids]
            _tar_progress=self._tar_progress[env_ids]/self._task_duration[env_ids]
            pre_root_pos = self._prev_root_pos[env_ids]
            reach_body_pos_diff = (reach_body_pos-tar_pos.unsqueeze(1))
            reach_body_pos_err = torch.sum(reach_body_pos_diff*reach_body_pos_diff, dim=-1)
            reach_body_pos_distance=torch.sqrt(reach_body_pos_err)
            #touching_mask = torch.all(reach_body_pos_distance <= 0.2, dim=1)
            task_on_work=torch.all(reach_body_pos_distance <= reach_distance, dim=1)
            self._task_on_work[env_ids]=task_on_work

            obstacle_pos = self._obstacle_pos[env_ids]
            obstacle_rot = self._obstacle_rot[env_ids]
            obstacle_half_extents = self._obstacle_half_extents[env_ids]

        task_obs=compute_location_observations3(root_states, tar_pos, pre_root_pos, self.dt, _tar_progress, task_on_work)

        tar_orient_obs = compute_target_orientation_obs(root_states[:, 3:7], tar_rot)

        ray_obs = compute_ray_obstacle_observations(
            root_states[:, 0:3], root_states[:, 3:7],
            obstacle_pos, obstacle_rot, obstacle_half_extents,
            self._ray_num_rays_per_layer, self._ray_max_dist, self._ray_height_offsets
        )

        if env_ids is None:
            self._last_ray_obs = ray_obs.detach()

        #obs = torch.cat([task_obs, ray_obs], dim=-1)
        obs = torch.cat([task_obs, tar_orient_obs, ray_obs], dim=-1)
        #obs = task_obs
        return obs


    #[todo| done]:change the JIT compute_reach_reward function
    def _compute_reward(self, actions):
        reach_body_pos = self._rigid_body_pos[:, self._reach_body_id, :]
        root_rot = self._humanoid_root_states[..., 3:7]
        root_pos = self._humanoid_root_states[..., 0:3]
        pre_root_pos=self._prev_root_pos
        #task_progress= self._tar_progress
        task_progress= self._tar_progress/self._task_duration

        task_on_work = self._task_on_work

        if self.debug:
            rwd = compute_reach_reward_4(reach_body_pos,
                                         root_pos,
                                         pre_root_pos,
                                         root_rot,
                                         self._tar_pos,
                                         self._tar_rot,
                                         self._tar_speed,
                                         self.dt,
                                         task_progress,
                                         task_on_work
                                         )
            # tensor[0:total reward; 1:vel_rwd; 2:reach_body_reward;
            #       3:orient_rwd;   4:progress reward;   5:task_on_work]
            if self.print_reward:
                print(
                    f"{rwd[0][0]:<20};\t {rwd[1][0]:<20};\t{rwd[2][0]:<20};\t{rwd[3][0]:<20};\t{rwd[4][0]:<20};\t{rwd[5][0]};")
            if self._eval_logging:
                self._monitor_rewards(rwd)   # completes this step's monitoring row
            self.rew_buf[:] = rwd[0]

        else:
            rwd = compute_reach_reward_4(reach_body_pos,
                                         root_pos,
                                         pre_root_pos,
                                         root_rot,
                                         self._tar_pos,
                                         self._tar_rot,
                                         self._tar_speed,
                                         self.dt,
                                         task_progress,
                                         task_on_work
                                         )
            self.rew_buf[:] = rwd[0]
        return


    #####################################################################
    ###=================== Rendering ======================###
    #####################################################################
    #only for visualization. called when the function render() is called
    #function to draw the task to move the targeted body part to the target position
    # todo:
    #  1. task color change according to the task progress [done]
    #  2. change the size of the task zone accordingly [x]
    #  ---refer to the changes in _update_marker
    def _draw_task(self):
        # use this function to  and red points in the scene,
        #self._update_marker()
        # then create the new visualization of the new target position
        cols = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)

        #remove the previous lines
        self.gym.clear_lines(self.viewer)

        #draw obs rays
        #self._draw_rays()
        self._draw_tar_orientation()

        #hys modification
        #get the tar_pos
        ends = self._tar_pos

        #for each reach_body_id, create the start end pairs
        st_vert = []
        for id in self._reach_body_id:
            starts = self._rigid_body_pos[:, id, :]  # (env_num,3)
            vert = torch.cat([starts, ends], dim=-1).cpu().numpy()  # (env_num,6)
            st_vert.append(vert)
        verts = np.stack(st_vert, axis=1)  # (env_num,target_part_num,6)

        for i, env_ptr in enumerate(self.envs):
            curr_verts = verts[i] #(target_part_num,6)
            for curr_vert in curr_verts:
                curr_vert = curr_vert.reshape([1, 6])
                self.gym.add_lines(self.viewer, env_ptr, curr_vert.shape[0], curr_vert, cols)
        return

    def _draw_rays(self):
        #self.gym.clear_lines(self.viewer)

        root_states = self._humanoid_root_states
        root_pos = root_states[:, 0:3]
        root_rot = root_states[:, 3:7]

        N = self.num_envs
        R = self._ray_num_rays_per_layer
        # B=len(self._ray_height_offsets)
        B = self._ray_height_offsets.shape[0]

        angles = torch.arange(R, device=self.device, dtype=torch.float) * (2.0 * math.pi / R)
        local_dirs = torch.stack([torch.cos(angles), torch.sin(angles), torch.zeros_like(angles)], dim=-1)

        heading_rot = torch_utils.calc_heading_quat(root_rot)
        heading_rot_b = heading_rot.unsqueeze(1).expand(N, R, 4).reshape(N * R, 4)
        local_dirs_b = local_dirs.unsqueeze(0).expand(N, R, 3).reshape(N * R, 3)
        world_dirs = quat_rotate(heading_rot_b, local_dirs_b).reshape(N, R, 3)

        offset_vec = torch.stack([torch.zeros_like(self._ray_height_offsets),
                                  torch.zeros_like(self._ray_height_offsets),
                                  self._ray_height_offsets], dim=-1)
        origins = root_pos.unsqueeze(1) + offset_vec.unsqueeze(0)

        # ---- use cached ray_obs instead of recomputing ----
        if not hasattr(self, '_last_ray_obs'):
            return  # not computed yet (e.g. very first frame before _compute_task_obs ran)
        ray_obs = self._last_ray_obs.reshape(N, B, R)

        touched = ray_obs > 0.0
        draw_len = torch.where(touched, ray_obs, torch.full_like(ray_obs, self._ray_max_dist))

        origins_b = origins.unsqueeze(2).expand(N, B, R, 3)
        dirs_b = world_dirs.unsqueeze(1).expand(N, B, R, 3)
        ends_b = origins_b + dirs_b * draw_len.unsqueeze(-1)

        origins_np = origins_b.cpu().numpy()
        ends_np = ends_b.cpu().numpy()
        touched_np = touched.cpu().numpy()

        red = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        green = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        for i, env_ptr in enumerate(self.envs):
            verts_list = []
            colors_list = []
            for b in range(B):
                for r in range(R):
                    start = origins_np[i, b, r]
                    end = ends_np[i, b, r]
                    verts_list.append(np.concatenate([start, end]))
                    colors_list.append(red if touched_np[i, b, r] else green)

            verts = np.array(verts_list, dtype=np.float32).reshape(-1, 6)
            colors = np.array(colors_list, dtype=np.float32).reshape(-1, 3)
            self.gym.add_lines(self.viewer, env_ptr, verts.shape[0], verts, colors)

        return

    def _draw_tar_orientation(self):
        root_states = self._humanoid_root_states  # not used for this, but kept for pattern consistency

        N = self.num_envs
        arrow_len = 0.5  # meters, tune to taste

        # forward direction in the target's local frame, rotated into world by tar_rot
        forward = torch.zeros([N, 3], device=self.device)
        forward[..., 0] = 1.0
        world_forward = quat_rotate(self._tar_rot, forward)  # [N, 3]

        starts = self._tar_pos  # [N, 3]
        ends = starts + world_forward * arrow_len  # [N, 3]

        verts = torch.cat([starts, ends], dim=-1).cpu().numpy()  # [N, 6]

        black = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)

        for i, env_ptr in enumerate(self.envs):
            curr_verts = verts[i].reshape([1, 6])
            self.gym.add_lines(self.viewer, env_ptr, curr_verts.shape[0], curr_verts, black)

        return

    def _register_root_and_torso(self, env_id, env_ptr):
        humanoid_handle = self.humanoid_handles[env_id]

        pelvis_id = self.gym.find_actor_rigid_body_handle(env_ptr, humanoid_handle, "pelvis")
        torso_id = self.gym.find_actor_rigid_body_handle(env_ptr, humanoid_handle, "torso")

        assert pelvis_id != -1, "'pelvis' body not found on humanoid actor"
        assert torso_id != -1, "'torso' body not found on humanoid actor"
        if env_id == 0:
            self._pelvis_body_id = pelvis_id
            self._torso_body_id = torso_id

        return


    #####################################################################
    ###=================== monitoring functions ======================###
    #####################################################################
    def _register_posture_bodies(self):
        # order matters: compute_posture_angles indexes by position
        names = ["pelvis", "torso", "head",
                 "right_thigh", "right_shin", "right_foot",
                 "left_thigh", "left_shin", "left_foot"]
        ids = []
        for nm in names:
            b = self.gym.find_actor_rigid_body_handle(self.envs[0], self.humanoid_handles[0], nm)
            assert b != -1, f"body '{nm}' not found on humanoid actor"
            ids.append(b)
        self._posture_body_ids = torch.tensor(ids, device=self.device, dtype=torch.long)
        return

    #####################################################################
    ###=========== evaluation: validation log + monitoring log ========###
    #####################################################################
    # Logs are written in test mode only (self.debug) with self.logging = True.
    #   validation_log_dir : <date>_<task>_episode_log.csv   one row per episode
    #                        <date>_<task>_task_duration.csv one row per generated node task
    #                        <date>_<task>_summary.csv       run totals, written when the run stops
    #   monitor_log_dir    : <date>_<task>_action_log.csv    posture angles + reward terms, every step
    # Both logs use the same episode number (assigned when the episode starts).
    def _init_eval_logging(self, cfg):
        # ---- per-task counters ----
        self._task_steps = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)     # steps since current node task was generated
        self._task_reached = torch.zeros([self.num_envs], device=self.device, dtype=torch.bool)   # hands reached current node at least once
        self._task_finished = torch.zeros([self.num_envs], device=self.device, dtype=torch.bool)  # current node tied (hold complete)

        # ---- per-episode counters ----
        self._ep_steps = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._ep_nodes_finished = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._ep_tasks_generated = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._ep_completion_steps_sum = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._ep_reach_steps_sum = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._ep_reach_count = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._ep_logged = torch.zeros([self.num_envs], device=self.device, dtype=torch.bool)
        self._last_reset_flags = None

        # ---- episode id, assigned when the episode STARTS; shared by the validation and monitoring logs ----
        self._ep_id = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._next_ep_id = 0

        # spine DOF ids (used by the *_backup helpers)
        spine_joint_names = ['abdomen_x', 'abdomen_y', 'abdomen_z']
        self._spine_dof_ids = torch.tensor(
            [self.gym.find_actor_dof_handle(self.envs[0], self.humanoid_handles[0], name) for name in spine_joint_names],
            device=self.device, dtype=torch.long)

        self._eval_logging = self.debug and self.logging

        self.episode_counter = 0
        self._eval_totals = {"steps": 0, "nodes": 0, "tasks": 0, "comp_sum": 0,
                             "reach_sum": 0, "reach_cnt": 0, "falls": 0, "timeouts": 0, "overflows": 0}
        self.episode_col_names = ["episode", "env_id", "episode_steps", "end_reason",
                                  "nodes_finished", "tasks_generated",
                                  "avg_completion_steps", "avg_reach_steps", "num_falls", "cage", "start_end"]

        if self._eval_logging:
            self._run_args = cfg['args']
            today_str = datetime.datetime.now().strftime("%Y%m%d_%H%M")
            task_name = getattr(self._run_args, 'task', self.__class__.__name__)
            log_basename = f"{today_str}_{task_name}"
            settings = (f"\nepisode_max_steps={self.episode_max_steps}, task_timeout_steps={self.task_timeout_steps}, "
                        f"task_timeout_until={self.task_timeout_until}, episodes={self._max_episode_before_exit}, "
                        f"max_tasks={self._max_tasks_before_exit}, task_duration_mode={self.task_duration_mode}, "
                        f"task_duration={self.task_duration}, task_duration_max={self.task_duration_max}, "
                        f"task_duration_mean={self.task_duration_mean}, task_duration_std={self.task_duration_std}, "
                        f"task_duration_min_clamp={self.task_duration_min_clamp}, task_renew_buff={self.task_renew_buff}, "
                        f"task_reach_dist={self.task_reach_dist}, random_node={self.random_node}, "
                        f"horizontal_order={self.horizontal_order}, horizontal_random={self.horizontal_random}, "
                        f"reset_on_overflow={self.reset_on_overflow}, dt={self.dt}\n")

            # ---- validation log: per-episode stats, per-task hold time, run summary ----
            self._log_output_dir = self.validation_log_dir
            save_metadata_dir = os.path.join(self.validation_log_dir, "megadata")
            os.makedirs(save_metadata_dir, exist_ok=True)

            self._episode_log_path = os.path.join(self._log_output_dir, f"{log_basename}_episode_log.csv")
            self._summary_log_path = os.path.join(self._log_output_dir, f"{log_basename}_summary.csv")
            self._task_duration_log_path = os.path.join(self._log_output_dir, f"{log_basename}_task_duration.csv")

            with open(self._episode_log_path, "w", newline="") as f:
                csv.writer(f).writerow(self.episode_col_names)
            with open(self._task_duration_log_path, "w", newline="") as f:
                csv.writer(f).writerow(["episode", "env_id", "task_index", "cage", "node_index", "task_duration_s"])
            self._task_duration_buffer = []
            with open(os.path.join(save_metadata_dir, f"{log_basename}_episode_log.txt"), "w", newline="") as f:
                f.write(str(self._run_args))
                f.write(settings)

            # ---- monitoring log: per-step posture angles + reward terms ----
            monitor_metadata_dir = os.path.join(self.monitor_log_dir, "megadata")
            os.makedirs(monitor_metadata_dir, exist_ok=True)
            self._action_log_path = os.path.join(self.monitor_log_dir, f"{log_basename}_action_log.csv")

            self._action_monitor_env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
            self._action_log_flush_every = 200
            self._action_log_buffer = []
            self._pending_log_rows = {}   # holds this step's posture row until its reward is known

            self.reward_col_names = ["total_reward", "vel_rwd", "reach_body_reward", "orient_rwd", "progress_reward"]
            self.body_angle_col_names = [f"{a}_{ax}_deg"
                                         for a in ["theta1", "theta2", "theta_trunk", "knee_r", "knee_l"]
                                         for ax in ["x", "y", "z"]]

            with open(self._action_log_path, "w", newline="") as f:
                csv.writer(f).writerow(["env_id", "episode no.", "step"]
                                       + self.body_angle_col_names + self.reward_col_names)
            with open(os.path.join(monitor_metadata_dir, f"{log_basename}_action_log.txt"), "w", newline="") as f:
                f.write(str(self._run_args))
                f.write(settings)

        timeout_txt = (f"{self.task_timeout_steps} steps ({self.task_timeout_steps * self.dt:.2f} s) "
                       f"until '{self.task_timeout_until}'"
                       if self.task_timeout_steps is not None and self.task_timeout_steps > 0 else "off")
        print(f"[eval] episode = {self.episode_max_steps} steps ({self.episode_max_steps * self.dt:.1f} s) | "
              f"task timeout = {timeout_txt} | task duration = {self.task_duration_mode} | "
              f"stop after {self._max_episode_before_exit} episodes"
              + (f" or {self._max_tasks_before_exit} tasks" if self._max_tasks_before_exit and self._max_tasks_before_exit > 0 else ""))
        return

    def _reset_episode_eval(self, env_ids, n):
        self._ep_steps[env_ids] = 0
        self._ep_nodes_finished[env_ids] = 0
        self._ep_tasks_generated[env_ids] = 0
        self._ep_completion_steps_sum[env_ids] = 0
        self._ep_reach_steps_sum[env_ids] = 0
        self._ep_reach_count[env_ids] = 0
        self._ep_logged[env_ids] = False

        # new episode id + reset-marker row in the monitoring log
        self._ep_id[env_ids] = torch.arange(self._next_ep_id + 1, self._next_ep_id + 1 + n,
                                            device=self.device, dtype=torch.long)
        self._next_ep_id += n
        if self._eval_logging:
            self._pending_log_rows = {}
            for env_id, ep in zip(torch.as_tensor(env_ids).tolist(), self._ep_id[env_ids].tolist()):
                self._action_log_buffer.append([env_id, ep, "reset"]
                                               + [0] * len(self.body_angle_col_names)
                                               + [0] * len(self.reward_col_names))
            self._flush_action_log()
        return

    def _cage_name(self, k):
        return os.path.splitext(os.path.basename(self.obstacle_urdf_dirs[k]))[0]

    def _log_task_durations(self, env_ids):
        """One row per newly generated node task: episode, task index within the episode, node, hold time."""
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        cols = torch.stack([self._ep_id[env_ids],
                            self._ep_tasks_generated[env_ids],          # already counts this task -> 1-based
                            self._obstacle_active_idx[env_ids],
                            self._cur_node_actual_idx[env_ids]], dim=-1).cpu().tolist()
        durs = self._task_duration[env_ids].cpu().tolist()
        for env_id, (ep, t_idx, k, node), d in zip(env_ids.tolist(), cols, durs):
            self._task_duration_buffer.append([ep, env_id, t_idx, self._cage_name(k), node, round(d, 4)])
        # written to the CSV at the end of every episode (_write_episode_rows) and at the end of the run
        return

    def _flush_task_duration_log(self):
        if len(self._task_duration_buffer) == 0:
            return
        with open(self._task_duration_log_path, "a", newline="") as fh:
            csv.writer(fh).writerows(self._task_duration_buffer)
        self._task_duration_buffer = []
        return

    def _log_finished_episodes(self, fell, task_timeout, hit_max, overflow):
        """Write one CSV row per env whose episode ended this step."""
        new_done = self.reset_buf.bool() & (~self._ep_logged)
        ids = new_done.nonzero(as_tuple=False).flatten().tolist()
        if len(ids) == 0:
            return

        # don't log past the episode budget
        ids = ids[:max(self._max_episode_before_exit - self.episode_counter, 0)]

        flags = torch.stack([fell.long(), task_timeout.long(), hit_max.long(), overflow.long(),
                             self._task_finished.long()], dim=-1).cpu().tolist()
        reasons, falls, timeouts, drop_last = [], [], [], []
        for env_id in ids:
            f, to, mx, of, cur_done = flags[env_id]
            # episode cut off by the step limit: the unfinished node in progress is not counted as generated
            drop_last.append(bool(mx) and not f and not to and not of and not cur_done)
            if f:
                reasons.append("fall")
            elif of:
                reasons.append("node_overflow")      # sequence ran past its last node (all nodes done when random_node=False)
            elif to:
                reasons.append("task_timeout")
            elif mx:
                reasons.append("max_steps")
            else:
                reasons.append("other")
            falls.append(f)
            timeouts.append(to)

        self._write_episode_rows(ids, reasons, falls, timeouts, drop_last)

        if self.episode_counter >= self._max_episode_before_exit:
            self._end_simulation("episode_limit")
        return

    def _write_episode_rows(self, ids, reasons, falls, timeouts, drop_last=None):
        """Append one row per env in `ids` to the episode CSV and add it to the run totals.
        drop_last[i] = True removes the unfinished in-progress node from that episode's tasks_generated."""
        if len(ids) == 0:
            return
        if drop_last is None:
            drop_last = [False] * len(ids)
        idx = torch.tensor(ids, device=self.device, dtype=torch.long)
        self._ep_logged[idx] = True

        stats = torch.stack([self._ep_steps,
                             self._ep_nodes_finished,
                             self._ep_tasks_generated,
                             self._ep_completion_steps_sum,
                             self._ep_reach_steps_sum,
                             self._ep_reach_count], dim=-1)[idx].cpu().tolist()
        ep_ids = self._ep_id[idx].cpu().tolist()   # same episode numbers as the monitoring log
        cages = self._obstacle_active_idx[idx].cpu().tolist()
        # end of the cage the episode started at: horizontal_order=True starts at the left end;
        # a horizontal flip or a full reversal each switch it to the other end
        start_left = (torch.full_like(idx, int(self.horizontal_order), dtype=torch.bool)
                      ^ self._obstacle_h_flipped[idx] ^ self._obstacle_reversed[idx]).cpu().tolist()

        rows = []
        for i, (env_id, reason, f, to, drop, s) in enumerate(zip(ids, reasons, falls, timeouts, drop_last, stats)):
            steps, nodes, tasks, comp_sum, reach_sum, reach_cnt = s
            if drop:
                tasks = max(tasks - 1, 0)

            avg_comp = round(comp_sum / nodes, 2) if nodes > 0 else ""
            avg_reach = round(reach_sum / reach_cnt, 2) if reach_cnt > 0 else ""

            self.episode_counter += 1          # number of finished episodes (used for the stop criterion)
            ep = ep_ids[i]
            rows.append([ep, env_id, steps, reason, nodes, tasks, avg_comp, avg_reach, f, self._cage_name(cages[i]),
                         "left" if start_left[i] else "right"])

            t = self._eval_totals
            t["steps"] += steps
            t["nodes"] += nodes
            t["tasks"] += tasks
            t["comp_sum"] += comp_sum
            t["reach_sum"] += reach_sum
            t["reach_cnt"] += reach_cnt
            t["falls"] += f
            t["timeouts"] += to
            t["overflows"] += int(reason == "node_overflow")

            print(f"[episode {ep} | {self.episode_counter}/{self._max_episode_before_exit} finished] env {env_id} | "
                  f"end: {reason} after {steps} steps | nodes tied {nodes}/{tasks} generated | "
                  f"avg completion steps {avg_comp} | falls {f}")

        with open(self._episode_log_path, "a", newline="") as fh:
            csv.writer(fh).writerows(rows)
        # task hold times of the episode(s) that just ended
        self._flush_task_duration_log()
        return

    def _end_simulation(self, stop_reason):
        """Write the summary CSV, print it, flush the logs, and exit.
        stop_reason: 'episode_limit' or 'task_limit'."""
        if stop_reason == "task_limit":
            # episodes still running get a row too, so the CSV covers every generated task
            ids = (~self._ep_logged).nonzero(as_tuple=False).flatten().tolist()
            finished = self._task_finished.cpu().tolist()
            drop = [not finished[i] for i in ids]  # drop the in-progress node unless it was already tied
            self._write_episode_rows(ids, ["task_limit"] * len(ids), [0] * len(ids), [0] * len(ids), drop)

        t = self._eval_totals
        # overall average = all completion steps / all finished nodes (weighted by node, not by episode)
        avg_comp = t["comp_sum"] / t["nodes"] if t["nodes"] > 0 else float("nan")
        avg_reach = t["reach_sum"] / t["reach_cnt"] if t["reach_cnt"] > 0 else float("nan")
        completion_rate = t["nodes"] / t["tasks"] if t["tasks"] > 0 else float("nan")

        summary = [
            ("stop_reason", stop_reason),
            ("episodes", self.episode_counter),
            ("total_steps", t["steps"]),
            ("tasks_generated", t["tasks"]),
            ("nodes_finished", t["nodes"]),
            ("completion_rate", round(completion_rate, 4)),
            ("avg_completion_steps", round(avg_comp, 2)),
            ("avg_completion_seconds", round(avg_comp * self.dt, 3)),
            ("avg_reach_steps", round(avg_reach, 2)),
            ("num_falls", t["falls"]),
            ("num_task_timeouts", t["timeouts"]),
            ("num_node_overflow", t["overflows"]),
            ("dt", self.dt),
        ]

        with open(self._summary_log_path, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow([k for k, _ in summary])
            writer.writerow([v for _, v in summary])

        print("================ evaluation summary ================")
        for k, v in summary:
            print(f"{k:<24}{v}")
        print(f"{'episode log':<24}{self._episode_log_path}")
        print(f"{'summary':<24}{self._summary_log_path}")
        print(f"{'task duration log':<24}{self._task_duration_log_path}")
        print(f"{'monitoring log':<24}{self._action_log_path}")
        print("====================================================")
        self._flush_action_log()
        self._flush_task_duration_log()
        sys.exit(0)


    def _monitor_actions_backup(self):
        if not hasattr(self, 'actions') or self.actions is None:
            return

        abdomen_actions = self.actions[:, self._spine_dof_ids]  # [num_envs, 3]  same indices as the DOF/obs axis
        monitored = abdomen_actions[self._action_monitor_env_ids]
        monitored_np = monitored.detach().cpu().numpy()

        abdomen_dof_deg = torch.rad2deg(self._dof_pos[:, self._spine_dof_ids])  # [N,3]

        self._pending_log_rows = {}
        for i, env_id in enumerate(self._action_monitor_env_ids.tolist()):
            action_vals = monitored_np[i].tolist()  # [abdomen_x, abdomen_y, abdomen_z] raw actions

            ab_x, ab_y, ab_z = abdomen_dof_deg[env_id].tolist()

            print(f"[step {self._action_log_step_counter[env_id]}] env {env_id} | "
                  f"abdomen action x={action_vals[0]:.3f} y={action_vals[1]:.3f} z={action_vals[2]:.3f} | "
                  f"abdomen DOF (deg) x={ab_x:.2f} y={ab_y:.2f} z={ab_z:.2f}")

            row = [self._action_log_step_counter[env_id], env_id] + action_vals + [ab_x, ab_y, ab_z]
            self._pending_log_rows[env_id] = row

            self._action_log_step_counter[env_id] += 1
        return

    def _monitor_actions(self):
        """Posture angles at the start of the step; the row is completed with rewards in _monitor_rewards."""
        # skip envs whose episode already ended (the HLC loop keeps stepping them until its llc_steps end)
        env_ids = self._action_monitor_env_ids[~self._ep_logged[self._action_monitor_env_ids]]
        self._pending_log_rows = {}
        if len(env_ids) == 0:
            return

        posture = compute_posture_angles(self._rigid_body_pos[env_ids],
                                         self._rigid_body_rot[env_ids],
                                         self._humanoid_root_states[env_ids, 3:7],
                                         self._tar_rot[env_ids],
                                         self._posture_body_ids)                     # [M, 15] rad
        posture_deg = torch.rad2deg(posture).cpu().tolist()
        ep_ids = self._ep_id[env_ids].cpu().tolist()
        steps = self._ep_steps[env_ids].cpu().tolist()   # steps already done in this episode = 0-based index of this step

        for i, env_id in enumerate(env_ids.tolist()):
            a = posture_deg[i]   # [�1 xyz, �2 xyz, trunk xyz, knee_r xyz, knee_l xyz]
            if self.print_monitor:
                print(f"[episode {ep_ids[i]} | step {steps[i]}] env {env_id} | "
                      f"�1 y={a[1]:6.1f} | �2 y={a[4]:6.1f} | trunk y={a[7]:6.1f} | "
                      f"knee R y={a[10]:6.1f} | knee L y={a[13]:6.1f}")
            self._pending_log_rows[env_id] = [env_id, ep_ids[i], steps[i]] + a
        return

    def _monitor_rewards(self, rwd):
        if len(self._pending_log_rows) == 0:
            return
        terms = torch.stack([rwd[0], rwd[1], rwd[2], rwd[3], rwd[4]], dim=-1).cpu().tolist()   # [N, 5]
        for env_id, row in self._pending_log_rows.items():
            self._action_log_buffer.append(row + terms[env_id])
        self._pending_log_rows = {}

        if len(self._action_log_buffer) >= self._action_log_flush_every:
            self._flush_action_log()
        return

    def _flush_action_log(self):
        if len(self._action_log_buffer) == 0:
            return
        with open(self._action_log_path, "a", newline="") as f:
            csv.writer(f).writerows(self._action_log_buffer)
        self._action_log_buffer = []
        return

    def _update_torso_danger_color_backup(self):
        # TUNE: match this to your humanoid's actual default/neutral body color
        neutral_color = gymapi.Vec3(0.54, 0.72, 0.4)
        danger_color = gymapi.Vec3(1.0, 0.0, 0.0)

        safe_min_deg = -10.0
        safe_max_deg = 20.0
        pos_threshold_deg = 60.0  # forward-bend danger threshold
        neg_threshold_deg = -20.0  # backward-bend danger threshold

        abdomen_y_deg = torch.rad2deg(self._dof_pos[:, self._spine_dof_ids[1]])  # [num_envs]

        for env_id, env_ptr in enumerate(self.envs):
            val = abdomen_y_deg[env_id].item()

            if safe_min_deg <= val <= safe_max_deg:
                t = 0.0
            elif val > safe_max_deg:
                t = min(max((val - safe_max_deg) / (pos_threshold_deg - safe_max_deg), 0.0), 1.0)
            else:  # val < safe_min_deg
                t = min(max((safe_min_deg - val) / (safe_min_deg - neg_threshold_deg), 0.0), 1.0)

            r = neutral_color.x + (danger_color.x - neutral_color.x) * t
            g = neutral_color.y + (danger_color.y - neutral_color.y) * t
            b = neutral_color.z + (danger_color.z - neutral_color.z) * t
            color = gymapi.Vec3(r, g, b)

            humanoid_handle = self.humanoid_handles[env_id]
            self.gym.set_rigid_body_color(env_ptr, humanoid_handle, self._pelvis_body_id, gymapi.MESH_VISUAL, color)
            self.gym.set_rigid_body_color(env_ptr, humanoid_handle, self._torso_body_id, gymapi.MESH_VISUAL, color)
        return

    def _update_torso_danger_color(self):
        # TUNE: match this to your humanoid's actual default/neutral body color
        neutral = torch.tensor([0.54, 0.72, 0.4], device=self.device)
        danger = torch.tensor([1.0, 0.0, 0.0], device=self.device)

        safe_min_deg = -10.0
        safe_max_deg = 20.0
        pos_threshold_deg = 60.0   # forward-bend danger threshold
        neg_threshold_deg = -20.0  # backward-bend danger threshold

        # �_trunk y: root->neck line vs vertical, + = forward bend
        posture = compute_posture_angles(self._rigid_body_pos, self._rigid_body_rot,
                                         self._humanoid_root_states[:, 3:7], self._tar_rot,
                                         self._posture_body_ids)            # [N, 15] rad
        trunk_y_deg = torch.rad2deg(posture[:, 7])                         # [N]

        # 0 inside the safe band, ramps linearly to 1 at the danger thresholds
        t_fwd = (trunk_y_deg - safe_max_deg) / (pos_threshold_deg - safe_max_deg)
        t_back = (safe_min_deg - trunk_y_deg) / (safe_min_deg - neg_threshold_deg)
        t = torch.clamp(torch.maximum(t_fwd, t_back), 0.0, 1.0)            # [N]

        colors = (neutral + (danger - neutral) * t.unsqueeze(-1)).cpu().numpy()   # [N, 3]

        for env_id, env_ptr in enumerate(self.envs):
            color = gymapi.Vec3(*colors[env_id].tolist())
            humanoid_handle = self.humanoid_handles[env_id]
            self.gym.set_rigid_body_color(env_ptr, humanoid_handle, self._pelvis_body_id, gymapi.MESH_VISUAL, color)
            self.gym.set_rigid_body_color(env_ptr, humanoid_handle, self._torso_body_id, gymapi.MESH_VISUAL, color)
        return

#####################################################################
###=========================jit functions=========================###
#####################################################################

#todo:[hys|x] update the compute observation with the task progress
@torch.jit.script
def compute_location_observations3(root_states, tar_pos, prev_root_pos, dt, tar_progress,task_on_work):
    # type: (Tensor, Tensor,Tensor,float, Tensor,Tensor) -> Tensor
    root_pos = root_states[:,0:3]
    root_rot = root_states[:, 3:7]
    heading_rot = torch_utils.calc_heading_quat_inv(root_rot)

    local_tar_pos = tar_pos-root_pos
    local_tar_pos[..., -1] = tar_pos[..., -1]
    local_tar_pos3= quat_rotate(heading_rot,local_tar_pos)

    #local_tar_pos3=quat_rotate(heading_rot,tar_pos)
    local_tar_pos2 = local_tar_pos3[..., 0:2]
    target_height = tar_pos[...,2:3]

    #root velocity to target
    tar_dir = torch.nn.functional.normalize(local_tar_pos2,dim=-1)
    delta_root_pos = root_pos-prev_root_pos
    root_vel = delta_root_pos / dt
    tar_speed_2_root = torch.sum(tar_dir * root_vel[..., :2], dim=-1).unsqueeze(1)*tar_dir
    #task_on_work_2d=task_on_work.unsqueeze(1)
    tar_progress_2d=tar_progress.unsqueeze(1)

    #obs = torch.cat([local_tar_pos2, target_height,task_on_work_2d,tar_progress_2d], dim=-1)
    obs2 = torch.cat([local_tar_pos2, target_height, tar_speed_2_root, tar_progress_2d], dim=-1)
    return obs2

@torch.jit.script
def compute_ray_obstacle_observations(root_pos, root_rot,
                                       obstacle_pos, obstacle_rot, obstacle_half_extents,
                                       num_rays, max_dist, height_offsets):
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, int, float, Tensor) -> Tensor
    # root_pos:              [N, 3]
    # root_rot:              [N, 4]
    # obstacle_pos:          [N, K, 3]  world-frame box centers (per env, per obstacle slot)
    # obstacle_rot:          [N, K, 4]  world-frame box orientation
    # obstacle_half_extents: [N, K, 3]  per-env, per-slot half extents (padded slots -> tiny/parked box, naturally no-hit)
    # height_offsets:        [B]        z-offset from root per ray band, e.g. [ankle, 0.0, chest]
    # returns:               [N, B * num_rays]   (band-major: band0's 12 rays, then band1's 12, ...)

    N = root_pos.shape[0]
    K = obstacle_pos.shape[1]
    R = num_rays
    B = height_offsets.shape[0]

    eps = 1e-8

    # ---- 12 evenly spaced ray directions in the root's local frame, first ray = local +x (forward) ----
    angles = torch.arange(R, device=root_pos.device, dtype=root_pos.dtype) * (2.0 * math.pi / R)
    local_dirs = torch.stack([torch.cos(angles), torch.sin(angles), torch.zeros_like(angles)], dim=-1)  # [R, 3]

    # ---- rotate rays into world using heading only (yaw), so ray 0 = root's current facing (x,y) ----
    heading_rot = torch_utils.calc_heading_quat(root_rot)  # [N, 4]
    heading_rot_b = heading_rot.unsqueeze(1).expand(N, R, 4).reshape(N * R, 4)
    local_dirs_b = local_dirs.unsqueeze(0).expand(N, R, 3).reshape(N * R, 3)
    world_dirs = quat_rotate(heading_rot_b, local_dirs_b).reshape(N, R, 3)  # [N, R, 3]

    # ---- ray origins per height band ----
    offset_vec = torch.stack([torch.zeros_like(height_offsets),
                               torch.zeros_like(height_offsets),
                               height_offsets], dim=-1)  # [B, 3]
    origins = root_pos.unsqueeze(1) + offset_vec.unsqueeze(0)  # [N, B, 3]

    #reset center of obstacle pos (height)
    obstacle_pos = obstacle_pos.clone()
    obstacle_pos[...,2]=obstacle_pos[...,2]+obstacle_half_extents[...,2]

    # ---- broadcast to [N, B, R, K, 3/4] and flatten ----
    origins_k = origins.unsqueeze(2).unsqueeze(3).expand(N, B, R, K, 3)
    dirs_k = world_dirs.unsqueeze(1).unsqueeze(3).expand(N, B, R, K, 3)
    obs_pos_k = obstacle_pos.unsqueeze(1).unsqueeze(1).expand(N, B, R, K, 3)
    obs_rot_k = obstacle_rot.unsqueeze(1).unsqueeze(1).expand(N, B, R, K, 4)
    half_ext_k = obstacle_half_extents.unsqueeze(1).unsqueeze(1).expand(N, B, R, K, 3)

    Ntot = N * B * R * K
    rel = (origins_k - obs_pos_k).reshape(Ntot, 3)
    dirs_flat = dirs_k.reshape(Ntot, 3)
    rot_flat = obs_rot_k.reshape(Ntot, 4)
    half_ext_flat = half_ext_k.reshape(Ntot, 3)

    # ---- transform ray into each box's local frame ----
    local_rel = quat_rotate_inverse(rot_flat, rel)
    local_dir = quat_rotate_inverse(rot_flat, dirs_flat)

    # ---- slab test, axis by axis ----
    parallel = local_dir.abs() < eps
    safe_dir = torch.where(parallel, torch.ones_like(local_dir), local_dir)

    t1 = (-half_ext_flat - local_rel) / safe_dir
    t2 = (half_ext_flat - local_rel) / safe_dir
    tmin_axis = torch.minimum(t1, t2)
    tmax_axis = torch.maximum(t1, t2)

    inside = local_rel.abs() <= half_ext_flat
    big = 1e9
    tmin_axis = torch.where(parallel,
                             torch.where(inside, -big * torch.ones_like(tmin_axis), big * torch.ones_like(tmin_axis)),
                             tmin_axis)
    tmax_axis = torch.where(parallel,
                             torch.where(inside, big * torch.ones_like(tmax_axis), -big * torch.ones_like(tmax_axis)),
                             tmax_axis)

    tmin = torch.max(tmin_axis, dim=-1)[0]
    tmax = torch.min(tmax_axis, dim=-1)[0]

    hit = (tmax >= tmin) & (tmax >= 0.0)          # ray actually intersects this box
    t_hit = torch.where(tmin >= 0.0, tmin, tmax)  # first intersection at t >= 0
    t_hit = torch.clamp_min(t_hit, 0.0)

    # per-(ray,box) result before combining across boxes: only meaningful where hit==True
    t_hit = torch.where(hit, t_hit, torch.full_like(t_hit, float('inf')))
    t_hit = t_hit.reshape(N, B, R, K)

    # ---- nearest obstacle per ray across all K slots ----
    min_dist = torch.min(t_hit, dim=-1)[0]  # [N, B, R], inf if no obstacle in this env hit this ray

    no_hit = torch.isinf(min_dist)
    clamped = torch.clamp(min_dist, 0.0, max_dist)
    obs = torch.where(no_hit, torch.zeros_like(clamped), clamped)

    return obs.reshape(N, B * R)
@torch.jit.script
def compute_target_orientation_obs(root_rot, tar_quat):
    # type: (Tensor, Tensor) -> Tensor
    # root_rot: [N, 4]
    # tar_quat: [N, 4]
    # returns:  [N, 2]  target's forward direction, expressed in the agent's local heading frame
    heading_rot = torch_utils.calc_heading_quat_inv(root_rot)

    forward = torch.zeros_like(root_rot[..., 0:3])
    forward[..., 0] = 1.0

    tar_forward_world = quat_rotate(tar_quat, forward)
    local_tar_dir = quat_rotate(heading_rot, tar_forward_world)

    return local_tar_dir[..., 0:2]


@torch.jit.script
def compute_reach_reward_4(reach_body_pos, root_pos, prev_root_pos, root_rot,
                               tar_pos, tar_rot, tar_speed, dt, task_progress, task_on_work):

    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float, float, Tensor, Tensor) -> Tuple[Tensor,Tensor,Tensor,Tensor,Tensor,Tensor]

    task_finish_scale = 20.

    exp_root_speed= 1.2 #tar_speed, any speed larger than this baseline will result in reward of 1
    expected_dist_max= 0.5

    w_v = 0.2
    w_d = 0.4
    w_o = 0.2
    w_p = 0.2


    vel_err_scale=4.0
    reach_err_scale=15.0

    #[todo 1|done] calculate the horizontal distance from root to the target on xy plane
    root_pos_diff = tar_pos[..., 0:2] - root_pos[..., 0:2]  # diff on xy plane

    #[todo 2|done]calculate the root velocity reward
    #calculate the root velocity
    tar_dir = torch.nn.functional.normalize(root_pos_diff, dim=-1)
    delta_root_pos = root_pos - prev_root_pos
    root_vel = delta_root_pos / dt

    # if tar_dir and root vel in same direction tar_dir_speed >0
    tar_dir_speed = torch.sum(tar_dir * root_vel[..., :2], dim=-1)
    tar_vel_err = torch.clamp_min(exp_root_speed - tar_dir_speed, 0.)

    # calculate velocity reward
    vel_reward = torch.exp(-vel_err_scale * (tar_vel_err * tar_vel_err))
    speed_mask = tar_dir_speed < 0
    vel_reward[speed_mask] = 0.
    # vel_reward[task_on_work]=1.

    # [todo 3| calculate the facing dir rwd]
    root_heading_rot = torch_utils.calc_heading_quat(root_rot)
    root_forward = torch.zeros_like(root_pos)
    root_forward[..., 0] = 1.0
    root_forward = quat_rotate(root_heading_rot, root_forward)

    tar_heading_rot = torch_utils.calc_heading_quat(tar_rot)
    tar_forward = torch.zeros_like(root_pos)
    tar_forward[..., 0] = 1.0
    tar_forward = quat_rotate(tar_heading_rot, tar_forward)

    orient_align = torch.sum(root_forward[..., 0:2] * tar_forward[..., 0:2], dim=-1)  # cos(angle) in [-1, 1]
    orient_align = torch.clamp(orient_align, -1.0 + 1e-7, 1.0 - 1e-7)
    orient_angle = torch.acos(orient_align)
    #orient_rwd = torch.clamp_min(1.-orient_angle/math.pi, 0.0)
    orient_rwd = 1.0-torch.pow(orient_angle, 0.5)
    orient_rwd[speed_mask] = -1.
    orient_rwd= torch.clamp_min(orient_rwd, 0.)


    #orient_rwd = 0.5 * (orient_align + 1.0)  # remap to [0, 1]

    # [todo 4|done]calculate hand dist reward
    reach_body_pos_mid = torch.sum(reach_body_pos / reach_body_pos.shape[1], dim=1)
    midpoint_diff = tar_pos - reach_body_pos_mid
    midpoint_err = torch.sum(midpoint_diff * midpoint_diff, dim=-1)
    reach_body_rwd = torch.exp(-reach_err_scale * midpoint_err)
    task_progress=torch.clamp_max(task_progress,1.)
    reward =  w_v * vel_reward + w_d * reach_body_rwd + w_o * orient_rwd + w_p * task_progress

    succ=task_progress>=1.
    #reward = torch.where(succ, torch.ones_like(reward),reward)
    reward = torch.where(succ, torch.ones_like(reward) * task_finish_scale, reward)

    return reward, vel_reward, reach_body_rwd, orient_rwd,task_progress, task_on_work



###monitoring jit functions
@torch.jit.script
def _wrap_angle(a):
    # type: (Tensor) -> Tensor
    return torch.atan2(torch.sin(a), torch.cos(a))


@torch.jit.script
def _yaw_from_lateral_axis(q):
    # type: (Tensor) -> Tensor
    # yaw of a body from its local +y (left) axis; stays defined during deep forward bends
    lat = torch.zeros_like(q[..., 0:3])
    lat[..., 1] = 1.0
    lat_w = quat_rotate(q, lat)
    return torch.atan2(-lat_w[..., 0], lat_w[..., 1])


@torch.jit.script
def compute_posture_angles(body_pos, body_rot, root_rot, tar_rot, body_ids):
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor) -> Tensor
    # body_ids order: pelvis, torso, head, r_thigh, r_shin, r_foot, l_thigh, l_shin, l_foot
    # returns [N, 15] radians: [�1, �2, �_trunk, knee_r, knee_l] x [x, y, z]
    N = body_pos.shape[0]
    p = body_pos[:, body_ids]                     # [N, 9, 3]
    q = body_rot[:, body_ids]                     # [N, 9, 4]

    root, low_back, neck = p[:, 0], p[:, 1], p[:, 2]
    r_hip, r_knee, r_ankle = p[:, 3], p[:, 4], p[:, 5]
    l_hip, l_knee, l_ankle = p[:, 6], p[:, 7], p[:, 8]

    # all segments point "up" (distal -> proximal), so upright standing = 0 deg
    segs = torch.stack([low_back - root,          # 0 lumbar
                        neck - low_back,          # 1 thoracic
                        neck - root,              # 2 trunk
                        r_hip - r_knee,           # 3 right thigh
                        r_knee - r_ankle,         # 4 right shank
                        l_hip - l_knee,           # 5 left thigh
                        l_knee - l_ankle],        # 6 left shank
                       dim=1)                     # [N, 7, 3]
    S = segs.shape[1]

    # express in the pelvis heading frame (yaw removed, world vertical kept)
    heading_inv = torch_utils.calc_heading_quat_inv(root_rot)
    hq = heading_inv.unsqueeze(1).expand(N, S, 4).reshape(N * S, 4)
    segs_h = quat_rotate(hq, segs.reshape(N * S, 3)).reshape(N, S, 3)

    sag = torch.atan2(segs_h[..., 0], segs_h[..., 2])     # y: + = forward bend
    fro = torch.atan2(-segs_h[..., 1], segs_h[..., 2])    # x: + = lean to the right

    yaw = _yaw_from_lateral_axis(q.reshape(N * 9, 4)).reshape(N, 9)
    tar_yaw = _yaw_from_lateral_axis(tar_rot)

    theta1 = torch.stack([fro[:, 0], sag[:, 0],
                          _wrap_angle(yaw[:, 0] - tar_yaw)], dim=-1)
    theta2 = torch.stack([_wrap_angle(fro[:, 1] - fro[:, 0]),
                          _wrap_angle(sag[:, 1] - sag[:, 0]),
                          _wrap_angle(yaw[:, 1] - yaw[:, 0])], dim=-1)
    trunk = torch.stack([fro[:, 2], sag[:, 2],
                         _wrap_angle(yaw[:, 1] - tar_yaw)], dim=-1)
    knee_r = torch.stack([_wrap_angle(fro[:, 4] - fro[:, 3]),
                          _wrap_angle(sag[:, 4] - sag[:, 3]),
                          _wrap_angle(yaw[:, 4] - yaw[:, 3])], dim=-1)
    knee_l = torch.stack([_wrap_angle(fro[:, 6] - fro[:, 5]),
                          _wrap_angle(sag[:, 6] - sag[:, 5]),
                          _wrap_angle(yaw[:, 7] - yaw[:, 6])], dim=-1)

    return torch.cat([theta1, theta2, trunk, knee_r, knee_l], dim=-1)