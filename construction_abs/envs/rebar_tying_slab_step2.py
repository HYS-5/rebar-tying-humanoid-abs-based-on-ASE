import random
import math

import torch

import env.tasks.humanoid as humanoid
import env.tasks.humanoid_amp as humanoid_amp
import env.tasks.humanoid_amp_task as humanoid_amp_task
from utils import torch_utils

from isaacgym import gymapi
from isaacgym import gymtorch
from isaacgym.torch_utils import *

# new: needed for obstacle/rebar-grid asset loading (box half-extents / grid-node parsing only)
import xml.etree.ElementTree as ET
import os
import re

#from ase.poselib.poselib import quat_rotate


class rebar_tying_slab_step2(humanoid_amp_task.HumanoidAMPTask):
    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        self.debug= cfg['args'].test

        self._tar_speed = cfg["env"]["tarSpeed"]
        self._tar_dist_max = cfg["env"]["tarDistMax"]
        self._tar_height_min = cfg["env"]["tarHeightMin"]
        self._tar_height_max = cfg["env"]["tarHeightMax"]

        # --- obstacle parameters (must be set before super().__init__(), since _create_envs()
        #     is called inside it and needs these). Fixed-K-slot architecture: every env gets
        #     one actor per URDF in this list, and _reset_task() randomly picks which single
        #     slot is "active" (visible/collidable) per env; the rest are parked underground. ---
        # NOTE: update these paths to point at your slab obstacle URDF variants.

        self.obstacle_urdf_dirs = [
            "construction_abs/env_assets/Rebar_cage/rebar_cage_300_50_21_H250_V300.urdf",
            "construction_abs/env_assets/Rebar_cage/rebar_cage_300_75_21_H250_V300.urdf",
            # "construction_abs/env_assets/Rebar_cage/rebar_cage_300_100_21_H250_V300.urdf"
            ]

        self.num_obstacle = len(self.obstacle_urdf_dirs)
        self._obstacle_actor_ids = []

        # --- rebar-grid (slab mesh) parameters, must also be set before super().__init__().
        #     Same fixed-K-slot pattern as the obstacle: every env gets one actor per URDF in
        #     this list, _reset_task() picks a single active slot/type per env, and the rest
        #     are parked underground. Visual-only -- the URDF has no <collision> geometry, and
        #     we additionally set col_filter to a non-collidable group, so it never contacts
        #     the agent regardless. ---
        # NOTE: update these paths to point at your rebar-grid URDF variants.
        self.rebar_grid_urdf_dirs = [
            #"construction_abs/env_assets/Slab_rebar_grid/rebar_slab_grid_5x5_10M_300.urdf",
            #"construction_abs/env_assets/Slab_rebar_grid/rebar_slab_grid_7x7_15M_350.urdf",
            "construction_abs/env_assets/Slab_rebar_grid/rebar_grid_10x10_10M_500.urdf",
        ]
        self.num_rebar_grid = len(self.rebar_grid_urdf_dirs)
        self._rebar_grid_actor_ids = []

        # --- ray parameters (must also be set before super().__init__()) ---
        self._ray_num_rays_per_layer = 24
        self._ray_max_dist = 10.0
        self._ray_height_offsets = [-0.5, 0, 0.5]

        # --- target-orientation randomization range (deg), applied on top of the
        #     root->target heading direction ---



        super().__init__(cfg=cfg,
                         sim_params=sim_params,
                         physics_engine=physics_engine,
                         device_type=device_type,
                         device_id=device_id,
                         headless=headless)

        self._tar_change_steps = torch.zeros([self.num_envs], device=self.device, dtype=torch.int64)
        self._tar_pos = torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)
        self._tar_rot = torch.zeros([self.num_envs, 4], device=self.device, dtype=torch.float)

        self._tar_progress = torch.zeros([self.num_envs],device=self.device,dtype=torch.float)
        self.task_duration = 3.0 #second
        self.task_renew_buff = 0.15  # seconds of buffer after task_duration before advancing to next node

        self.task_reach_dist = 0.15
        self._task_on_work= torch.zeros((self.num_envs,),device=self.device, dtype=torch.bool)

        self._near_prob = 0.#0.5 #probability of generating task far or near
        self._back_prob = 0. #probability of generating task on the back for far tasks

        reach_body_name = cfg["env"]["reachBodyName"]

        #todo: [hys|o] defining the rbody part name from conf file and get the unique id from the simulator
        # in our case, it is "left_hand" "right_hand" as a list
        # we have update the self.__build_reach_body_id_tensor to meed the need
        self._reach_body_id = self._build_reach_body_id_tensor(self.envs[0], self.humanoid_handles[0], reach_body_name)

        self._tar_pos_stack = torch.zeros([self.num_envs,self._reach_body_id.__len__(),3],
                                          device=self.device, dtype=torch.float)

        #todo: the followings are new parameters [x]
        # add previous root pos
        self._prev_root_pos = torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)

        # Initialize ray tensors
        self._ray_height_offsets = torch.tensor(self._ray_height_offsets, device=self.device, dtype=torch.float)

        # Initialize obstacle tensors (fixed-K-slot, active-mask parking pattern)
        self._obstacle_center_pos = torch.zeros([self.num_envs, self.num_obstacle, 2], device=self.device,
                                                dtype=torch.float)
        self._obstacle_active_mask = torch.zeros([self.num_envs, self.num_obstacle], device=self.device,
                                                 dtype=torch.bool)
        self._obstacle_active_idx = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._obstacle_park_z = -50.0  # deep underground, out of reach of any ray/collision

        self.obstacle_quat = torch.zeros([self.num_envs, self.num_obstacle, 4], device=self.device, dtype=torch.float)
        self._build_obstacle_state_tensors()

        # Initialize rebar-grid tensors (fixed-K-slot, active-mask parking pattern -- same as
        # the obstacle). _reset_task() below selects which slot/type is active per env and
        # points it at the target; every other slot is parked at z = _rebar_grid_park_z.
        self._rebar_grid_center_pos = torch.zeros([self.num_envs, self.num_rebar_grid, 2], device=self.device,
                                                  dtype=torch.float)
        self._rebar_grid_active_mask = torch.zeros([self.num_envs, self.num_rebar_grid], device=self.device,
                                                   dtype=torch.bool)
        self._rebar_grid_active_idx = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._rebar_grid_park_z = -50.0  # deep underground, out of reach of any ray/collision

        self._rebar_grid_quat = torch.zeros([self.num_envs, self.num_rebar_grid, 4], device=self.device, dtype=torch.float)
        self._rebar_grid_quat[..., 3] = 1.0  # identity quaternion for every slot by default
        self._build_rebar_grid_state_tensor()

        # Which node of the active grid is the current target, and which cardinal direction
        # the current target heading points in. Tracked explicitly (rather than re-derived from
        # _tar_rot each time) so task-renewal in _reset_task(..., sys_reset_env=False) can pick
        # an adjacent node/heading relative to the one just finished.
        self._cur_node_col = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._cur_node_row = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._cur_heading_dir = torch.zeros([self.num_envs, 2], device=self.device, dtype=torch.float)
        self._cur_heading_dir[..., 1] = 1.0  # arbitrary default (+y) until the first _reset_task sets it

        #define if it is headless
        if (not self.headless):
            self._build_marker_state_tensors()

        return

    # ====================================super overrides=====================================
    def post_physics_step(self):
        super().post_physics_step()

        # update objects in the simulation env
        self._update_obstacle()
        self._update_rebar_grid()

        if (not self.headless):
            self._update_marker()
            to_update_ids = torch.cat([
                self._marker_actor_ids,
                self._obstacle_actor_ids,
                self._rebar_grid_actor_ids
            ])
        else:
            to_update_ids = torch.cat([
                self._obstacle_actor_ids,
                self._rebar_grid_actor_ids
            ])

        # single batched write for every non-humanoid actor -- splitting this across multiple
        # set_actor_root_state_tensor_indexed calls per frame is what causes flicker, since
        # each call's slice can race against the others writing into the same underlying tensor
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self._root_states),
            gymtorch.unwrap_tensor(to_update_ids), len(to_update_ids))

        return

    #todo: [hys|o] register the previous root pos in pre_physics_step
    def pre_physics_step(self, actions):
        super().pre_physics_step(actions)
        self._prev_root_pos[:] = self._humanoid_root_states[..., 0:3]
        return

    #todo: [hys| x] observation size to be set [x]
    def get_task_obs_size(self):
        obs_size = 0
        if (self._enable_task_obs):
            # task_obs (compute_location_observations3): local_tar_pos2 (2) + target_height (1)
            #                                             + tar_speed_2_root (2) + tar_progress_2d (1) = 6
            # tar_orient_obs (compute_target_orientation_obs): 2
            obs_size = 6 + 2
            obs_size += self._ray_num_rays_per_layer * len(self._ray_height_offsets)
        return obs_size

    def _create_envs(self, num_envs, spacing, num_per_row):
        if (not self.headless):
            self._marker_handles = []
            self._load_marker_asset()

        # for the rebar-grid mesh
        self._rebar_grid_handles = [None] * num_envs
        self.rebar_grid_number = self._load_rebar_grid_asset_urdf()

        # for obstacles
        self._obstacle_handles = [None] * num_envs
        self.obstacle_number = self._load_obstacle_asset_urdf()

        super()._create_envs(num_envs, spacing, num_per_row)
        return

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

    def _build_env(self, env_id, env_ptr, humanoid_asset):
        super()._build_env(env_id, env_ptr, humanoid_asset)

        if (not self.headless):
            self._build_marker(env_id, env_ptr)

        # rebar-grid actor is built before the obstacle so the obstacle's existing
        # "last N actors in the env" slicing in _build_obstacle_state_tensors stays valid
        self._build_slab_grid(env_id, env_ptr)

        # (1) add the obstacle actor(s) only -- no node/mesh extraction here
        self._build_obstacle(env_id, env_ptr)

        return

    
    # ====================================marker=====================================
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

    # ====================================Obstacle=====================================
    # (1) obstacle-only helpers: box collision extents from the URDF, actor creation, and
    #     state-tensor bookkeeping. There is no rebar-mesh/node parsing here -- this task
    #     only needs the obstacle to exist and be ray-detectable, unlike
    #     rebar_tying_height_step1_2 which also parses top-surface nodes for target placement.
    def _read_urdf_root(self, urdf_path):
        """Parses a URDF into an XML root element, first stripping <!-- ... --> comments.
        Some auto-generated URDFs (this project's obstacle/rebar-grid generator included) put
        a bare '--' inside a comment body -- e.g. '<!-- NO COLLISION GEOMETRY -- visual only,
        per request -->' -- which is invalid XML (a comment may not contain '--' except
        immediately before the closing '-->') and makes Python's strict expat-based parser
        raise "not well-formed (invalid token)". Comments carry no data this file needs, so
        stripping them first sidesteps the issue without touching the generator."""
        with open(urdf_path, "r") as f:
            text = f.read()
        text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
        return ET.fromstring(text)

    def _parse_urdf_box_half_extents(self, urdf_path):
        root = self._read_urdf_root(urdf_path)

        box = root.find(".//collision/geometry/box")
        if box is None:
            raise ValueError(f"No <collision><geometry><box> found in {urdf_path}")

        size_str = box.get("size")  # "thickness width height", space-separated
        sx, sy, sz = [float(v) for v in size_str.split()]

        half_extents = [sx / 2.0, sy / 2.0, sz / 2.0]
        return half_extents

    def _load_obstacle_asset_urdf(self):
        self._obstacle_assets = []
        urdf_paths = self.obstacle_urdf_dirs
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.disable_gravity = True

        half_extents_list = []  # one [3] entry per urdf/slot, in load order

        for urdf_path in urdf_paths:
            asset_root, asset_file = os.path.split(urdf_path)
            obstacle_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
            self._obstacle_assets.append(obstacle_asset)

            half_extents = self._parse_urdf_box_half_extents(urdf_path)
            half_extents_list.append(half_extents)

        # [K, 3] -> broadcast to [N, K, 3]
        half_extents_tensor = torch.tensor(half_extents_list, device=self.device, dtype=torch.float)  # [K,3]
        self._obstacle_half_extents = half_extents_tensor.unsqueeze(0).expand(self.num_envs, -1, -1)

        return len(urdf_paths)

    def _build_obstacle(self, env_id, env_ptr):
        col_group = env_id
        col_filter = 0  # 0 so it collides with the humanoid (unlike markers, which use col_filter=2 to be non-collidable)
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
            self._obstacle_actor_ids.append(idx)

        self._obstacle_handles[env_id] = env_obstacle_handles
        return

    def _build_obstacle_state_tensors(self):
        num_actors = self.get_num_actors_per_env()
        num_non_obstacle = num_actors - self.obstacle_number

        all_actor_states = self._root_states.view(self.num_envs, num_actors, self._root_states.shape[-1])
        self._obstacle_states = all_actor_states[..., num_non_obstacle:num_non_obstacle + self.obstacle_number, :]

        self._obstacle_pos = self._obstacle_states[..., 0:3]  # [num_env, num_obstacle, 3]
        self._obstacle_rot = self._obstacle_states[..., 3:7]  # [num_env, num_obstacle, 4]

        self._obstacle_actor_ids = torch.tensor(self._obstacle_actor_ids, device=self.device, dtype=torch.int32)
        return

    def _update_obstacle(self):
        # xy always tracks the (single) active slot's stored center; inactive slots' xy is
        # irrelevant since they're parked far below ground via z alone
        self._obstacle_pos[..., 0:2] = self._obstacle_center_pos# [N, K, 2]
        z_active = torch.zeros_like(self._obstacle_active_mask, dtype=torch.float)
        z_parked = torch.full_like(z_active, self._obstacle_park_z)
        #self._obstacle_pos[..., 2] = torch.where(self._obstacle_active_mask, z_active, z_parked)
        self._obstacle_pos[..., 2] = torch.ones_like(self._obstacle_pos[..., 2], dtype=torch.float)*(-10.)
        self._obstacle_rot[..., :] = self.obstacle_quat
        return

    # ====================================Rebar grid (slab mesh)=====================================
    # Visual-only two-way rebar grids (no <collision> geometry in any of the URDFs, and built
    # with a non-collidable col_filter besides). Fixed-K-slot: every env gets one actor per
    # URDF in self.rebar_grid_urdf_dirs; _reset_task() below picks a single active slot/type
    # per env and parks the rest at self._rebar_grid_park_z, exactly like the obstacle system.
    def _parse_urdf_grid_nodes(self, urdf_path):
        """Local-frame (x, y) of every bar intersection ("node") in one grid URDF, as a
        [num_Y_aligned_bars, num_X_aligned_bars, 2] nested list, relative to that URDF's own
        origin. Different URDFs in rebar_grid_urdf_dirs may have different bar counts/spacing,
        so this is parsed and kept per-type rather than assumed uniform."""
        root = self._read_urdf_root(urdf_path)

        tol = 1e-3
        x_bar_y_offsets = []  # bars running along world X -- fixed local y, one entry per bar
        y_bar_x_offsets = []  # bars running along world Y -- fixed local x, one entry per bar

        for visual in root.findall(".//visual"):
            geom = visual.find("geometry/cylinder")
            if geom is None:
                continue

            origin = visual.find("origin")
            xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()]
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]

            # rpy ~= (0, pi/2, 0): local Z (cylinder axis) rotates into world X -> bar runs along X
            is_x_bar = abs(rpy[0]) < tol and abs(rpy[1] - math.pi / 2.0) < tol and abs(rpy[2]) < tol
            # rpy ~= (pi/2, 0, 0): local Z rotates into world Y -> bar runs along Y
            is_y_bar = abs(rpy[0] - math.pi / 2.0) < tol and abs(rpy[1]) < tol and abs(rpy[2]) < tol

            if is_x_bar:
                x_bar_y_offsets.append(round(xyz[1], 4))
            elif is_y_bar:
                y_bar_x_offsets.append(round(xyz[0], 4))

        x_bar_y_offsets = sorted(set(x_bar_y_offsets))  # Y positions of the X-running bars
        y_bar_x_offsets = sorted(set(y_bar_x_offsets))  # X positions of the Y-running bars

        if len(x_bar_y_offsets) == 0 or len(y_bar_x_offsets) == 0:
            raise ValueError(f"Could not find both bar directions in {urdf_path} -- check generator convention")

        # node_local[i][j] = (x, y) of the intersection between the i-th Y-aligned bar
        # (at x = y_bar_x_offsets[i]) and the j-th X-aligned bar (at y = x_bar_y_offsets[j]).
        # shape: [num_Y_aligned_bars, num_X_aligned_bars, 2]
        node_local = [[[x, y] for y in x_bar_y_offsets] for x in y_bar_x_offsets]

        return node_local

    def _load_rebar_grid_asset_urdf_backup(self):
        self._rebar_grid_assets = []
        urdf_paths = self.rebar_grid_urdf_dirs
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.disable_gravity = True

        node_local_list = []  # one [num_Y_k, num_X_k, 2] tensor per grid type, in load order

        for urdf_path in urdf_paths:
            asset_root, asset_file = os.path.split(urdf_path)
            grid_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
            self._rebar_grid_assets.append(grid_asset)

            node_local = self._parse_urdf_grid_nodes(urdf_path)
            node_local_list.append(torch.tensor(node_local, device=self.device, dtype=torch.float))

        # list of [num_Y_k, num_X_k, 2] tensors, indexed by grid type/slot -- kept as a list
        # rather than stacked into one tensor since different types can have different shapes
        self._rebar_grid_node_local = node_local_list

        return len(urdf_paths)

    def _load_rebar_grid_asset_urdf(self):
        self._rebar_grid_assets = []
        urdf_paths = self.rebar_grid_urdf_dirs
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.disable_gravity = True

        node_local_list = []  # one [num_Y_k, num_X_k, 2] tensor per grid type, in load order
        max_radius_list = []  # farthest any node sits from that type's local origin -- used to
                               # keep the grid's whole footprint (not just its origin) clear of the agent

        for urdf_path in urdf_paths:
            asset_root, asset_file = os.path.split(urdf_path)
            grid_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
            self._rebar_grid_assets.append(grid_asset)

            node_local = self._parse_urdf_grid_nodes(urdf_path)
            node_local_tensor = torch.tensor(node_local, device=self.device, dtype=torch.float)
            node_local_list.append(node_local_tensor)
            max_radius_list.append(torch.max(torch.norm(node_local_tensor, dim=-1)).item())

        # list of [num_Y_k, num_X_k, 2] tensors, indexed by grid type/slot -- kept as a list
        # rather than stacked into one tensor since different types can have different shapes
        self._rebar_grid_node_local = node_local_list
        self._rebar_grid_max_radius = torch.tensor(max_radius_list, device=self.device, dtype=torch.float)  # [K]

        return len(urdf_paths)


    def _build_slab_grid(self, env_id, env_ptr):
        col_group = env_id
        col_filter = 2  # non-collidable -- same convention as the marker, never touches the agent
        segmentation_id = 0

        env_grid_handles = []

        for slot_id, grid_asset in enumerate(self._rebar_grid_assets):
            default_pose = gymapi.Transform()
            default_pose.p = gymapi.Vec3(10., 10., 10.)  # parked until _update_rebar_grid positions it

            grid_handle = self.gym.create_actor(env_ptr, grid_asset, default_pose,
                                                f"rebar_grid_{env_id}_{slot_id}", col_group, col_filter, segmentation_id)

            idx = self.gym.get_actor_index(env_ptr, grid_handle, gymapi.DOMAIN_SIM)
            self._rebar_grid_actor_ids.append(idx)
            env_grid_handles.append(grid_handle)

        self._rebar_grid_handles[env_id] = env_grid_handles
        return

    def _build_rebar_grid_state_tensor(self):
        num_actors = self.get_num_actors_per_env()
        num_non_obstacle = num_actors - self.obstacle_number
        num_non_grid = num_non_obstacle - self.rebar_grid_number  # grid slots sit right before the obstacle slots

        all_actor_states = self._root_states.view(self.num_envs, num_actors, self._root_states.shape[-1])
        self._rebar_grid_states = all_actor_states[..., num_non_grid:num_non_grid + self.rebar_grid_number, :]

        self._rebar_grid_pos = self._rebar_grid_states[..., 0:3]  # [num_env, rebar_grid_number, 3]
        self._rebar_grid_rot = self._rebar_grid_states[..., 3:7]  # [num_env, rebar_grid_number, 4]

        self._rebar_grid_actor_ids = torch.tensor(self._rebar_grid_actor_ids, device=self.device, dtype=torch.int32)
        return

    def _update_rebar_grid(self):
        # xy always tracks each slot's stored center; inactive slots' xy is irrelevant since
        # they're parked far below ground via z alone -- same pattern as _update_obstacle
        self._rebar_grid_pos[..., 0:2] = self._rebar_grid_center_pos  # [N, K, 2]
        z_active = torch.zeros_like(self._rebar_grid_active_mask, dtype=torch.float)
        z_parked = torch.full_like(z_active, self._rebar_grid_park_z)
        self._rebar_grid_pos[..., 2] = torch.where(self._rebar_grid_active_mask, z_active, z_parked)
        self._rebar_grid_rot[..., :] = self._rebar_grid_quat
        return

    # ====================================Task=====================================
    # 1. reset task
    #hys
    # this function is called in the pre_physics_steps:
    # - when a new environment is generated at the very begining of the training
    # - if the task in the environment is finished and the
    # - reset task is run after reseting the  actor, env tensors, sim tensors, obs of the agent body
    # ===============================
    def _reset_task_backup(self, env_ids, sys_reset_env=True):
        #todo: conditions to generate task near or far.
        n = len(env_ids)
        if n == 0:
            # nothing to do -- and several ops below (e.g. argmax on the heading-selection
            # tensor) raise on a fully empty batch rather than being a harmless no-op
            return

        if self.debug:
            print(f"number of envs: {n}")
            if torch.any(env_ids == 0):
                print(f"============reset env 0============")

        yaw_axis = torch.zeros([n, 3], device=self.device)
        yaw_axis[..., 2] = 1.0

        if sys_reset_env:
            # =========================================================================
            # Full env reset: reposition the rebar grid, pick a fresh random node on it
            # as the target, and pick a random grid-aligned heading (constrained so it
            # doesn't point opposite to the agent's current facing).
            # =========================================================================
            long_dist_min = 1.
            long_dist_max = 10.0#10.0
            short_dist_min= 0.3
            short_dist_max = 1.

            # ---- 1. place the rebar grid itself (same near/far task-zone distance/direction
            #      logic that used to place the target directly) ----
            root_pos = self._humanoid_root_states[env_ids,0:3]
            near_task_mask = (torch.rand([n], dtype=torch.float,device=self.device)<self._near_prob)
            back_task_indice = torch.rand([n], dtype=torch.float,device=self.device)
            task_direction = torch.where(back_task_indice<self._back_prob,-1,1)

            near_rand_dist_ratio = torch.rand([n], dtype=torch.float,device=self.device)
            long_rand_dist_ratio= torch.randn([n], dtype=torch.float,device=self.device) * 0.15 + 0.5
            long_rand_dist_ratio = torch.clamp(long_rand_dist_ratio, 0.0, 1.0)
            rand_distance = torch.where(near_task_mask,
                                        task_direction * near_rand_dist_ratio * (short_dist_max-short_dist_min)+short_dist_min, #true: near
                                        task_direction* (long_rand_dist_ratio * (long_dist_max - long_dist_min) + long_dist_min) #false far
                                        )

            #rand_sin = (torch.rand([n],device=self.device) *2. -1.)*0.7
            rand_sin = (torch.rand([n],device=self.device) *2. -1.)
            rand_cos = torch.sqrt(1-rand_sin*rand_sin)

            grid_xy = torch.stack([
                rand_distance * rand_cos + root_pos[..., 0],
                rand_distance * rand_sin + root_pos[..., 1]
            ], dim=-1)  # [n, 2]

            # grid orientation: fixed identity -- the grid stays axis-aligned, no random rotation
            grid_quat = torch.zeros([n, 4], device=self.device)
            grid_quat[..., 3] = 1.0



            # ---- 2. pick which rebar-grid type/slot is active for these envs, park the rest ----
            grid_active_idx = torch.randint(0, self.num_rebar_grid, [n], device=self.device)  # [n]

            self._rebar_grid_active_mask[env_ids] = False
            self._rebar_grid_active_mask[env_ids, grid_active_idx] = True
            self._rebar_grid_active_idx[env_ids] = grid_active_idx

            self._rebar_grid_center_pos[env_ids, grid_active_idx] = grid_xy
            self._rebar_grid_quat[env_ids, grid_active_idx] = grid_quat

            # ---- 3. pick a random node from the active grid's own node matrix. Done per-type
            #      since each grid variant can have a different node count/shape. Column/row
            #      indices are kept (not just the flattened xy) since task renewal below needs
            #      them to find grid-adjacent nodes. ----
            selected_col = torch.zeros([n], device=self.device, dtype=torch.long)
            selected_row = torch.zeros([n], device=self.device, dtype=torch.long)
            local_node_xy = torch.zeros([n, 2], device=self.device)
            for k in range(self.num_rebar_grid):
                type_mask = (grid_active_idx == k)
                if not torch.any(type_mask):
                    continue
                local_indices = type_mask.nonzero(as_tuple=False).flatten()
                node_local_k = self._rebar_grid_node_local[k]  # [num_cols_k, num_rows_k, 2]
                num_cols_k, num_rows_k = node_local_k.shape[0], node_local_k.shape[1]
                n_k = local_indices.shape[0]
                picked_col = torch.randint(0, num_cols_k, [n_k], device=self.device)
                picked_row = torch.randint(0, num_rows_k, [n_k], device=self.device)
                selected_col[local_indices] = picked_col
                selected_row[local_indices] = picked_row
                local_node_xy[local_indices] = node_local_k[picked_col, picked_row]

            self._cur_node_col[env_ids] = selected_col
            self._cur_node_row[env_ids] = selected_row

            # ---- 4. the picked node is the task target ----
            self._tar_pos[env_ids, 0:2] = grid_xy + local_node_xy
            self._tar_pos[env_ids, 2] = torch.rand([n], device=self.device) * (self._tar_height_max - self._tar_height_min) + self._tar_height_min

            # ---- 5. target heading: constrained to the 4 grid-aligned cardinal directions
            #      (+/-x, +/-y), and must not point opposite to the agent's current facing:
            #      heading_dir . root_forward_xy >= 0 ----
            root_heading_rot = torch_utils.calc_heading_quat(self._humanoid_root_states[env_ids, 3:7])
            root_forward = torch.zeros([n, 3], device=self.device)
            root_forward[..., 0] = 1.0
            root_forward_xy = quat_rotate(root_heading_rot, root_forward)[..., 0:2]

            cardinal_dirs = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]], device=self.device)  # [4,2]
            dots = torch.einsum('cd,nd->nc', cardinal_dirs, root_forward_xy)  # [n,4]
            valid_mask = dots >= 0.

            # uniform pick among the valid candidates: mask invalid entries to a losing score,
            # then take the argmax of iid uniform draws -- ties among valid entries are equally likely
            rand_scores = torch.rand([n, 4], device=self.device)
            rand_scores = torch.where(valid_mask, rand_scores, torch.full_like(rand_scores, -1.0))
            chosen_idx = torch.argmax(rand_scores, dim=-1)  # [n]
            chosen_dir = cardinal_dirs[chosen_idx]  # [n, 2]

            self._cur_heading_dir[env_ids] = chosen_dir
            tar_yaw = torch.atan2(chosen_dir[..., 1], chosen_dir[..., 0])
            self._tar_rot[env_ids] = quat_from_angle_axis(tar_yaw, yaw_axis)

            # (1) fixed-K-slot obstacle placement: pick one random obstacle type/slot to be active
            #     per env, park the rest, and pin the active one under the target with the target's
            #     orientation (unchanged from before -- still keyed off the final target position)
            active_idx = torch.randint(0, self.num_obstacle, [n], device=self.device)  # [n]

            self._obstacle_active_mask[env_ids] = False
            self._obstacle_active_mask[env_ids, active_idx] = True
            self._obstacle_active_idx[env_ids] = active_idx

            self._obstacle_center_pos[env_ids, active_idx] = self._tar_pos[env_ids, 0:2] + task_direction.unsqueeze(
                -1) *15.0
            self.obstacle_quat[env_ids, active_idx] = self._tar_rot[env_ids]

        else:
            # =========================================================================
            # Task renewal (grid stays put, no obstacle repositioning): move to a node
            # "in front of" (or level with) the one just finished, at most 1 node's gap
            # away, with a heading that's either unchanged or a permitted turn -- never
            # opposite to the direction just walked. See candidate_offsets below.
            # =========================================================================

            # (forward_offset, perp_offset) pairs, expressed relative to whatever the current
            # heading's forward/perpendicular axes are -- e.g. for heading +y (forward=row axis,
            # perp=col axis) these correspond exactly to the [x-1,y] / [x-2,y] / [x-1,y+1] /
            # [x+1,y] / [x+2,y] / [x+1,y+1] / [x,y+1] / [x,y+2] candidates.
            candidate_offsets = [(0, -1), (0, -2), (1, -1), (0, 1), (0, 2), (1, 1), (1, 0), (2, 0)]

            for e_id_t in env_ids:
                e_id = int(e_id_t)
                k = int(self._rebar_grid_active_idx[e_id])
                node_local_k = self._rebar_grid_node_local[k]  # [num_cols_k, num_rows_k, 2]
                num_cols_k, num_rows_k = node_local_k.shape[0], node_local_k.shape[1]

                cur_col = int(self._cur_node_col[e_id])
                cur_row = int(self._cur_node_row[e_id])

                heading_dx = float(self._cur_heading_dir[e_id, 0])
                heading_dy = float(self._cur_heading_dir[e_id, 1])

                # forward axis is whichever axis the current heading points along
                if abs(heading_dx) > 0.5:
                    forward_axis = 'col'
                    forward_sign = 1 if heading_dx > 0 else -1
                    perp_axis = 'row'
                else:
                    forward_axis = 'row'
                    forward_sign = 1 if heading_dy > 0 else -1
                    perp_axis = 'col'

                valid_candidates = []  # (new_col, new_row, perp_offset)
                for (f, p) in candidate_offsets:
                    if forward_axis == 'col':
                        new_col = cur_col + forward_sign * f
                        new_row = cur_row + p
                    else:
                        new_row = cur_row + forward_sign * f
                        new_col = cur_col + p
                    if 0 <= new_col < num_cols_k and 0 <= new_row < num_rows_k:
                        valid_candidates.append((new_col, new_row, p))

                if len(valid_candidates) == 0:
                    # edge/corner fallback: every "in front" candidate falls off the grid --
                    # re-pick anywhere on the same grid and keep the current heading
                    new_col = int(torch.randint(0, num_cols_k, (1,), device=self.device))
                    new_row = int(torch.randint(0, num_rows_k, (1,), device=self.device))
                    chosen_heading = (heading_dx, heading_dy)
                else:
                    new_col, new_row, p = valid_candidates[np.random.randint(len(valid_candidates))]

                    # "same as previous" is always an option; a perpendicular turn is only
                    # allowed toward the side actually walked (dot(perp_dir, move_vector) >= 0),
                    # and both perpendicular sides are allowed when there was no sideways move
                    heading_options = [(heading_dx, heading_dy)]
                    if perp_axis == 'row':
                        if p >= 0:
                            heading_options.append((0.0, 1.0))
                        if p <= 0:
                            heading_options.append((0.0, -1.0))
                    else:
                        if p >= 0:
                            heading_options.append((1.0, 0.0))
                        if p <= 0:
                            heading_options.append((-1.0, 0.0))

                    chosen_heading = heading_options[np.random.randint(len(heading_options))]

                self._cur_node_col[e_id] = new_col
                self._cur_node_row[e_id] = new_row
                self._cur_heading_dir[e_id, 0] = chosen_heading[0]
                self._cur_heading_dir[e_id, 1] = chosen_heading[1]

                tar_yaw = math.atan2(chosen_heading[1], chosen_heading[0])
                single_yaw_axis = torch.tensor([[0., 0., 1.]], device=self.device)
                self._tar_rot[e_id] = quat_from_angle_axis(torch.tensor([tar_yaw], device=self.device), single_yaw_axis)[0]

                local_xy = node_local_k[new_col, new_row]
                grid_xy_e = self._rebar_grid_center_pos[e_id, k]
                self._tar_pos[e_id, 0:2] = grid_xy_e + local_xy
                self._tar_pos[e_id, 2] = torch.rand([], device=self.device) * (self._tar_height_max - self._tar_height_min) + self._tar_height_min

        change_tar_pos_lst = []
        for i in range(self._tar_pos_stack.shape[1]):
            change_tar_pos_lst.append(self._tar_pos[env_ids])
        self._tar_pos_stack[env_ids]=torch.stack(change_tar_pos_lst,dim=1)

        #reset task progress
        self._tar_progress[env_ids] = torch.zeros([n], dtype=torch.float,device=self.device)

        return

    def _reset_task(self, env_ids, sys_reset_env=True):
        #todo: conditions to generate task near or far.
        n = len(env_ids)
        if n == 0:
            # nothing to do -- and several ops below (e.g. argmax on the heading-selection
            # tensor) raise on a fully empty batch rather than being a harmless no-op
            return

        if self.debug:
            print(f"number of envs: {n}")
            if torch.any(env_ids == 0):
                print(f"============reset env 0============")

        yaw_axis = torch.zeros([n, 3], device=self.device)
        yaw_axis[..., 2] = 1.0

        if sys_reset_env:
            # =========================================================================
            # Full env reset: reposition the rebar grid, pick the node CLOSEST to the
            # agent's current position as the first target, and pick a random
            # grid-aligned heading (constrained so it doesn't point opposite to the
            # agent's current facing).
            # =========================================================================
            long_dist_min = 1.
            long_dist_max = 10.0#10.0
            short_dist_min= 0.3
            short_dist_max = 1.

            # ---- 1. pick which rebar-grid type/slot is active FIRST -- its footprint size
            #      determines how far its own origin must sit from the agent so that no node
            #      (not just the origin) ends up on top of the agent ----
            grid_active_idx = torch.randint(0, self.num_rebar_grid, [n], device=self.device)  # [n]
            grid_radius = self._rebar_grid_max_radius[grid_active_idx]  # [n], per-env footprint radius

            # worst-case guarantee: since the grid is axis-aligned with no random rotation, a
            # node can be up to grid_radius closer to the agent than the grid's own local origin
            # (if that node happens to fall on the near side). Requiring the origin to be at
            # least grid_radius + margin away bounds every node's distance from the agent,
            # regardless of which way the grid happens to face relative to the placement direction.
            worker_clearance = 0.4  # meters -- safety buffer around the agent's footprint, tune as needed
            min_required_dist = grid_radius + worker_clearance  # [n]

            # ---- 2. place the rebar grid itself (same near/far task-zone distance/direction
            #      logic as before, but with per-env minimums widened to respect min_required_dist) ----
            root_pos = self._humanoid_root_states[env_ids,0:3]
            near_task_mask = (torch.rand([n], dtype=torch.float,device=self.device)<self._near_prob)
            back_task_indice = torch.rand([n], dtype=torch.float,device=self.device)
            task_direction = torch.where(back_task_indice<self._back_prob,-1,1)

            short_min_eff = torch.maximum(torch.full([n], short_dist_min, device=self.device), min_required_dist)
            short_max_eff = torch.maximum(torch.full([n], short_dist_max, device=self.device), short_min_eff + 1e-3)
            long_min_eff = torch.maximum(torch.full([n], long_dist_min, device=self.device), min_required_dist)
            long_max_eff = torch.maximum(torch.full([n], long_dist_max, device=self.device), long_min_eff + 1e-3)

            near_rand_dist_ratio = torch.rand([n], dtype=torch.float,device=self.device)
            long_rand_dist_ratio= torch.randn([n], dtype=torch.float,device=self.device) * 0.15 + 0.5
            long_rand_dist_ratio = torch.clamp(long_rand_dist_ratio, 0.0, 1.0)
            rand_distance = torch.where(near_task_mask,
                                        task_direction * (near_rand_dist_ratio * (short_max_eff-short_min_eff)+short_min_eff), #true: near
                                        task_direction* (long_rand_dist_ratio * (long_max_eff - long_min_eff) + long_min_eff) #false far
                                        )

            #rand_sin = (torch.rand([n],device=self.device) *2. -1.)*0.7
            rand_sin = (torch.rand([n],device=self.device) *2. -1.)
            rand_cos = torch.sqrt(1-rand_sin*rand_sin)

            grid_xy = torch.stack([
                rand_distance * rand_cos + root_pos[..., 0],
                rand_distance * rand_sin + root_pos[..., 1]
            ], dim=-1)  # [n, 2]

            # grid orientation: fixed identity -- the grid stays axis-aligned, no random rotation
            grid_quat = torch.zeros([n, 4], device=self.device)
            grid_quat[..., 3] = 1.0

            # ---- 3. register the already-chosen grid type/slot, park the rest ----
            self._rebar_grid_active_mask[env_ids] = False
            self._rebar_grid_active_mask[env_ids, grid_active_idx] = True
            self._rebar_grid_active_idx[env_ids] = grid_active_idx

            self._rebar_grid_center_pos[env_ids, grid_active_idx] = grid_xy
            self._rebar_grid_quat[env_ids, grid_active_idx] = grid_quat

            # ---- 4. pick the CLOSEST node on the active grid to the agent's current position
            #      (for the initial system reset -- task renewal picks adjacent nodes instead,
            #      via its own logic in the sys_reset_env=False branch below). Done per-type
            #      since each grid variant can have a different node count/shape. Column/row
            #      indices are kept (not just the flattened xy) since task renewal below needs
            #      them to find grid-adjacent nodes. ----
            selected_col = torch.zeros([n], device=self.device, dtype=torch.long)
            selected_row = torch.zeros([n], device=self.device, dtype=torch.long)
            local_node_xy = torch.zeros([n, 2], device=self.device)
            for k in range(self.num_rebar_grid):
                type_mask = (grid_active_idx == k)
                if not torch.any(type_mask):
                    continue
                local_indices = type_mask.nonzero(as_tuple=False).flatten()
                node_local_k = self._rebar_grid_node_local[k]  # [num_cols_k, num_rows_k, 2]
                num_cols_k, num_rows_k = node_local_k.shape[0], node_local_k.shape[1]
                n_k = local_indices.shape[0]

                # world position of every node on this grid type, for just these envs:
                # [n_k, num_cols_k, num_rows_k, 2] = grid origin (per env) + node local offset (shared)
                node_world_k = grid_xy[local_indices].unsqueeze(1).unsqueeze(1) + node_local_k.unsqueeze(0)

                agent_xy_k = root_pos[local_indices, 0:2]  # [n_k, 2]
                dist_sq = torch.sum(
                    (node_world_k - agent_xy_k.unsqueeze(1).unsqueeze(1)) ** 2, dim=-1
                )  # [n_k, num_cols_k, num_rows_k]

                flat_idx = torch.argmin(dist_sq.reshape(n_k, -1), dim=-1)  # [n_k]
                picked_col = flat_idx // num_rows_k
                picked_row = flat_idx % num_rows_k

                selected_col[local_indices] = picked_col
                selected_row[local_indices] = picked_row
                local_node_xy[local_indices] = node_local_k[picked_col, picked_row]

            self._cur_node_col[env_ids] = selected_col
            self._cur_node_row[env_ids] = selected_row

            # ---- 5. the picked node is the task target ----
            self._tar_pos[env_ids, 0:2] = grid_xy + local_node_xy
            #self._tar_pos[env_ids, 2] = torch.rand([n], device=self.device) * (self._tar_height_max - self._tar_height_min) + self._tar_height_min
            self._tar_pos[env_ids, 2] = torch.ones([n], device=self.device)*0.1

            # ---- 6. target heading: constrained to the 4 grid-aligned cardinal directions
            #      (+/-x, +/-y), and must not point opposite to the agent's current facing:
            #      heading_dir . root_forward_xy >= 0 ----
            root_heading_rot = torch_utils.calc_heading_quat(self._humanoid_root_states[env_ids, 3:7])
            root_forward = torch.zeros([n, 3], device=self.device)
            root_forward[..., 0] = 1.0
            root_forward_xy = quat_rotate(root_heading_rot, root_forward)[..., 0:2]

            cardinal_dirs = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]], device=self.device)  # [4,2]
            dots = torch.einsum('cd,nd->nc', cardinal_dirs, root_forward_xy)  # [n,4]
            valid_mask = dots >= 0.

            # uniform pick among the valid candidates: mask invalid entries to a losing score,
            # then take the argmax of iid uniform draws -- ties among valid entries are equally likely
            rand_scores = torch.rand([n, 4], device=self.device)
            rand_scores = torch.where(valid_mask, rand_scores, torch.full_like(rand_scores, -1.0))
            chosen_idx = torch.argmax(rand_scores, dim=-1)  # [n]
            chosen_dir = cardinal_dirs[chosen_idx]  # [n, 2]

            self._cur_heading_dir[env_ids] = chosen_dir
            tar_yaw = torch.atan2(chosen_dir[..., 1], chosen_dir[..., 0])
            self._tar_rot[env_ids] = quat_from_angle_axis(tar_yaw, yaw_axis)

            # (1) fixed-K-slot obstacle placement: pick one random obstacle type/slot to be active
            #     per env, park the rest, and pin the active one under the target with the target's
            #     orientation (unchanged from before -- still keyed off the final target position)
            active_idx = torch.randint(0, self.num_obstacle, [n], device=self.device)  # [n]

            self._obstacle_active_mask[env_ids] = False
            self._obstacle_active_mask[env_ids, active_idx] = True
            self._obstacle_active_idx[env_ids] = active_idx

            self._obstacle_center_pos[env_ids, active_idx] = self._tar_pos[env_ids, 0:2] + task_direction.unsqueeze(
                -1) *15.0
            self.obstacle_quat[env_ids, active_idx] = self._tar_rot[env_ids]

        else:
            # =========================================================================
            # Task renewal (grid stays put, no obstacle repositioning): move to a node
            # "in front of" (or level with) the one just finished, at most 1 node's gap
            # away, with a heading that's either unchanged or a permitted turn -- never
            # opposite to the direction just walked. See candidate_offsets below.
            # =========================================================================

            # (forward_offset, perp_offset) pairs, expressed relative to whatever the current
            # heading's forward/perpendicular axes are -- e.g. for heading +y (forward=row axis,
            # perp=col axis) these correspond exactly to the [x-1,y] / [x-2,y] / [x-1,y+1] /
            # [x+1,y] / [x+2,y] / [x+1,y+1] / [x,y+1] / [x,y+2] candidates.
            candidate_offsets = [(0, -1), (0, -2), (1, -1), (0, 1), (0, 2), (1, 1), (1, 0), (2, 0)]

            for e_id_t in env_ids:
                e_id = int(e_id_t)
                k = int(self._rebar_grid_active_idx[e_id])
                node_local_k = self._rebar_grid_node_local[k]  # [num_cols_k, num_rows_k, 2]
                num_cols_k, num_rows_k = node_local_k.shape[0], node_local_k.shape[1]

                cur_col = int(self._cur_node_col[e_id])
                cur_row = int(self._cur_node_row[e_id])

                heading_dx = float(self._cur_heading_dir[e_id, 0])
                heading_dy = float(self._cur_heading_dir[e_id, 1])

                # forward axis is whichever axis the current heading points along
                if abs(heading_dx) > 0.5:
                    forward_axis = 'col'
                    forward_sign = 1 if heading_dx > 0 else -1
                    perp_axis = 'row'
                else:
                    forward_axis = 'row'
                    forward_sign = 1 if heading_dy > 0 else -1
                    perp_axis = 'col'

                valid_candidates = []  # (new_col, new_row, perp_offset)
                for (f, p) in candidate_offsets:
                    if forward_axis == 'col':
                        new_col = cur_col + forward_sign * f
                        new_row = cur_row + p
                    else:
                        new_row = cur_row + forward_sign * f
                        new_col = cur_col + p
                    if 0 <= new_col < num_cols_k and 0 <= new_row < num_rows_k:
                        valid_candidates.append((new_col, new_row, p))

                if len(valid_candidates) == 0:
                    # edge/corner fallback: every "in front" candidate falls off the grid --
                    # re-pick anywhere on the same grid and keep the current heading
                    new_col = int(torch.randint(0, num_cols_k, (1,), device=self.device))
                    new_row = int(torch.randint(0, num_rows_k, (1,), device=self.device))
                    chosen_heading = (heading_dx, heading_dy)
                else:
                    new_col, new_row, p = valid_candidates[np.random.randint(len(valid_candidates))]

                    # "same as previous" is always an option; a perpendicular turn is only
                    # allowed toward the side actually walked (dot(perp_dir, move_vector) >= 0),
                    # and both perpendicular sides are allowed when there was no sideways move
                    heading_options = [(heading_dx, heading_dy)]
                    if perp_axis == 'row':
                        if p >= 0:
                            heading_options.append((0.0, 1.0))
                        if p <= 0:
                            heading_options.append((0.0, -1.0))
                    else:
                        if p >= 0:
                            heading_options.append((1.0, 0.0))
                        if p <= 0:
                            heading_options.append((-1.0, 0.0))

                    chosen_heading = heading_options[np.random.randint(len(heading_options))]

                self._cur_node_col[e_id] = new_col
                self._cur_node_row[e_id] = new_row
                self._cur_heading_dir[e_id, 0] = chosen_heading[0]
                self._cur_heading_dir[e_id, 1] = chosen_heading[1]

                tar_yaw = math.atan2(chosen_heading[1], chosen_heading[0])
                single_yaw_axis = torch.tensor([[0., 0., 1.]], device=self.device)
                self._tar_rot[e_id] = quat_from_angle_axis(torch.tensor([tar_yaw], device=self.device), single_yaw_axis)[0]

                local_xy = node_local_k[new_col, new_row]
                grid_xy_e = self._rebar_grid_center_pos[e_id, k]
                self._tar_pos[e_id, 0:2] = grid_xy_e + local_xy
                #self._tar_pos[e_id, 2] = torch.rand([], device=self.device) * (self._tar_height_max - self._tar_height_min) + self._tar_height_min
                self._tar_pos[e_id, 2] = 0.1

        change_tar_pos_lst = []
        for i in range(self._tar_pos_stack.shape[1]):
            change_tar_pos_lst.append(self._tar_pos[env_ids])
        self._tar_pos_stack[env_ids]=torch.stack(change_tar_pos_lst,dim=1)

        #reset task progress
        self._tar_progress[env_ids] = torch.zeros([n], dtype=torch.float,device=self.device)

        return

    def _update_task_backup(self):
        self._tar_progress= torch.where(self._task_on_work,
                                        torch.clamp(self._tar_progress+self.dt,max=(self.task_duration+0.001)),
                                        self._tar_progress
                                        )
        if (not self.headless):
            for env_id, env_ptr in enumerate(self.envs):
                marker_handle = self._marker_handles[env_id]
                if (self._tar_progress[env_id] >= self.task_duration):
                    self.gym.set_rigid_body_color(env_ptr, marker_handle, 0, gymapi.MESH_VISUAL, gymapi.Vec3(0.0, 0.5, 0.0))
                else:
                    self.gym.set_rigid_body_color(env_ptr, marker_handle, 0, gymapi.MESH_VISUAL, gymapi.Vec3(0.8, 0.0, 0.0))

        # once a node's task duration is reached, advance to the next adjacent node in place
        # (grid stays put, obstacle stays put) rather than waiting for a full env reset
        finished_env_ids = (self._tar_progress >= self.task_duration).nonzero(as_tuple=False).flatten()
        if len(finished_env_ids) > 0:
            self._reset_task(finished_env_ids, sys_reset_env=False)

        return


    def _update_task(self):
        max_timer_dura = self.task_duration + self.task_renew_buff + 0.001
        task_finish_mask = self._tar_progress >= self.task_duration

        self._tar_progress = torch.where(
            torch.logical_or(self._task_on_work, task_finish_mask),
            torch.clamp(self._tar_progress + self.dt, max=max_timer_dura),
            #torch.minimum(self._tar_progress + self.dt, max_timer_dura),
            self._tar_progress
        )

        if (not self.headless):
            for env_id, env_ptr in enumerate(self.envs):
                marker_handle = self._marker_handles[env_id]
                if (self._tar_progress[env_id] >= self.task_duration):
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
    # (2)/(4): also emit target-orientation obs and ray-based obstacle-proximity obs
    def _compute_task_obs(self, env_ids=None):
        reach_distance = self.task_reach_dist

        if (env_ids is None):
            root_states = self._humanoid_root_states
            tar_pos = self._tar_pos
            tar_rot = self._tar_rot
            reach_body_pos=self._rigid_body_pos[:, self._reach_body_id, :]
            #_tar_progress=self._tar_progress
            _tar_progress=self._tar_progress/self.task_duration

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
            _tar_progress=self._tar_progress[env_ids]/self.task_duration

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

        task_obs = compute_location_observations3(root_states, tar_pos, pre_root_pos, self.dt, _tar_progress, task_on_work)

        tar_orient_obs = compute_target_orientation_obs(root_states[:, 3:7], tar_rot)

        ray_obs = compute_ray_obstacle_observations(
            root_states[:, 0:3], root_states[:, 3:7],
            obstacle_pos, obstacle_rot, obstacle_half_extents,
            self._ray_num_rays_per_layer, self._ray_max_dist, self._ray_height_offsets
        )

        if env_ids is None:
            self._last_ray_obs = ray_obs.detach()

        obs = torch.cat([task_obs, tar_orient_obs, ray_obs], dim=-1)

        return obs

    #[todo| done]:change the JIT compute_reach_reward function
    # (4) now includes an orientation term comparing the agent's facing to the target's facing
    def _compute_reward(self, actions):
        reach_body_pos = self._rigid_body_pos[:, self._reach_body_id, :]
        root_rot = self._humanoid_root_states[..., 3:7]
        root_pos = self._humanoid_root_states[..., 0:3]
        pre_root_pos=self._prev_root_pos
        #task_progress= self._tar_progress
        task_progress= self._tar_progress/self.task_duration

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
            #tensor[0:total reward; 1:vel_rwd; 2:reach_body_reward;
            #       3:orient_rwd;    4:progress reward;   5:task_on_work]
            print(f"{rwd[0][0]:<20};\t {rwd[1][0]:<20};\t{rwd[2][0]:<20};\t{rwd[3][0]:<20};\t{rwd[4][0]:<20};\t{rwd[5][0]};")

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

    #only for visualization. called when the function render() is called
    #function to draw the task to move the targeted body part to the target position
    # todo:
    #  1. task color change according to the task progress [done]
    #  2. change the size of the task zone accordingly [x]
    #  ---refer to the changes in _update_marker
    def _draw_task(self):
        # NOTE: _update_marker() is NOT called here -- it already runs once per frame inside
        # post_physics_step, batched together with the obstacle/rebar-grid update into a single
        # set_actor_root_state_tensor_indexed call. Calling it again here issues a second,
        # separate indexed write for the marker ids alone, which races against that batched
        # write and is what caused the marker/obstacle to visibly flicker before.

        # then create the new visualization of the new target position
        cols = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)

        #remove the previous lines
        self.gym.clear_lines(self.viewer)

        # (2) draw obstacle-detection rays; (3) draw target orientation arrow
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
        root_states = self._humanoid_root_states
        root_pos = root_states[:, 0:3]
        root_rot = root_states[:, 3:7]

        N = self.num_envs
        R = self._ray_num_rays_per_layer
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
        N = self.num_envs
        arrow_len = 0.5  # meters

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


#####################################################################
###=========================jit functions=========================###
#####################################################################

#todo:[hys|x] update the compute observation with the task progress
@torch.jit.script
def  compute_location_observations3(root_states, tar_pos, prev_root_pos, dt, tar_progress,task_on_work):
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


# (4) target orientation observation: target's forward direction expressed in the agent's
#     local heading frame
@torch.jit.script
def compute_target_orientation_obs(root_rot, tar_quat):
    # type: (Tensor, Tensor) -> Tensor
    heading_rot = torch_utils.calc_heading_quat_inv(root_rot)

    forward = torch.zeros_like(root_rot[..., 0:3])
    forward[..., 0] = 1.0

    tar_forward_world = quat_rotate(tar_quat, forward)
    local_tar_dir = quat_rotate(heading_rot, tar_forward_world)

    return local_tar_dir[..., 0:2]


# (2) ray-vs-obstacle-box observation: casts num_rays evenly spaced rays (per height band)
#     from the root and returns clamped hit distance (0 if no hit)
@torch.jit.script
def compute_ray_obstacle_observations(root_pos, root_rot,
                                       obstacle_pos, obstacle_rot, obstacle_half_extents,
                                       num_rays, max_dist, height_offsets):
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, int, float, Tensor) -> Tensor
    # root_pos:              [N, 3]
    # root_rot:              [N, 4]
    # obstacle_pos:          [N, K, 3]  world-frame box centers (per env, per obstacle slot)
    # obstacle_rot:          [N, K, 4]  world-frame box orientation
    # obstacle_half_extents: [N, K, 3]  per-env, per-slot half extents
    # height_offsets:        [B]        z-offset from root per ray band
    # returns:               [N, B * num_rays]   (band-major)

    N = root_pos.shape[0]
    K = obstacle_pos.shape[1]
    R = num_rays
    B = height_offsets.shape[0]

    eps = 1e-8

    # ---- evenly spaced ray directions in the root's local frame, first ray = local +x (forward) ----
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

    # obstacle collision box is centered at ground + half height
    obstacle_pos = obstacle_pos.clone()
    obstacle_pos[..., 2] = obstacle_pos[..., 2] + obstacle_half_extents[..., 2]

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

    t_hit = torch.where(hit, t_hit, torch.full_like(t_hit, float('inf')))
    t_hit = t_hit.reshape(N, B, R, K)

    # ---- nearest obstacle per ray across all K slots ----
    min_dist = torch.min(t_hit, dim=-1)[0]  # [N, B, R]

    no_hit = torch.isinf(min_dist)
    clamped = torch.clamp(min_dist, 0.0, max_dist)
    obs = torch.where(no_hit, torch.zeros_like(clamped), clamped)

    return obs.reshape(N, B * R)



# (4) reward with an orientation term: compares the agent's current heading to the target's
#     heading (tar_rot), on top of the velocity / reach / progress terms

def compute_reach_reward_4(reach_body_pos, root_pos, prev_root_pos, root_rot,
                               tar_pos, tar_rot, tar_speed, dt, task_progress, task_on_work):

    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float, float, Tensor, Tensor) -> Tuple[Tensor,Tensor,Tensor,Tensor,Tensor,Tensor]

    task_finish_scale = 40.

    exp_root_speed= 1.2 #tar_speed, any speed larger than this baseline will result in reward of 1
    expected_dist_max= 0.5

    w_v = 0.3
    w_d = 0.4
    w_o = 0.1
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


