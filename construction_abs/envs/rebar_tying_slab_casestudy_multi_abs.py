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

from isaacgym.terrain_utils import *

# new: needed for obstacle/rebar-grid asset loading (box half-extents / grid-node parsing only)
import xml.etree.ElementTree as ET
import os
import re

#from ase.poselib.poselib import quat_rotate

#
# Contents
#   module level:
#     - TERRAIN CONSTRUCTION (module level)
#   class rebar_tying_slab_casestudy:
#     1. ENV LIFECYCLE / ISAAC GYM TASK API
#     2. SCENE: GROUND, TERRAIN AND SLABS
#     3. SCENE: COLUMNS AND BEAMS
#     4. SCENE: REBAR GRID
#     5. SCENE: OBSTACLES
#     6. SCENE: MARKERS AND DEBUG DRAWING
#     7. URDF PARSING HELPERS
#     8. GRID / PANEL GEOMETRY HELPERS
#     9. TASK LOGIC: RESET, UPDATE, OBSERVATION, REWARD
#   torch.jit script functions (observations and rewards)
#

# ==================================================================================================
# TERRAIN CONSTRUCTION (module level)
# Heightfield platform added directly to the sim.
# ==================================================================================================

def create_platform_terrain(gym, sim,
                             platform_height=0,
                             x_terrain_extent=10.,  # total mesh size in x and y -- must be
                             y_terrain_extent= 10.,
                             center_x=0.0,           # world-space x of the terrain's center
                             center_y=0.0,           # world-space y of the terrain's center
                             horizontal_scale=0.1,      # meters per heightfield cell
                             vertical_scale=0.01,      # meters per height unit (int16 step size)
                             static_friction=1.0,
                             dynamic_friction=1.0,
                             restitution=0.0):

    x_num_cells =int(x_terrain_extent / horizontal_scale)
    y_num_cells =int(y_terrain_extent / horizontal_scale)

    heightfield = np.zeros((x_num_cells, y_num_cells), dtype=np.int16)

    # mesh row 0 / col 0 sits at world (origin_x, origin_y); center_x/center_y let this
    # terrain be placed anywhere, not just centered on the world origin -- needed so the
    # "floor" terrain (below) can be centered on the actual slab footprint
    origin_x = center_x - x_terrain_extent / 2.0
    origin_y = center_y - y_terrain_extent / 2.0

    def world_to_cell(x, y):
        # row <-> x, col <-> y -- this matches convert_heightfield_to_trimesh's own
        # mapping (row index becomes the x coordinate, column index becomes y)
        row = int((x - origin_x) / horizontal_scale)
        col = int((y - origin_y) / horizontal_scale)
        return row, col

    platform_height_units = int(platform_height / vertical_scale)
    heightfield[:, :] = platform_height_units

    # slope_threshold adds vertical wall triangles at height discontinuities -- without
    # it, a sharp step gets smoothed into a ramp instead of a cliff edge
    vertices, triangles = convert_heightfield_to_trimesh(
        heightfield, horizontal_scale=horizontal_scale, vertical_scale=vertical_scale,
        slope_threshold=1.5)

    tm_params = gymapi.TriangleMeshParams()
    tm_params.nb_vertices = vertices.shape[0]
    tm_params.nb_triangles = triangles.shape[0]
    tm_params.transform.p.x = origin_x
    tm_params.transform.p.y = origin_y
    tm_params.static_friction = static_friction
    tm_params.dynamic_friction = dynamic_friction
    tm_params.restitution = restitution

    gym.add_triangle_mesh(sim, vertices.flatten(), triangles.flatten(), tm_params)
    return


class rebar_tying_slab_casestudy_multi_abs(humanoid_amp_task.HumanoidAMPTask):
    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        self.debug= cfg['args'].test

        self._tar_speed = cfg["env"]["tarSpeed"]
        self._tar_dist_max = cfg["env"]["tarDistMax"]
        self._tar_height_min = cfg["env"]["tarHeightMin"]
        self._tar_height_max = cfg["env"]["tarHeightMax"]

        # --- obstacle parameters (must be set before super().__init__(), since _create_envs()
        #     is called inside it and needs these).
        #obstacle
        self.obstacle_urdf_dirs = [
            "construction_abs/env_assets/Rebar_cage/rebar_cage_300_50_21_H250_V300.urdf",
            "construction_abs/env_assets/Rebar_cage/rebar_cage_300_75_21_H250_V300.urdf",
        ]
        self.num_obstacle = len(self.obstacle_urdf_dirs)
        self._obstacle_actor_ids = []

        # --- rebar-grid
        self.rebar_grid_urdf_dirs = [
            "construction_abs/env_assets/rebar_grid_casestudy/rebar_ab-56_backup.urdf",
            "construction_abs/env_assets/rebar_grid_casestudy/rebar_ab-67.urdf",
            "construction_abs/env_assets/rebar_grid_casestudy/rebar_ab-78.urdf",
            "construction_abs/env_assets/rebar_grid_casestudy/rebar_ab-89.urdf",
            "construction_abs/env_assets/rebar_grid_casestudy/rebar_ab-910.urdf",
            "construction_abs/env_assets/rebar_grid_casestudy/rebar_bc-57.urdf",
            "construction_abs/env_assets/rebar_grid_casestudy/rebar_bc-78.urdf",
            "construction_abs/env_assets/rebar_grid_casestudy/rebar_bc-810.urdf",
            "construction_abs/env_assets/rebar_grid_casestudy/rebar_cd-56.urdf",
            "construction_abs/env_assets/rebar_grid_casestudy/rebar_cd-67.urdf",
            "construction_abs/env_assets/rebar_grid_casestudy/rebar_cd-89.urdf",
            "construction_abs/env_assets/rebar_grid_casestudy/rebar_cd-910.urdf",
        ]
        self.num_rebar_grid = len(self.rebar_grid_urdf_dirs)
        self._rebar_grid_actor_ids = []

        # visual terrain, slabs, and structure
        self.terrain_visual = "construction_abs/env_assets/construction site models/ground_visual(2).urdf"
        self.slab_visual_urdf_path = "construction_abs/env_assets/construction site models/floor_plan_slab.urdf"
        self.columns_beams_urdf_path = "construction_abs/env_assets/construction site models/floor_plan_column_beam.urdf"
        # read column height , slab width from files
        self.column_height = self._parse_column_height(self.columns_beams_urdf_path)
        self.slab_width, self.slab_depth = self._parse_slab_dimensions(self.slab_visual_urdf_path)
        self.slab_boxes = self._parse_individual_slab_boxes(self.slab_visual_urdf_path)
        self._build_grid_lines()
        slab_center_by_name = {name: (lx, ly) for name, lx, ly, sx, sy in self.slab_boxes}
        self._rebar_grid_world_centers_world = []
        self.slab_xy = (0.0, 0.0)
        for urdf_path in self.rebar_grid_urdf_dirs:
            panel_name = self._rebar_grid_name_from_path(urdf_path)
            if panel_name in slab_center_by_name:
                local_x, local_y = slab_center_by_name[panel_name]
            else:
                local_x, local_y, _, _ = self._panel_bbox_from_name(panel_name)
            world_x = self.slab_xy[0] + local_x
            world_y = self.slab_xy[1] + local_y
            self._rebar_grid_world_centers_world.append((world_x, world_y))

        self.second_floor_slab_pos = (self.slab_xy[0], self.slab_xy[1], 0.01)
        self.first_floor_slab_pos = (self.slab_xy[0], self.slab_xy[1], 0.001 - self.column_height)
        self.terrain_pos = (self.slab_xy[0], self.slab_xy[1], 0.001 - self.column_height*2)
        self.ground_visual_color = gymapi.Vec3(0.3, 0.3, 0.3)  # dark gray
        self.columns_beams_pos = (self.slab_xy[0], self.slab_xy[1], self.first_floor_slab_pos[2])
        self.columns_beams_lower_pos = (self.slab_xy[0], self.slab_xy[1],
                                        self.first_floor_slab_pos[2] - self.column_height)

        #rebar-tying -fininshing node


        self.rebar_tie_obj = "construction_abs/env_assets/task_marker.urdf"

        # other visualized obj
        self.other_visualized_obj = [
            "construction_abs/env_assets/construction site models/tower_crane_static.urdf",
        ]
        self.other_visualized_obj_placement = [(7.5,10.,-15.)]


        # --- observation rays parameters (must also be set before super().__init__()) ---
        self._ray_num_rays_per_layer = 24
        self._ray_max_dist = 10.0
        self._ray_height_offsets = [-0.5, 0, 0.5]

        # task parameters
        self.task_duration = 3.0  # second
        self.task_renew_buff = 0.15  # seconds of buffer after task_duration before advancing to next node
        self.task_reach_dist = 0.15
        self.task_reach_dist = 0.30
        self.parallel_tying = True#False
        #self.forward_sign = 1
        # simulation parameters
        self._near_prob = 0.  # 0.5 #probability of generating task far or near
        self._back_prob = 0.  # probability of generating task on the back for far tasks

        ################################################################################################################
        # with the above parameters set for the environment geometry we init the env
        super().__init__(cfg=cfg,
                         sim_params=sim_params,
                         physics_engine=physics_engine,
                         device_type=device_type,
                         device_id=device_id,
                         headless=headless)

        ################################################################################################################
        # initialize simulation variables related to the agent
        self._tar_change_steps = torch.zeros([self.num_envs], device=self.device, dtype=torch.int64)
        self._tar_pos = torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)
        self._tar_rot = torch.zeros([self.num_envs, 4], device=self.device, dtype=torch.float)
        self._tar_progress = torch.zeros([self.num_envs],device=self.device,dtype=torch.float)
        self._task_on_work= torch.zeros((self.num_envs,),device=self.device, dtype=torch.bool)
        self.forward_sign = torch.ones([self.num_envs], device=self.device, dtype=torch.long)
        self.perp_sign = torch.ones([self.num_envs], device=self.device, dtype=torch.long)

        ## set reach body id
        reach_body_name = cfg["env"]["reachBodyName"]
        self._reach_body_id = self._build_reach_body_id_tensor(self.envs[0], self.humanoid_handles[0], reach_body_name)
        self._tar_pos_stack = torch.zeros([self.num_envs, self._reach_body_id.__len__(), 3],
                                          device=self.device, dtype=torch.float)
        ##add previous root pos
        self._prev_root_pos = torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)
        # Initialize ray tensors
        self._ray_height_offsets = torch.tensor(self._ray_height_offsets, device=self.device, dtype=torch.float)

        ################################################################################################################
        # initialize simulation variables related to the tasks
        # Which node of the active grid is the current target, and which cardinal direction
        # the current target heading points in.
        self._cur_node_col = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._cur_node_row = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._cur_heading_dir = torch.zeros([self.num_envs, 2], device=self.device, dtype=torch.float)
        self._cur_heading_dir[..., 1] = 1.0  # arbitrary default (+y) until the first _reset_task sets it

        ################################################################################################################
        # initialize simulation variables related to the environment
        # world-space center for every rebar_grid_urdf_dirs entry
        self._rebar_grid_world_centers = torch.tensor(
            self._rebar_grid_world_centers_world, device=self.device, dtype=torch.float)  # [num_rebar_grid, 2]
        # Initialize obstacle tensors (fixed-K-slot, active-mask parking pattern)
        self._obstacle_center_pos = torch.zeros([self.num_envs, self.num_obstacle, 2], device=self.device,
                                                dtype=torch.float)
        self._obstacle_active_mask = torch.zeros([self.num_envs, self.num_obstacle], device=self.device,
                                                 dtype=torch.bool)
        self._obstacle_active_idx = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._obstacle_park_z = -50.0  # deep underground, out of reach of any ray/collision
        self.obstacle_quat = torch.zeros([self.num_envs, self.num_obstacle, 4], device=self.device, dtype=torch.float)
        self._build_obstacle_state_tensors()

        # Initialize rebar-grid tensors
        """self._rebar_grid_center_pos = torch.zeros([self.num_envs, self.num_rebar_grid, 2], device=self.device,
                                                  dtype=torch.float)"""

        self._rebar_grid_center_pos = self._rebar_grid_world_centers.unsqueeze(0).expand(
            self.num_envs, -1, -1).clone()

        self._rebar_grid_active_mask = torch.zeros([self.num_envs, self.num_rebar_grid], device=self.device,
                                                   dtype=torch.bool)
        self._rebar_grid_active_idx = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._rebar_grid_park_z = -50.0  # deep underground, out of reach of any ray/collision
        self._rebar_grid_quat = torch.zeros([self.num_envs, self.num_rebar_grid, 4], device=self.device, dtype=torch.float)
        self._rebar_grid_quat[..., 3] = 1.0  # identity quaternion for every slot by default
        self._build_rebar_grid_state_tensor()

        #define if it is headless
        if (not self.headless):
            self._build_marker_state_tensors()

        return

    # ==========================================================================================
    # 1. ENV LIFECYCLE / ISAAC GYM TASK API
    # Called by the ASE/AMP framework: construction, per-step hooks, observation size.
    # ==========================================================================================

    # super overrides
    def get_task_obs_size(self):
        obs_size = 0
        if (self._enable_task_obs):
            # task_obs (compute_location_observations): local_tar_pos2 (2) + target_height (1)
            #                                             + tar_speed_2_root (2) + tar_progress_2d (1) = 6
            # tar_orient_obs (compute_target_orientation_obs): 2
            obs_size = 6 + 2
            obs_size += self._ray_num_rays_per_layer * len(self._ray_height_offsets)
        return obs_size

    # super overrides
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

        # cosmetic dark-gray floor tiles (first and second floor slabs, both loaded from the
        # same slabs_visual_only.urdf asset)
        self._first_floor_slab_handles = [None] * num_envs
        self._second_floor_slab_handles = [None] * num_envs
        self._load_ground_visual_asset()
        self.terrain_visual_handles=[None]*num_envs
        self._load_terrain_visual_asset()
        self.rebar_tie_visual_handles=[[] for _ in range(num_envs)]
        #self._load_rebar_tie_visual_asset()

        # fixed-layout collidable columns + beams, reproducing the original floor plan
        self._columns_beams_handles = [None] * num_envs
        self._columns_beams_lower_handles = [None] * num_envs
        self._load_columns_beams_asset()

        #other visualized obj in the environment
        self._other_visualized_obj_handles = [None] * num_envs
        self._load_other_visualized_obj_assets()

        super()._create_envs(num_envs, spacing, num_per_row)
        return

    # super overrides
    def _build_env(self, env_id, env_ptr, humanoid_asset):
        super()._build_env(env_id, env_ptr, humanoid_asset)

        if (not self.headless):
            self._build_marker(env_id, env_ptr)
            self._build_columns_beams_lower(env_id, env_ptr)
            self._build_first_floor_slab(env_id, env_ptr)
            self._build_columns_beams(env_id, env_ptr)
            self._build_other_visualized_obj(env_id, env_ptr)
        self._build_terrain_slab(env_id, env_ptr)
        self._build_slab_grid(env_id, env_ptr)
        self._build_obstacle(env_id, env_ptr)

        return

    # super overrides
    def pre_physics_step(self, actions):
        super().pre_physics_step(actions)
        self._prev_root_pos[:] = self._humanoid_root_states[..., 0:3]
        return

    # super overrides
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

    # super overrides
    def _reset_actors(self, env_ids):
        self._humanoid_root_states[env_ids] = self._initial_humanoid_root_states[env_ids]
        #self._humanoid_root_states[env_ids,2] = self._initial_humanoid_root_states[env_ids,2]+self.platform_offset

        self._dof_pos[env_ids] = self._initial_dof_pos[env_ids]
        self._dof_vel[env_ids] = self._initial_dof_vel[env_ids]
        return

    ######building terrain
    # super overrides
    def _create_ground_plane(self):
        #if it is training
        if (self.headless):
            plane_params = gymapi.PlaneParams()
            plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
            plane_params.static_friction = self.plane_static_friction
            plane_params.dynamic_friction = self.plane_dynamic_friction
            plane_params.restitution = self.plane_restitution
            self.gym.add_ground(self.sim, plane_params)

            return

        #if in simulation
        for name, local_x, local_y, sx, sy in self.slab_boxes:
            world_center_x = self.slab_xy[0] + local_x
            world_center_y = self.slab_xy[1] + local_y
            create_platform_terrain(
                self.gym, self.sim,
                x_terrain_extent=sx,
                y_terrain_extent=sy,
                platform_height=0,
                center_x=world_center_x,
                center_y=world_center_y,
                static_friction=self.plane_static_friction,
                dynamic_friction=self.plane_dynamic_friction,
                restitution=self.plane_restitution)

        scaffolding_platform_width = 1.5

        #A5-10
        create_platform_terrain(
            self.gym, self.sim,
            x_terrain_extent=self.local_max_x-self.local_min_x+scaffolding_platform_width*2,
            y_terrain_extent=scaffolding_platform_width,
            platform_height=0,
            center_x=(self.local_max_x-self.local_min_x)/2+self.slab_xy[0],
            center_y=self.local_min_y+self.slab_xy[1]-scaffolding_platform_width/2,
            static_friction=self.plane_static_friction,
            dynamic_friction=self.plane_dynamic_friction,
            restitution=self.plane_restitution)

        # D5-10
        create_platform_terrain(
            self.gym, self.sim,
            x_terrain_extent=self.local_max_x - self.local_min_x + scaffolding_platform_width * 2,
            y_terrain_extent=scaffolding_platform_width,
            platform_height=0,
            center_x=(self.local_max_x - self.local_min_x) / 2 + self.slab_xy[0],
            center_y=self.local_max_y + self.slab_xy[1] + scaffolding_platform_width / 2,
            static_friction=self.plane_static_friction,
            dynamic_friction=self.plane_dynamic_friction,
            restitution=self.plane_restitution)

        # A5-D5
        create_platform_terrain(
            self.gym, self.sim,
            x_terrain_extent=scaffolding_platform_width,
            y_terrain_extent=self.local_max_y - self.local_min_y + scaffolding_platform_width / 2,
            platform_height=0,
            center_x=self.local_min_x + self.slab_xy[0] - scaffolding_platform_width / 2,
            center_y=(self.local_max_y - self.local_min_y) / 2 + self.slab_xy[1],
            static_friction=self.plane_static_friction,
            dynamic_friction=self.plane_dynamic_friction,
            restitution=self.plane_restitution)

        # A10-D10
        create_platform_terrain(
            self.gym, self.sim,
            x_terrain_extent=scaffolding_platform_width,
            y_terrain_extent=self.local_max_y - self.local_min_y + scaffolding_platform_width / 2,
            platform_height=0,
            center_x=self.local_max_x + self.slab_xy[0] + scaffolding_platform_width / 2,
            center_y=(self.local_max_y - self.local_min_y) / 2 + self.slab_xy[1],
            static_friction=self.plane_static_friction,
            dynamic_friction=self.plane_dynamic_friction,
            restitution=self.plane_restitution)

        return





    # ==========================================================================================
    # 2. SCENE: other visual objects
    # Structural frame actors (upper and lower storey).
    # ==========================================================================================

    ###slabs
    def _load_terrain_visual_asset(self):
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.disable_gravity = True
        asset_root, asset_file = os.path.split(self.terrain_visual)
        self._terrain_visual_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        return

    def _build_terrain_slab(self, env_id, env_ptr):
        col_group = env_id
        col_filter = 2  # non-collidable -- purely cosmetic, never touches the agent
        segmentation_id = 0

        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(*self.terrain_pos)  #

        handle = self.gym.create_actor(env_ptr, self._terrain_visual_asset, pose,
                                       f"first_floor_slab_{env_id}", col_group, col_filter, segmentation_id)

        self.gym.set_rigid_body_color(env_ptr, handle, 0, gymapi.MESH_VISUAL, self.ground_visual_color)

        self.terrain_visual_handles[env_id] = handle
        return

    def _load_ground_visual_asset(self):
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.disable_gravity = True

        asset_root, asset_file = os.path.split(self.slab_visual_urdf_path)
        self._ground_visual_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        return

    def _build_first_floor_slab(self, env_id, env_ptr):
        col_group = env_id
        col_filter = 2  # non-collidable -- purely cosmetic, never touches the agent
        segmentation_id = 0

        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(*self.first_floor_slab_pos)

        handle = self.gym.create_actor(env_ptr, self._ground_visual_asset, pose,
                                       f"first_floor_slab_{env_id}", col_group, col_filter, segmentation_id)
        self.gym.set_rigid_body_color(env_ptr, handle, 0, gymapi.MESH_VISUAL, self.ground_visual_color)

        self._first_floor_slab_handles[env_id] = handle
        return

    def _build_second_floor_slab(self, env_id, env_ptr):
        col_group = env_id
        col_filter = 2  # non-collidable -- purely cosmetic, never touches the agent
        segmentation_id = 0

        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(*self.second_floor_slab_pos)

        handle = self.gym.create_actor(env_ptr, self._ground_visual_asset, pose,
                                       f"second_floor_slab_{env_id}", col_group, col_filter, segmentation_id)
        self.gym.set_rigid_body_color(env_ptr, handle, 0, gymapi.MESH_VISUAL, self.ground_visual_color)

        self._second_floor_slab_handles[env_id] = handle
        return

    # ===Columns + beams
    def _load_columns_beams_asset(self):
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.disable_gravity = True

        asset_root, asset_file = os.path.split(self.columns_beams_urdf_path)
        self._columns_beams_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        return

    def _build_columns_beams(self, env_id, env_ptr):
        col_group = env_id
        col_filter = 2  # collidable -- these are real obstacles the agent can hit
        segmentation_id = 0

        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(*self.columns_beams_pos)

        columns_beams_handle = self.gym.create_actor(env_ptr, self._columns_beams_asset, pose,
                                                     f"columns_beams_{env_id}", col_group, col_filter, segmentation_id)

        self._columns_beams_handles[env_id] = columns_beams_handle
        return

    def _build_columns_beams_lower(self, env_id, env_ptr):
        # second instance of the same asset, positioned under the first floor slab --
        # mirrors _build_columns_beams exactly, just at columns_beams_lower_pos
        col_group = env_id
        col_filter = 2  # collidable -- these are real obstacles the agent can hit
        segmentation_id = 0

        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(*self.columns_beams_lower_pos)

        columns_beams_lower_handle = self.gym.create_actor(env_ptr, self._columns_beams_asset, pose,
                                                           f"columns_beams_lower_{env_id}", col_group, col_filter, segmentation_id)

        self._columns_beams_lower_handles[env_id] = columns_beams_lower_handle
        return


    # ==========================================================================================
    # 3. SCENE: REBAR GRID,OBSTACLES (short wall tasks)and tasks
    # Rebar-mat asset, its actors and the state tensors that track them.
    # ==========================================================================================

    ### obstacles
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

    ### rebar grid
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
        # z=0.01 would put the grid exactly at second_floor_slab_pos[2] (also 0.01) --
        # flush with the slab surface, which visually covers/z-fights it. 0.3 clears
        # that and keeps the grid visible above the slab.
        z_active = torch.zeros_like(self._rebar_grid_active_mask, dtype=torch.float)+0.05

        z_parked = torch.zeros_like(self._rebar_grid_active_mask, dtype=torch.float)+0.01
        #z_parked = torch.full_like(z_active, self._rebar_grid_park_z)

        self._rebar_grid_pos[..., 2] = torch.where(self._rebar_grid_active_mask, z_active, z_parked)

        self._rebar_grid_rot[..., :] = self._rebar_grid_quat
        return

    # ====================================Marker=====================================
    def _load_marker_asset(self):
        asset_root = "ase/data/assets/mjcf/"
        asset_file = "task_marker.urdf"
        #asset_file = "location_marker.urdf"
        #asset_file = "rebar_tie.urdf"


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

    def _update_marker(self):
        self._marker_pos[..., :] = self._tar_pos
        self._marker_rot[..., :] = self._tar_rot
        return

    # ====================================Other visualized obj=====================================

    def _load_other_visualized_obj_assets(self):
        assert len(self.other_visualized_obj) == len(self.other_visualized_obj_placement), \
            "other_visualized_obj and other_visualized_obj_placement must be the same length"

        self._other_visualized_obj_assets = []
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.disable_gravity = True

        for urdf_path in self.other_visualized_obj:
            asset_root, asset_file = os.path.split(urdf_path)
            asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
            self._other_visualized_obj_assets.append(asset)
        return

    def _build_other_visualized_obj(self, env_id, env_ptr):
        col_group = env_id
        col_filter = 2  # non-collidable -- purely cosmetic, never touches the agent
        segmentation_id = 0

        env_handles = []
        for slot_id, asset in enumerate(self._other_visualized_obj_assets):
            pose = gymapi.Transform()
            pose.p = gymapi.Vec3(*self.other_visualized_obj_placement[slot_id])

            handle = self.gym.create_actor(env_ptr, asset, pose,
                                           f"other_visualized_obj_{env_id}_{slot_id}", col_group, col_filter,
                                           segmentation_id)
            env_handles.append(handle)

        self._other_visualized_obj_handles[env_id] = env_handles
        return


    def _load_rebar_tie_visual_asset(self):
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.disable_gravity = True
        asset_root, asset_file = os.path.split(self.rebar_tie_obj)
        self._rebar_tie_visual_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        return

    def _build_rebar_tie_node(self, env_id, env_ptr):
        col_group = env_id
        col_filter = 2  # non-collidable -- purely cosmetic, never touches the agent
        segmentation_id = 0

        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(*self.terrain_pos)  #

        handle = self.gym.create_actor(env_ptr, self._rebar_tie_visual_asset, pose,
                                       f"first_floor_slab_{env_id}", col_group, col_filter, segmentation_id)

        self.gym.set_rigid_body_color(env_ptr, handle, 0, gymapi.MESH_VISUAL, self.ground_visual_color)

        self.terrain_visual_handles[env_id] = handle
        return


    # ==========================================================================================
    # 4. URDF PARSING HELPERS
    # Read geometry out of the URDF files instead of hard-coding dimensions.
    # ==========================================================================================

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

    def _parse_column_height(self, urdf_path):
        """Reads the column height (z box size) directly from columns_beams_collision.urdf,
        by finding the first element whose name is prefixed "col_" (the split script's
        naming convention for columns, as opposed to "beam_" for beams) and reading its box
        geometry's z size. Used instead of hardcoding self.column_height, so it always
        matches whatever the URDF actually contains."""
        root = self._read_urdf_root(urdf_path)
        for elem in root.iter():
            name = elem.get("name")
            if elem.tag in ("visual", "collision") and name is not None and name.startswith("col_"):
                box = elem.find("geometry/box")
                if box is not None:
                    sx, sy, sz = [float(v) for v in box.get("size").split()]
                    return sz
        raise ValueError(f"No column ('col_*') <box> geometry found in {urdf_path}")

    def _parse_slab_dimensions(self, urdf_path):
        """Reads the slab footprint's width (x) and depth (y) directly from
        slabs_visual_only.urdf, by computing the bounding box of every <visual><box>
        element in the file. Used instead of hardcoding self.slab_width/self.slab_depth,
        so they always match whatever the URDF actually contains."""
        root = self._read_urdf_root(urdf_path)

        min_x = min_y = float("inf")
        max_x = max_y = float("-inf")
        for visual in root.iter("visual"):
            box = visual.find("geometry/box")
            origin = visual.find("origin")
            if box is None or origin is None:
                continue
            x, y, z = [float(v) for v in origin.get("xyz").split()]
            sx, sy, sz = [float(v) for v in box.get("size").split()]
            min_x = min(min_x, x - sx / 2.0)
            max_x = max(max_x, x + sx / 2.0)
            min_y = min(min_y, y - sy / 2.0)
            max_y = max(max_y, y + sy / 2.0)

        if min_x == float("inf"):
            raise ValueError(f"No <visual><box> geometry found in {urdf_path}")

        return (max_x - min_x), (max_y - min_y)

    def _parse_individual_slab_boxes(self, urdf_path):
        root = self._read_urdf_root(urdf_path)
        boxes = []
        self.local_min_x=100.
        self.local_min_y=100.
        self.local_max_x=0.
        self.local_max_y=0.

        for visual in root.iter("visual"):
            box = visual.find("geometry/box")
            origin = visual.find("origin")
            if box is None or origin is None:
                continue
            x, y, z = [float(v) for v in origin.get("xyz").split()]
            sx, sy, sz = [float(v) for v in box.get("size").split()]
            boxes.append((visual.get("name"), x, y, sx, sy))

            b_x_min = x - sx / 2.0
            b_y_min = y - sy / 2.0
            b_x_max = x + sx / 2.0
            b_y_max = y + sy / 2.0
            if self.local_min_x>b_x_min:
                self.local_min_x = b_x_min
            if self.local_max_x<b_x_max:
                self.local_max_x = b_x_max
            if self.local_min_y>b_y_min:
                self.local_min_y = b_y_min
            if self.local_max_y<b_y_max:
                self.local_max_y = b_y_max


        if not boxes:
            raise ValueError(f"No <visual><box> geometry found in {urdf_path}")

        return boxes

    def _parse_urdf_box_half_extents(self, urdf_path):
        root = self._read_urdf_root(urdf_path)

        box = root.find(".//collision/geometry/box")
        if box is None:
            raise ValueError(f"No <collision><geometry><box> found in {urdf_path}")

        size_str = box.get("size")  # "thickness width height", space-separated
        sx, sy, sz = [float(v) for v in size_str.split()]

        half_extents = [sx / 2.0, sy / 2.0, sz / 2.0]
        return half_extents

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

            # rpy ~= (0, +/-pi/2, 0): local Z (cylinder axis) rotates into world X -> bar
            # runs along X. Sign-agnostic on the pi/2 term -- some generators (this
            # project's rebar_ab-56_backup.urdf included) emit -pi/2 instead of +pi/2 for the
            # same geometric rotation (a cylinder pointing along X either way), so this
            # checks |rpy[1]| against pi/2 rather than rpy[1] itself.
            is_x_bar = abs(rpy[0]) < tol and abs(abs(rpy[1]) - math.pi / 2.0) < tol and abs(rpy[2]) < tol
            # rpy ~= (+/-pi/2, 0, 0): local Z rotates into world Y -> bar runs along Y.
            # Same sign-agnostic treatment as is_x_bar above.
            is_y_bar = abs(abs(rpy[0]) - math.pi / 2.0) < tol and abs(rpy[1]) < tol and abs(rpy[2]) < tol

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

    def _rebar_grid_name_from_path(self, urdf_path):
        """Extracts the panel name from a rebar-grid URDF filename, e.g.
        "rebar_ab-56_backup.urdf" -> "ab-56"."""
        filename = os.path.splitext(os.path.basename(urdf_path))[0]
        if filename.startswith("rebar_"):
            filename = filename[len("rebar_"):]
        return filename


    # ==========================================================================================
    # 8. GRID / PANEL GEOMETRY HELPERS
    # Grid lines, panel names and bounding boxes derived from the parsed slab boxes.
    # ==========================================================================================

    def _split_grid_numbers(self, digits):
        """Splits the digit run in a panel name (e.g. "56" -> [5,6], "910" -> [9,10])
        into its two individual grid-line numbers. Numbers only go up to 10 in this
        floor plan, so a 3-character run is always a single digit followed by "10"."""
        if len(digits) == 2:
            return [int(digits[0]), int(digits[1])]
        elif len(digits) == 3:
            return [int(digits[0]), int(digits[1:])]
        raise ValueError(f"Unexpected column-number pattern: {digits!r}")

    def _build_grid_lines(self):
        """Derives world-space column-line x-positions (grid lines 5-10) and row-line
        y-positions (grid lines A-D) from self.slab_boxes, in the slab URDF's own local
        coordinates. For each line, takes the MEDIAN of every panel edge that should sit
        on that line -- this is what makes it robust to bc-78 (the one irregular panel,
        which extends past the true row-C line into the stairwell opening and so reports
        a wrong value for that line on its own; the other 5+ panels sharing that line
        outvote it). Stores self._col_lines (dict: column number -> local x) and
        self._row_lines (dict: row letter -> local y)."""
        col_candidates = {}
        row_candidates = {}

        for name, local_x, local_y, sx, sy in self.slab_boxes:
            m = re.match(r"([a-d]+)-(\d+)", name)
            if not m:
                continue
            letters, digits = m.group(1), m.group(2)
            cols = self._split_grid_numbers(digits)
            row_lo, row_hi = letters[0], letters[1]

            x_lo, x_hi = local_x - sx / 2.0, local_x + sx / 2.0
            y_lo, y_hi = local_y - sy / 2.0, local_y + sy / 2.0

            col_candidates.setdefault(cols[0], []).append(x_lo)
            col_candidates.setdefault(cols[1], []).append(x_hi)
            row_candidates.setdefault(row_lo, []).append(y_lo)
            row_candidates.setdefault(row_hi, []).append(y_hi)

        def median(vals):
            vals = sorted(vals)
            n = len(vals)
            return vals[n // 2] if n % 2 == 1 else (vals[n // 2 - 1] + vals[n // 2]) / 2.0

        self._col_lines = {c: median(v) for c, v in col_candidates.items()}
        self._row_lines = {r: median(v) for r, v in row_candidates.items()}
        return

    def _panel_bbox_from_name(self, name):
        """Computes a panel's local (center_x, center_y, width, depth) purely from its
        name (e.g. "cd-78") and the grid lines derived by _build_grid_lines -- works even
        for names with no matching real slab (e.g. "cd-78", the stairwell opening), since
        it only depends on the shared column/row grid lines, not on that panel existing."""
        m = re.match(r"([a-d]+)-(\d+)", name)
        if not m:
            raise ValueError(f"Panel name {name!r} doesn't match the expected '<rows>-<cols>' pattern")
        letters, digits = m.group(1), m.group(2)
        cols = self._split_grid_numbers(digits)
        row_lo, row_hi = letters[0], letters[1]

        x_lo, x_hi = self._col_lines[cols[0]], self._col_lines[cols[1]]
        y_lo, y_hi = self._row_lines[row_lo], self._row_lines[row_hi]

        center_x, center_y = (x_lo + x_hi) / 2.0, (y_lo + y_hi) / 2.0
        width, depth = x_hi - x_lo, y_hi - y_lo
        return center_x, center_y, width, depth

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

    # ==========================================================================================
    # 5. SCENE: DEBUG DRAWING
    # ==========================================================================================
    #only for visualization. called when the function render() is called
    #function to draw the task to move the targeted body part to the target position

    def _draw_task(self):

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


    # ==========================================================================================
    # 6. TASK LOGIC: RESET, UPDATE, OBSERVATION, REWARD
    # Everything that defines the rebar-tying task itself.
    # ==========================================================================================
    def _reset_task(self, env_ids, sys_reset_env=True):
        n = len(env_ids)
        if n == 0:
            # nothing to do -- and several ops below (e.g. argmax on the heading-selection
            # tensor) raise on a fully empty batch rather than being a harmless no-op
            return

        if self.debug:
            print(f"number of envs: {n}")
            if torch.any(env_ids == 0):
                print(f"============reset env 0============")

        random_tying = self.headless

        if sys_reset_env:
            self._reset_task_sys(env_ids, n, random_tying)
        else:
            self._reset_task_renew(env_ids, random_tying)

        # (both branches leave self._tar_pos fully updated for env_ids by this point)
        change_tar_pos_lst = []
        for i in range(self._tar_pos_stack.shape[1]):
            change_tar_pos_lst.append(self._tar_pos[env_ids])
        self._tar_pos_stack[env_ids] = torch.stack(change_tar_pos_lst, dim=1)

        # reset task progress
        self._tar_progress[env_ids] = torch.zeros([n], dtype=torch.float, device=self.device)

        return

    def _set_start_node_and_heading(self, env_ids, n, grid_active_idx):
        start_at_last = torch.rand([n], device=self.device) < 0.  # [n], independent per env

        sign_values= torch.where(
            start_at_last,
            torch.full([n], -1, device=self.device, dtype=self.forward_sign.dtype),
            torch.full([n], 1, device=self.device, dtype=self.forward_sign.dtype))

        self.forward_sign[env_ids] = sign_values
        self.perp_sign[env_ids] = sign_values

        selected_col = torch.zeros([n], device=self.device, dtype=torch.long)
        selected_row = torch.zeros([n], device=self.device, dtype=torch.long)
        local_node_xy = torch.zeros([n, 2], device=self.device)

        for k in range(self.num_rebar_grid):
            type_mask = (grid_active_idx == k)
            if not torch.any(type_mask):
                continue
            local_indices = type_mask.nonzero(as_tuple=False).flatten()
            node_local_k = self._rebar_grid_node_local[k]
            num_cols_k, num_rows_k = node_local_k.shape[0], node_local_k.shape[1]

            # within this grid type, split further by each env's own coin flip
            last_mask_k = start_at_last[local_indices]
            last_indices = local_indices[last_mask_k]
            first_indices = local_indices[~last_mask_k]

            if last_indices.numel() > 0:
                selected_col[last_indices] = num_cols_k - 1
                selected_row[last_indices] = num_rows_k - 1
                local_node_xy[last_indices] = node_local_k[-1, -1]
            if first_indices.numel() > 0:
                # selected_col/row already 0 by default
                local_node_xy[first_indices] = node_local_k[0, 0]

        self._cur_node_col[env_ids] = selected_col
        self._cur_node_row[env_ids] = selected_row

        grid_xy = self._rebar_grid_world_centers[grid_active_idx]  # [n, 2]
        self._tar_pos[env_ids, 0:2] = grid_xy + local_node_xy
        self._tar_pos[env_ids, 2] = torch.ones([n], device=self.device) * 0.12

        root_heading_rot = torch_utils.calc_heading_quat(self._humanoid_root_states[env_ids, 3:7])
        root_forward = torch.zeros([n, 3], device=self.device)
        root_forward[..., 0] = 1.0
        root_forward_xy = quat_rotate(root_heading_rot, root_forward)[..., 0:2]

        # per-env candidate direction pair: [-1,0]/[0,-1] where start_at_last, else
        # [1,0]/[0,1] -- built as [n, 4, 2] since different envs may need different
        # candidates at the same time
        neg_x = torch.tensor([-1., 0.], device=self.device)
        pos_x = torch.tensor([1., 0.], device=self.device)
        neg_y = torch.tensor([0., -1.], device=self.device)
        pos_y = torch.tensor([0., 1.], device=self.device)
        mask2 = start_at_last.unsqueeze(-1)  # [n, 1]
        dir_a = torch.where(mask2, neg_x.expand(n, 2), pos_x.expand(n, 2))  # [n, 2]
        dir_b = torch.where(mask2, neg_y.expand(n, 2), pos_y.expand(n, 2))  # [n, 2]
        cardinal_dirs = torch.stack([dir_a, dir_b, dir_a, dir_b], dim=1)  # [n, 4, 2]

        dots = torch.einsum('ncd,nd->nc', cardinal_dirs, root_forward_xy)  # [n, 4]
        valid_mask = dots >= 0.

        rand_scores = torch.rand([n, 4], device=self.device)
        rand_scores = torch.where(valid_mask, rand_scores, torch.full_like(rand_scores, -1.0))
        chosen_idx = torch.argmax(rand_scores, dim=-1)  # [n]
        chosen_dir = cardinal_dirs[torch.arange(n, device=self.device), chosen_idx]  # [n, 2]

        self._cur_heading_dir[env_ids] = chosen_dir

        yaw_axis = torch.zeros([n, 3], device=self.device)
        yaw_axis[..., 2] = 1.0
        tar_yaw = torch.atan2(chosen_dir[..., 1], chosen_dir[..., 0])
        self._tar_rot[env_ids] = quat_from_angle_axis(tar_yaw, yaw_axis)
        return

    def _reset_task_sys(self, env_ids, n, random_tying):
        """Full env reset: assign a brand-new active rebar grid, starting node,
        heading, and obstacle placement for every env in env_ids.
        random_tying=True (training): random grid, random starting node, heading
        drawn from all 4 cardinal directions.
        random_tying=False (visualization): grid picked by env index (env 0 -> grid
        0, env 1 -> grid 1, ...); starting node and heading come from
        _set_start_node_and_heading (50% chance of starting at the grid's last
        node). Obstacle placement is identical either way."""

        if random_tying:
            grid_active_idx = torch.randint(0, self.num_rebar_grid, [n], device=self.device)  # [n]
        else:
            env_ids_t = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            grid_active_idx = env_ids_t % self.num_rebar_grid  # [n]

        # kept only for the obstacle placement below, which still uses a direction to
        # offset the obstacle from the target; back_prob=0 so this is always +1
        back_task_indice = torch.rand([n], dtype=torch.float, device=self.device)
        task_direction = torch.where(back_task_indice < self._back_prob, -1, 1)

        grid_quat = torch.zeros([n, 4], device=self.device)
        grid_quat[..., 3] = 1.0

        self._rebar_grid_active_mask[env_ids] = False
        self._rebar_grid_active_mask[env_ids, grid_active_idx] = True
        self._rebar_grid_active_idx[env_ids] = grid_active_idx
        self._rebar_grid_quat[env_ids, grid_active_idx] = grid_quat

        if random_tying:
            # ---- random starting node on the active grid ----
            grid_xy = self._rebar_grid_world_centers[grid_active_idx]  # [n, 2]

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

            self._tar_pos[env_ids, 0:2] = grid_xy + local_node_xy
            self._tar_pos[env_ids, 2] = torch.ones([n], device=self.device) * 0.12

            # ---- target heading: all 4 cardinal directions, constrained to not
            #      point opposite the agent's current facing ----
            root_heading_rot = torch_utils.calc_heading_quat(self._humanoid_root_states[env_ids, 3:7])
            root_forward = torch.zeros([n, 3], device=self.device)
            root_forward[..., 0] = 1.0
            root_forward_xy = quat_rotate(root_heading_rot, root_forward)[..., 0:2]

            cardinal_dirs = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]], device=self.device)  # [4,2]
            dots = torch.einsum('cd,nd->nc', cardinal_dirs, root_forward_xy)  # [n,4]
            valid_mask = dots >= 0.

            rand_scores = torch.rand([n, 4], device=self.device)
            rand_scores = torch.where(valid_mask, rand_scores, torch.full_like(rand_scores, -1.0))
            chosen_idx = torch.argmax(rand_scores, dim=-1)  # [n]
            chosen_dir = cardinal_dirs[chosen_idx]  # [n, 2]

            self._cur_heading_dir[env_ids] = chosen_dir

            yaw_axis = torch.zeros([n, 3], device=self.device)
            yaw_axis[..., 2] = 1.0
            tar_yaw = torch.atan2(chosen_dir[..., 1], chosen_dir[..., 0])
            self._tar_rot[env_ids] = quat_from_angle_axis(tar_yaw, yaw_axis)
        else:
            self._set_start_node_and_heading(env_ids, n, grid_active_idx)

        # ---- random obstacle placement, pinned under the target (same either way) ----
        active_idx = torch.randint(0, self.num_obstacle, [n], device=self.device)  # [n]

        self._obstacle_active_mask[env_ids] = False
        self._obstacle_active_mask[env_ids, active_idx] = True
        self._obstacle_active_idx[env_ids] = active_idx

        self._obstacle_center_pos[env_ids, active_idx] = self._tar_pos[env_ids, 0:2] + task_direction.unsqueeze(
            -1) * 15.0
        self.obstacle_quat[env_ids, active_idx] = self._tar_rot[env_ids]

        return

    def _reset_task_renew(self, env_ids, random_tying):
        """Task renewal: advance each env to its next target node.
        random_tying=True (training): move to a node "in front of" the one just
        finished (at most 1 node's gap away), with a heading that's unchanged or a
        permitted turn -- never opposite the direction just walked.
        random_tying=False (visualization): sweep the grid in a boustrophedon
        ("mowing") pattern -- step one cell forward along the current heading; at a
        row/column edge, move one cell BACKWARD on the perpendicular axis and
        reverse forward_sign to sweep back the other way. Unless self.parallel_tying,
        the heading is also flipped 180 degrees at each turn. Once the sweep runs off
        the grid entirely (perpendicular axis also out of bounds), moves on to the
        next rebar grid ("slab") and starts a fresh sweep there using the same
        start-node/heading/forward_sign logic as a full reset (_set_start_node_and_heading)."""

        if random_tying:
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

                if abs(heading_dx) > 0.5:
                    forward_axis = 'col'
                    forward_sign = 1 if heading_dx > 0 else -1
                    perp_axis = 'row'
                else:
                    forward_axis = 'row'
                    forward_sign = 1 if heading_dy > 0 else -1
                    perp_axis = 'col'

                valid_candidates = []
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
                    new_col = int(torch.randint(0, num_cols_k, (1,), device=self.device))
                    new_row = int(torch.randint(0, num_rows_k, (1,), device=self.device))
                    chosen_heading = (heading_dx, heading_dy)
                else:
                    new_col, new_row, p = valid_candidates[np.random.randint(len(valid_candidates))]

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
                self._tar_rot[e_id] = \
                quat_from_angle_axis(torch.tensor([tar_yaw], device=self.device), single_yaw_axis)[0]

                local_xy = node_local_k[new_col, new_row]
                grid_xy_e = self._rebar_grid_center_pos[e_id, k]
                self._tar_pos[e_id, 0:2] = grid_xy_e + local_xy
                self._tar_pos[e_id, 2] = 0.1

        else:
            for e_id_t in env_ids:
                e_id = int(e_id_t)
                k = int(self._rebar_grid_active_idx[e_id])
                node_local_k = self._rebar_grid_node_local[k]
                num_cols_k, num_rows_k = node_local_k.shape[0], node_local_k.shape[1]

                cur_col = int(self._cur_node_col[e_id])
                cur_row = int(self._cur_node_row[e_id])

                if abs(self._cur_heading_dir[e_id, 0]) > 0.5:
                    forward_axis = 'row' if self.parallel_tying else 'col'
                else:
                    forward_axis = 'col' if self.parallel_tying else 'row'

                forward_sign_e = int(self.forward_sign[e_id])
                perp_sign_e = int(self.perp_sign[e_id])

                if forward_axis == 'col':
                    new_col = cur_col + forward_sign_e
                    new_row = cur_row
                    at_edge = new_col >= num_cols_k or new_col < 0
                    if at_edge:
                        new_col = cur_col
                        new_row = cur_row + perp_sign_e
                else:
                    new_row = cur_row + forward_sign_e
                    new_col = cur_col
                    at_edge = new_row >= num_rows_k or new_row < 0
                    if at_edge:
                        new_row = cur_row
                        new_col = cur_col + perp_sign_e

                if at_edge:
                    self.forward_sign[e_id] = -forward_sign_e
                    if not self.parallel_tying:
                        self._cur_heading_dir[e_id] = -self._cur_heading_dir[e_id]

                if not (0 <= new_col < num_cols_k and 0 <= new_row < num_rows_k):
                    # whole grid swept -- move to the next slab and start a fresh
                    # sweep there, with the same first-task logic as a full reset
                    next_k = (k + 1) % self.num_rebar_grid
                    self._rebar_grid_active_mask[e_id] = False
                    self._rebar_grid_active_mask[e_id, next_k] = True
                    self._rebar_grid_active_idx[e_id] = next_k

                    e_id_batch = torch.tensor([e_id], device=self.device, dtype=torch.long)
                    k_batch = torch.tensor([next_k], device=self.device, dtype=torch.long)
                    self._set_start_node_and_heading(e_id_batch, 1, k_batch)
                    continue

                self._cur_node_col[e_id] = new_col
                self._cur_node_row[e_id] = new_row

                tar_yaw = math.atan2(self._cur_heading_dir[e_id, 1], self._cur_heading_dir[e_id, 0])
                single_yaw_axis = torch.tensor([[0., 0., 1.]], device=self.device)
                self._tar_rot[e_id] = quat_from_angle_axis(
                    torch.tensor([tar_yaw], device=self.device), single_yaw_axis)[0]

                local_xy = node_local_k[new_col, new_row]
                grid_xy_e = self._rebar_grid_center_pos[e_id, k]
                self._tar_pos[e_id, 0:2] = grid_xy_e + local_xy
                self._tar_pos[e_id, 2] = 0.1

        return






    # ==========================================================================================
    # 6.5 update task, rewards, observations. TASK LOGIC: RESET, UPDATE, OBSERVATION, REWARD
    # Everything that defines the rebar-tying task itself.
    # ==========================================================================================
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

        task_obs = compute_location_observations(root_states, tar_pos, pre_root_pos, self.dt, _tar_progress, task_on_work)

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

    def _compute_reward(self, actions):
        reach_body_pos = self._rigid_body_pos[:, self._reach_body_id, :]
        root_rot = self._humanoid_root_states[..., 3:7]
        root_pos = self._humanoid_root_states[..., 0:3]
        pre_root_pos=self._prev_root_pos
        #task_progress= self._tar_progress
        task_progress= self._tar_progress/self.task_duration

        task_on_work = self._task_on_work

        if self.debug:

            rwd = compute_reach_reward(reach_body_pos,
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
            rwd = compute_reach_reward(reach_body_pos,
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


# ==================================================================================================
# TORCH.JIT SCRIPT FUNCTIONS - OBSERVATIONS AND REWARDS
# Compiled helpers called from _compute_task_obs / _compute_reward.
# ==================================================================================================

@torch.jit.script
def  compute_location_observations(root_states, tar_pos, prev_root_pos, dt, tar_progress,task_on_work):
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
def compute_target_orientation_obs(root_rot, tar_quat):
    # type: (Tensor, Tensor) -> Tensor
    heading_rot = torch_utils.calc_heading_quat_inv(root_rot)

    forward = torch.zeros_like(root_rot[..., 0:3])
    forward[..., 0] = 1.0

    tar_forward_world = quat_rotate(tar_quat, forward)
    local_tar_dir = quat_rotate(heading_rot, tar_forward_world)

    return local_tar_dir[..., 0:2]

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


def compute_reach_reward(reach_body_pos, root_pos, prev_root_pos, root_rot,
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