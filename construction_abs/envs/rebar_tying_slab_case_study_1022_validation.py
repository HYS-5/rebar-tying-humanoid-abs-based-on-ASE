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

# validation / monitoring logs
import csv
import datetime
import sys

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


class rebar_tying_slab_casestudy_validation(humanoid_amp_task.HumanoidAMPTask):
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
        self.slab_xy = (0.5, 0.5)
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

        self.task_duration = 3.0  # (second) the mean
        self.random_task_duration = True  # False -> every node uses exactly task_duration, as before
        self.task_duration_var = 1.0  # variance (s�)


        self.task_renew_buff = 0.15  # seconds of buffer after task_duration before advancing to next node
        self.task_reach_dist = 0.15
        self.task_reach_dist = 0.30

        #self.forward_sign = 1
        # simulation parameters
        self._near_prob = 0.  # 0.5 #probability of generating task far or near
        self._back_prob = 0.  # probability of generating task on the back for far tasks

        #==============================
        # task sequence rules when NOT random tying (viewer runs)
        # ===========================================
        self.parallel_tying = True
        # (1) tie every node on the slab edges; interior nodes in a checkerboard (every second intersection)
        self.skip_alternate_interior_nodes = True
        self.interior_tie_parity = 0        # interior node (col, row) is tied when (col + row) % 2 == this value
        # (2) end the episode once every node to tie on the slab is finished (False: move on to the next slab)
        self.end_episode_on_slab_done = True
        # (3) non-parallel tying: at a row/column end, turn in two 90-deg steps (the node one cell over faces
        #     the step direction, the node after it faces back along the next row/column) instead of 180 deg at once
        self.turn_90_at_edge = True
        # (4) which sweep to use on each slab:
        #   "a"      : row by row      -- walk along x, step one row up (+y) at each end
        #   "b"      : column by column -- walk along y, step one column over (+x) at each end
        #   "random" : pick "a" or "b" at random for each slab (50 / 50)
        #   "facing" : old behaviour -- random among the directions the agent is not facing away from
        self.tying_sequence = "a"
        assert self.tying_sequence in ("a", "b", "random", "facing"), self.tying_sequence

        ####===========================================================
        # evaluation settings (steps = env steps, 1/30 s each at the default control rate)
        ####===========================================================
        self.episode_max_steps = 9000         # 60 s # steps per episode
        self.task_timeout_steps = 450         # 10 s # reset the episode if the current node task is not done within this many steps
        self.task_timeout_until = "finish"    # "finish": node tied (hold time completed) | "reach": hands reached the node
        self._max_episode_before_exit = 100  # stop the run after this many finished episodes (test mode only)
        self._max_tasks_before_exit = -1000    # stop the run once this many node tasks have been generated in total (test mode only)
        self.random_tying =False


        ####===========================================================
        # guardrails along every open floor edge (outer edge of the scaffold platform + floor openings)
        # Viewer only, like the slab/scaffold terrain they sit on (headless runs use a flat ground plane).
        # Dimensions: Quebec Construction Safety Code (S-2.1, r.4, s. 3.8.3), wooden guardrail.
        ####===========================================================
        self.build_guardrails = True
        self.guardrail_collision = True          # True: the agent physically bumps into them
        self.guardrail_height = 1.10             # top of top rail above the floor; code: 1.0 - 1.2 m
        self.guardrail_member_thick = 0.04       # lumber thickness, code: >= 40 mm (top rail, posts)
        self.guardrail_member_wide = 0.09        # lumber width, code: >= 90 mm (top rail, posts)
        self.guardrail_post_spacing_max = 1.8    # code: posts no more than 1.8 m apart
        self.guardrail_mid_rail_wide = 0.09      # code: >= 75 mm, at mid-height, inside the posts
        self.guardrail_toe_board_height = 0.09   # code: >= 90 mm, at floor level, inside the posts
        self.guardrail_toe_board_thick = 0.025
        self.guardrail_floor_z = 0.0             # surface of the slab/scaffold terrain
        self.guardrail_min_gap_fill = 0.6        # floor seams narrower than this (e.g. beam lines) are not treated as edges
        self.guardrail_min_edge_len = 0.3        # ignore open edges shorter than this
        self.guardrail_raster_res = 0.05         # resolution used to trace the floor outline
        self.guardrail_color = gymapi.Vec3(0.95, 0.75, 0.05)   # safety yellow
        self.guardrail_urdf_path = os.path.join(os.path.dirname(self.slab_visual_urdf_path),
                                                "generated_guardrails.urdf")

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
        # hold time of the current task node, per env (re-drawn in _reset_task for every new node)
        self._task_duration = torch.full([self.num_envs], self.task_duration, device=self.device, dtype=torch.float)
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
        # sweep axis, fixed for a whole slab: True = step along col (x), False = step along row (y).
        # Kept separate from the heading so the heading can turn 90 deg at the row/column ends.
        self._sweep_along_col = torch.ones([self.num_envs], device=self.device, dtype=torch.bool)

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

        ################################################################################################################
        # evaluation: episode length, per-task / per-episode counters, logs
        # base Humanoid resets when progress_buf >= max_episode_length - 1,
        # so +1 makes an episode exactly episode_max_steps long (overrides cfg["env"]["episodeLength"])
        self.max_episode_length = self.episode_max_steps + 1
        self._init_eval_logging(cfg)

        #define if it is headless
        if (not self.headless):
            self._build_marker_state_tensors()

        return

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

        # rule 2: set when every node to tie on the active slab is finished (non-random tying only)
        self._slab_done = torch.zeros([self.num_envs], device=self.device, dtype=torch.bool)
        if (not self.headless) and self.skip_alternate_interior_nodes:
            for k, node_local in enumerate(self._rebar_grid_node_local):
                nc, nr = node_local.shape[0], node_local.shape[1]
                print(f"[tying] {os.path.basename(self.rebar_grid_urdf_dirs[k])}: {nc} x {nr} nodes, "
                      f"{self._num_tie_nodes(nc, nr)} to tie")

        # ---- episode id, assigned when the episode STARTS; shared by the validation and monitoring logs ----
        self._ep_id = torch.zeros([self.num_envs], device=self.device, dtype=torch.long)
        self._next_ep_id = 0

        # bodies used for the posture angles in the monitoring log
        self._register_posture_bodies()

        self.logging = True
        self._eval_logging = self.debug and self.logging

        self.episode_counter = 0
        self._eval_totals = {"steps": 0, "nodes": 0, "tasks": 0, "comp_sum": 0,
                             "reach_sum": 0, "reach_cnt": 0, "falls": 0, "timeouts": 0,
                             "slabs_done": 0}
        self.episode_col_names = ["episode", "env_id", "episode_steps", "end_reason",
                                  "nodes_finished", "tasks_generated",
                                  "avg_completion_steps", "avg_reach_steps", "num_falls",
                                  "tying_sequence"]

        if self._eval_logging:
            self._run_args = cfg['args']
            today_str = datetime.datetime.now().strftime("%Y%m%d_%H%M")
            task_name = getattr(self._run_args, 'task', self.__class__.__name__)
            log_basename = f"{today_str}_{task_name}"

            ####-------------------------------------------------------
            # validation log: per-episode stats, per-task hold time, run summary
            ####-------------------------------------------------------
            self._log_output_dir = "construction_abs/ABS_output/Slab/validation_log"  # TUNE
            os.makedirs(self._log_output_dir, exist_ok=True)
            save_metadata_dir = "construction_abs/ABS_output/Slab/validation_log/megadata"
            os.makedirs(save_metadata_dir, exist_ok=True)

            self._episode_log_path = os.path.join(self._log_output_dir, f"{log_basename}_episode_log.csv")
            self._summary_log_path = os.path.join(self._log_output_dir, f"{log_basename}_summary.csv")
            self._task_duration_log_path = os.path.join(self._log_output_dir, f"{log_basename}_task_duration.csv")
            meta_data_record_path = os.path.join(save_metadata_dir, f"{log_basename}_episode_log.txt")

            with open(self._episode_log_path, "w", newline="") as f:
                csv.writer(f).writerow(self.episode_col_names)
            # ---- 2. hold time of every generated task node ----
            with open(self._task_duration_log_path, "w", newline="") as f:
                csv.writer(f).writerow(["episode", "env_id", "task_index", "slab", "node_col", "node_row",
                                        "task_duration_s"])
            self._task_duration_buffer = []
            with open(meta_data_record_path, "w", newline="") as f:
                f.write(str(self._run_args))
                f.write(f"\nepisode_max_steps={self.episode_max_steps}, task_timeout_steps={self.task_timeout_steps}, "
                        f"task_timeout_until={self.task_timeout_until}, episodes={self._max_episode_before_exit}, "
                        f"max_tasks={self._max_tasks_before_exit}, dt={self.dt}\n")

            ####-------------------------------------------------------
            # monitoring log: per-step posture angles + reward terms
            ####-------------------------------------------------------
            self._monitor_output_dir = "construction_abs/ABS_output/Slab/monitoring_log"  # TUNE
            os.makedirs(self._monitor_output_dir, exist_ok=True)
            monitor_metadata_dir = "construction_abs/ABS_output/Slab/monitoring_log/megadata"
            os.makedirs(monitor_metadata_dir, exist_ok=True)

            self._action_log_path = os.path.join(self._monitor_output_dir, f"{log_basename}_action_log.csv")
            monitor_meta_path = os.path.join(monitor_metadata_dir, f"{log_basename}_action_log.txt")

            self._action_monitor_env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
            self._action_log_flush_every = 200
            self._action_log_buffer = []
            self._pending_log_rows = {}   # holds this step's posture row until its reward is known
            self.print_monitor = False    # True: print one line per env per step (very slow for long runs)

            self.reward_col_names = ["total_reward", "vel_rwd", "reach_body_reward", "orient_rwd", "progress_reward"]
            self.body_angle_col_names = [f"{a}_{ax}_deg"
                                         for a in ["theta1", "theta2", "theta_trunk", "knee_r", "knee_l"]
                                         for ax in ["x", "y", "z"]]

            with open(self._action_log_path, "w", newline="") as f:
                csv.writer(f).writerow(["env_id", "episode no.", "step"]
                                       + self.body_angle_col_names + self.reward_col_names)
            with open(monitor_meta_path, "w", newline="") as f:
                f.write(str(self._run_args))

        print(f"[eval] episode = {self.episode_max_steps} steps ({self.episode_max_steps * self.dt:.1f} s) | "
              f"task timeout = {self.task_timeout_steps} steps ({self.task_timeout_steps * self.dt:.2f} s) "
              f"until '{self.task_timeout_until}' | stop after {self._max_episode_before_exit} episodes "
              f"or {self._max_tasks_before_exit} tasks")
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

        # guardrails along the open floor edges (viewer only, like the terrain they sit on)
        self._guardrail_handles = [None] * num_envs
        if (not self.headless) and self.build_guardrails:
            self._load_guardrail_asset()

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
            if self.build_guardrails:
                # must stay before the rebar-grid and obstacle actors: their state tensors
                # assume those are the last actors in each env
                self._build_guardrails(env_id, env_ptr)
        self._build_terrain_slab(env_id, env_ptr)
        self._build_slab_grid(env_id, env_ptr)
        self._build_obstacle(env_id, env_ptr)

        return

    # super overrides
    def pre_physics_step(self, actions):
        super().pre_physics_step(actions)
        if self._eval_logging:
            self._monitor_actions()   # posture angles at the start of this step
        self._prev_root_pos[:] = self._humanoid_root_states[..., 0:3]
        return

    # super overrides
    def _compute_reset(self):
        # base class: fall-based early termination + max episode length
        super()._compute_reset()
        fell = self._terminate_buf.bool().clone()   # base terminate flag = humanoid fell

        hit_max = self._ep_steps >= self.episode_max_steps

        if self.task_timeout_until == "reach":
            not_done = ~self._task_reached
        else:
            not_done = ~self._task_finished
        task_timeout = not_done & (self._task_steps > self.task_timeout_steps)

        slab_done = self._slab_done.clone()   # rule 2 (non-random tying): all nodes to tie on the slab are finished

        done = fell | hit_max | task_timeout | slab_done
        self.reset_buf[:] = torch.where(done, torch.ones_like(self.reset_buf), self.reset_buf)

        # logging happens at the end of post_physics_step, after amp_obs (and so the imitation reward)
        # for this step exists; amp_obs is built only after _compute_reset has run
        self._last_reset_flags = (fell, task_timeout, hit_max, slab_done)
        return

    def _is_tie_node(self, col, row, num_cols, num_rows):
        """Rule 1 (non-random tying): every node on the slab edges is tied; interior nodes are
        tied in a checkerboard, skipping every second intersection."""
        if not self.skip_alternate_interior_nodes:
            return True
        on_edge = col == 0 or row == 0 or col == num_cols - 1 or row == num_rows - 1
        return on_edge or (col + row) % 2 == self.interior_tie_parity

    def _num_tie_nodes(self, num_cols, num_rows):
        return sum(1 for c in range(num_cols) for r in range(num_rows)
                   if self._is_tie_node(c, r, num_cols, num_rows))

    # super overrides
    def post_physics_step(self):
        # count this step before the base class computes rewards / resets
        self._task_steps += 1
        self._ep_steps += 1

        super().post_physics_step()   # rewards, _compute_reset, then amp_obs (HumanoidAMP)

        if self._eval_logging:
            self._log_finished_episodes(*self._last_reset_flags)

            # ---- end criterion: total node tasks generated across the whole run ----
            in_progress = ~self._ep_logged
            total_tasks = self._eval_totals["tasks"] + int(self._ep_tasks_generated[in_progress].sum().item())
            if self._max_tasks_before_exit>0:
                if total_tasks > self._max_tasks_before_exit:
                    self._end_simulation("task_limit")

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

    # ===Guardrails
    # Every open edge of the walkable floor (slab panels + scaffold platform, i.e. the same
    # rectangles _create_ground_plane builds) gets a guardrail: posts, top rail, mid rail and
    # toe board, sized per Quebec's Construction Safety Code s. 3.8.3. The floor outline is
    # traced on a raster so openings (e.g. the crane/stair opening) are found automatically.
    # All members go into ONE generated URDF -> one fixed actor per env.
    def _walkable_floor_rects(self):
        """(x0, x1, y0, y1) world rectangles of the walkable floor.
        Mirrors the rectangles passed to create_platform_terrain in _create_ground_plane
        (keep the two in sync if the scaffold layout there changes)."""
        sx0, sy0 = self.slab_xy
        w = 1.5  # scaffolding_platform_width in _create_ground_plane
        rects = []
        for name, lx, ly, sx, sy in self.slab_boxes:
            cx, cy = sx0 + lx, sy0 + ly
            rects.append((cx - sx / 2.0, cx + sx / 2.0, cy - sy / 2.0, cy + sy / 2.0))

        def centered(cx, cy, ex, ey):
            return (cx - ex / 2.0, cx + ex / 2.0, cy - ey / 2.0, cy + ey / 2.0)

        dx = self.local_max_x - self.local_min_x
        dy = self.local_max_y - self.local_min_y
        rects.append(centered(dx / 2 + sx0, self.local_min_y + sy0 - w / 2, dx + w * 2, w))   # A5-10
        rects.append(centered(dx / 2 + sx0, self.local_max_y + sy0 + w / 2, dx + w * 2, w))   # D5-10
        rects.append(centered(self.local_min_x + sx0 - w / 2, dy / 2 + sy0, w, dy + w / 2))   # A5-D5
        rects.append(centered(self.local_max_x + sx0 + w / 2, dy / 2 + sy0, w, dy + w / 2))   # A10-D10
        return rects

    @staticmethod
    def _raster_dilate(a, r):
        out = a.copy()
        for k in range(1, r + 1):
            out[k:, :] |= a[:-k, :]
            out[:-k, :] |= a[k:, :]
        tmp = out.copy()
        for k in range(1, r + 1):
            out[:, k:] |= tmp[:, :-k]
            out[:, :-k] |= tmp[:, k:]
        return out

    def _compute_guardrail_segments(self):
        """Traces the open edges of the walkable floor.
        Returns a list of (axis, c, a0, a1, side): the edge lies on the line {axis-perpendicular
        coordinate = c}, runs from a0 to a1 along `axis` ('x' or 'y'), and the floor is on the
        `side` (+1 / -1) of the line."""
        rects = self._walkable_floor_rects()
        res = self.guardrail_raster_res
        r = int(math.ceil(self.guardrail_min_gap_fill / res / 2.0))
        pad = r + 3

        x_min = min(q[0] for q in rects) - pad * res
        y_min = min(q[2] for q in rects) - pad * res
        x_max = max(q[1] for q in rects) + pad * res
        y_max = max(q[3] for q in rects) + pad * res
        nx = int(math.ceil((x_max - x_min) / res))
        ny = int(math.ceil((y_max - y_min) / res))
        cx = x_min + (np.arange(nx) + 0.5) * res
        cy = y_min + (np.arange(ny) + 0.5) * res

        occ = np.zeros((nx, ny), dtype=bool)
        for (x0, x1, y0, y1) in rects:
            occ[np.ix_((cx >= x0) & (cx <= x1), (cy >= y0) & (cy <= y1))] = True

        # closing: fill seams between floor pieces narrower than guardrail_min_gap_fill
        occ = self._raster_dilate(occ, r)
        occ = ~self._raster_dilate(~occ, r)
        self._guardrail_occ = (occ, x_min, y_min, res)

        # exact rectangle edges, used to snap the raster lines back onto the real geometry
        x_edges = np.array(sorted({q[0] for q in rects} | {q[1] for q in rects}))
        y_edges = np.array(sorted({q[2] for q in rects} | {q[3] for q in rects}))

        def snap(v, edges):
            i = int(np.argmin(np.abs(edges - v)))
            return float(edges[i]) if abs(edges[i] - v) <= 1.01 * res else float(v)

        segments = []

        def add_runs(mask, side_arr, axis, c):
            idx = np.nonzero(mask)[0]
            if len(idx) == 0:
                return
            # split into runs of consecutive cells with the same floor side
            breaks = np.nonzero((np.diff(idx) != 1) | (np.diff(side_arr[idx]) != 0))[0]
            starts = np.concatenate([[0], breaks + 1])
            ends = np.concatenate([breaks, [len(idx) - 1]])
            for s0, s1 in zip(starts, ends):
                i0, i1 = idx[s0], idx[s1]
                if axis == 'x':
                    a0, a1 = x_min + i0 * res, x_min + (i1 + 1) * res
                    a0, a1, cc = snap(a0, x_edges), snap(a1, x_edges), snap(c, y_edges)
                else:
                    a0, a1 = y_min + i0 * res, y_min + (i1 + 1) * res
                    a0, a1, cc = snap(a0, y_edges), snap(a1, y_edges), snap(c, x_edges)
                if a1 - a0 >= self.guardrail_min_edge_len:
                    segments.append((axis, cc, a0, a1, int(side_arr[i0])))

        # edges running along x: between cell rows j and j+1
        for j in range(ny - 1):
            lo, hi = occ[:, j], occ[:, j + 1]
            add_runs(lo != hi, np.where(hi, 1, -1), 'x', y_min + (j + 1) * res)
        # edges running along y: between cell columns i and i+1
        for i in range(nx - 1):
            lo, hi = occ[i, :], occ[i + 1, :]
            add_runs(lo != hi, np.where(hi, 1, -1), 'y', x_min + (i + 1) * res)

        return segments

    def _is_floor(self, x, y):
        occ, x_min, y_min, res = self._guardrail_occ
        i, j = int((x - x_min) / res), int((y - y_min) / res)
        return 0 <= i < occ.shape[0] and 0 <= j < occ.shape[1] and bool(occ[i, j])

    def _guardrail_boxes(self, segments):
        """Turns edge segments into boxes (cx, cy, cz, sx, sy, sz, kind)."""
        t = self.guardrail_member_thick          # 40 mm
        d = self.guardrail_member_wide           # 90 mm, post depth across the edge
        H = self.guardrail_height
        z0 = self.guardrail_floor_z
        res = self.guardrail_raster_res
        boxes = []

        def box(axis, u_c, v_c, z_c, u_s, v_s, z_s, kind):
            if axis == 'x':
                boxes.append((u_c, v_c, z_c, u_s, v_s, z_s, kind))
            else:
                boxes.append((v_c, u_c, z_c, v_s, u_s, z_s, kind))

        for axis, c, a0, a1, side in segments:
            L = a1 - a0

            # at an inside (concave) corner the floor continues past the segment end, so the
            # rails are extended to meet the perpendicular guardrail without leaving a gap
            def concave(a_end, direction):
                probe_u = a_end + direction * res
                probe_v = c + side * res
                return self._is_floor(probe_u, probe_v) if axis == 'x' else self._is_floor(probe_v, probe_u)

            ext0 = 1.0 if concave(a0, -1) else 0.0
            ext1 = 1.0 if concave(a1, +1) else 0.0

            def rail(depth_from_edge, thick, z_c, z_s, kind):
                e0, e1 = ext0 * (depth_from_edge + thick / 2.0), ext1 * (depth_from_edge + thick / 2.0)
                u0, u1 = a0 - e0, a1 + e1
                box(axis, (u0 + u1) / 2.0, c + side * depth_from_edge, z_c, u1 - u0, thick, z_s, kind)

            # posts: 40 mm along the edge x 90 mm across, outer face flush with the edge,
            # evenly spaced and no more than guardrail_post_spacing_max apart
            n_gaps = max(1, int(math.ceil((L - t) / self.guardrail_post_spacing_max)))
            post_h = H - t                                   # top rail rests on the posts
            for u in np.linspace(a0 + t / 2.0, a1 - t / 2.0, n_gaps + 1):
                box(axis, float(u), c + side * d / 2.0, z0 + post_h / 2.0, t, d, post_h, "post")

            # top rail: 40 x 90 mm laid flat on the posts, top surface at guardrail_height
            rail(d / 2.0, d, z0 + H - t / 2.0, t, "top_rail")
            # mid rail: 40 mm thick x guardrail_mid_rail_wide tall, inside the posts, at mid-height
            rail(d + t / 2.0, t, z0 + H / 2.0, self.guardrail_mid_rail_wide, "mid_rail")
            # toe board: guardrail_toe_board_height tall, inside the posts, at floor level
            tb, tt = self.guardrail_toe_board_height, self.guardrail_toe_board_thick
            rail(d + tt / 2.0, tt, z0 + tb / 2.0, tb, "toe_board")
        return boxes

    def _write_guardrail_urdf(self, boxes):
        lines = ['<?xml version="1.0"?>',
                 '<robot name="guardrails">',
                 '  <link name="guardrails">',
                 '    <inertial><origin xyz="0 0 0"/><mass value="1.0"/>'
                 '<inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial>']
        for k, (cx, cy, cz, sx, sy, sz, kind) in enumerate(boxes):
            geom = (f'<origin xyz="{cx:.4f} {cy:.4f} {cz:.4f}" rpy="0 0 0"/>'
                    f'<geometry><box size="{sx:.4f} {sy:.4f} {sz:.4f}"/></geometry>')
            lines.append(f'    <visual name="{kind}_{k}">{geom}</visual>')
            if self.guardrail_collision:
                lines.append(f'    <collision name="{kind}_{k}">{geom}</collision>')
        lines += ['  </link>', '</robot>']
        with open(self.guardrail_urdf_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        return

    def _write_guardrail_plan_svg(self, boxes, path):
        """Top-view sketch of the floor and the guardrails, for checking the layout."""
        rects = self._walkable_floor_rects()
        x0 = min(q[0] for q in rects) - 1.0
        x1 = max(q[1] for q in rects) + 1.0
        y0 = min(q[2] for q in rects) - 1.0
        y1 = max(q[3] for q in rects) + 1.0
        s = 40.0  # px per metre
        W, Hh = (x1 - x0) * s, (y1 - y0) * s

        def X(v): return (v - x0) * s
        def Y(v): return (y1 - v) * s   # flip so +y points up

        out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.0f}" height="{Hh:.0f}" '
               f'viewBox="0 0 {W:.0f} {Hh:.0f}"><rect width="100%" height="100%" fill="#222"/>']
        for (a, b, c, d) in rects:
            out.append(f'<rect x="{X(a):.1f}" y="{Y(d):.1f}" width="{(b - a) * s:.1f}" '
                       f'height="{(d - c) * s:.1f}" fill="#bbb" stroke="#888" stroke-width="1"/>')
        colors = {"post": "#000", "top_rail": "#f2c00d", "mid_rail": "#f2c00d", "toe_board": "#e06000"}
        for (cx, cy, cz, sx, sy, sz, kind) in boxes:
            if kind == "mid_rail":
                continue
            out.append(f'<rect x="{X(cx - sx / 2):.1f}" y="{Y(cy + sy / 2):.1f}" width="{max(sx * s, 1):.1f}" '
                       f'height="{max(sy * s, 1):.1f}" fill="{colors[kind]}"/>')
        out.append(f'<circle cx="{X(0):.1f}" cy="{Y(0):.1f}" r="6" fill="#3c3"/>')   # agent spawn
        out.append('</svg>')
        with open(path, "w") as f:
            f.write("\n".join(out))
        return

    def _check_guardrail_clearance(self, boxes):
        """Warn if a rebar-grid node or the agent's spawn point sits inside / right next to a guardrail."""
        margin = 0.15
        foot = np.array([(cx - sx / 2 - margin, cx + sx / 2 + margin, cy - sy / 2 - margin, cy + sy / 2 + margin)
                         for (cx, cy, cz, sx, sy, sz, kind) in boxes])

        def blocked(pts):
            px, py = pts[:, 0:1], pts[:, 1:2]
            return np.any((px >= foot[:, 0]) & (px <= foot[:, 1]) & (py >= foot[:, 2]) & (py <= foot[:, 3]), axis=1)

        for k, node_local in enumerate(self._rebar_grid_node_local):
            pts = node_local.reshape(-1, 2).cpu().numpy() + np.array(self._rebar_grid_world_centers_world[k])
            hit = blocked(pts)
            if hit.any():
                print(f"[guardrail] WARNING: {int(hit.sum())} node(s) of {os.path.basename(self.rebar_grid_urdf_dirs[k])} "
                      f"are within {margin} m of a guardrail, e.g. {np.round(pts[hit][0], 3).tolist()}")
        if blocked(np.array([[0.0, 0.0]])).any():
            print("[guardrail] WARNING: the agent's spawn point (0, 0) is within "
                  f"{margin} m of a guardrail")
        return

    def _load_guardrail_asset(self):
        segments = self._compute_guardrail_segments()
        boxes = self._guardrail_boxes(segments)
        self._write_guardrail_urdf(boxes)
        plan_path = os.path.splitext(self.guardrail_urdf_path)[0] + "_plan.svg"
        self._write_guardrail_plan_svg(boxes, plan_path)
        self._check_guardrail_clearance(boxes)

        total_len = sum(a1 - a0 for (_, _, a0, a1, _) in segments)
        n_posts = sum(1 for b in boxes if b[-1] == "post")
        print(f"[guardrail] {len(segments)} open edges, {total_len:.1f} m of guardrail, {n_posts} posts | "
              f"top rail {self.guardrail_height} m, mid rail {self.guardrail_height / 2:.2f} m, "
              f"toe board {self.guardrail_toe_board_height} m, post spacing <= {self.guardrail_post_spacing_max} m")
        print(f"[guardrail] URDF: {self.guardrail_urdf_path}")
        print(f"[guardrail] plan view: {plan_path}")

        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.disable_gravity = True
        asset_root, asset_file = os.path.split(self.guardrail_urdf_path)
        self._guardrail_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        return

    def _build_guardrails(self, env_id, env_ptr):
        col_group = env_id
        col_filter = 0  # collides with the humanoid when guardrail_collision=True (URDF has collision shapes)
        segmentation_id = 0

        pose = gymapi.Transform()   # member positions are already in world/env coordinates
        handle = self.gym.create_actor(env_ptr, self._guardrail_asset, pose,
                                       f"guardrails_{env_id}", col_group, col_filter, segmentation_id)
        self.gym.set_rigid_body_color(env_ptr, handle, 0, gymapi.MESH_VISUAL, self.guardrail_color)
        self._guardrail_handles[env_id] = handle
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

        random_tying = self.random_tying

        if sys_reset_env:
            self._slab_done[env_ids] = False
            self._reset_task_sys(env_ids, n, random_tying)
            self._reset_episode_eval(env_ids, n)   # new episode: clear the evaluation counters
        else:
            self._reset_task_renew(env_ids, random_tying)
            # envs whose slab was just finished get no new task; they end the episode instead
            env_ids = env_ids[~self._slab_done[env_ids]]
            n = len(env_ids)
            if n == 0:
                return

        # ---- a new node task has been generated ----
        self._task_duration[env_ids] = self._sample_task_duration(n)
        self._task_steps[env_ids] = 0
        self._task_reached[env_ids] = False
        self._task_finished[env_ids] = False
        self._ep_tasks_generated[env_ids] += 1
        if self._eval_logging:
            self._log_task_durations(env_ids)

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

        # rule 4: choose the sweep explicitly ("a" = walk along x, "b" = walk along y)
        if self.tying_sequence != "facing":
            if self.tying_sequence == "a":
                walk_along_x = torch.ones([n], device=self.device, dtype=torch.bool)
            elif self.tying_sequence == "b":
                walk_along_x = torch.zeros([n], device=self.device, dtype=torch.bool)
            else:   # "random"
                walk_along_x = torch.rand([n], device=self.device) < 0.5
            sgn = sign_values.float()
            x_dir = torch.stack([sgn, torch.zeros_like(sgn)], dim=-1)
            y_dir = torch.stack([torch.zeros_like(sgn), sgn], dim=-1)
            # the heading points along the walk (non-parallel tying) or across it (parallel tying)
            head_along_x = ~walk_along_x if self.parallel_tying else walk_along_x
            chosen_dir = torch.where(head_along_x.unsqueeze(-1), x_dir, y_dir)

        self._cur_heading_dir[env_ids] = chosen_dir

        # sweep axis for this slab (same rule as before): parallel tying steps across the heading,
        # non-parallel tying steps along it
        heading_along_x = chosen_dir[..., 0].abs() > 0.5
        self._sweep_along_col[env_ids] = ~heading_along_x if self.parallel_tying else heading_along_x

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
            env_ids_t = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            grid_active_idx = env_ids_t % self.num_rebar_grid  # [n]
            #grid_active_idx = torch.randint(0, self.num_rebar_grid, [n], device=self.device)  # [n]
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

                # keep stepping along the sweep until the next node that has to be tied
                # (rule 1: every edge node, interior nodes in a checkerboard), or until the
                # sweep runs off the grid
                while True:
                    forward_axis = 'col' if bool(self._sweep_along_col[e_id]) else 'row'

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
                        if not self.turn_90_at_edge:
                            if at_edge:
                                self._cur_heading_dir[e_id] = -self._cur_heading_dir[e_id]   # old: 180 deg at once
                        elif at_edge:
                            # first 90 deg: face the step onto the next row/column
                            step = (0.0, float(perp_sign_e)) if forward_axis == 'col' else (float(perp_sign_e), 0.0)
                            self._cur_heading_dir[e_id, 0], self._cur_heading_dir[e_id, 1] = step
                        else:
                            # along the row/column: face the walking direction (after a turn node this is
                            # the second 90 deg)
                            fs = float(self.forward_sign[e_id])
                            step = (fs, 0.0) if forward_axis == 'col' else (0.0, fs)
                            self._cur_heading_dir[e_id, 0], self._cur_heading_dir[e_id, 1] = step

                    if not (0 <= new_col < num_cols_k and 0 <= new_row < num_rows_k):
                        break   # sweep finished
                    if self._is_tie_node(new_col, new_row, num_cols_k, num_rows_k):
                        break   # next node to tie
                    cur_col, cur_row = new_col, new_row   # skipped interior node: keep sweeping

                if not (0 <= new_col < num_cols_k and 0 <= new_row < num_rows_k) and self.end_episode_on_slab_done:
                    # rule 2: every node to tie on this slab is finished -> end the episode
                    # (the target stays on the last tied node until the reset)
                    self._slab_done[e_id] = True
                    continue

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
    def _sample_task_duration(self, n):
        """Hold time for n new task nodes: normal(mean=task_duration, variance=task_duration_var),
        truncated to > 0 by re-drawing the non-positive samples."""
        if not self.random_task_duration:
            return torch.full([n], self.task_duration, device=self.device, dtype=torch.float)
        std = math.sqrt(self.task_duration_var)
        dur = torch.randn([n], device=self.device) * std + self.task_duration
        for _ in range(100):  # re-draw only the samples that are <= 0
            bad = dur <= 0.0
            if not bool(bad.any()):
                break
            dur[bad] = torch.randn([int(bad.sum())], device=self.device) * std + self.task_duration
        return torch.clamp(dur, min=1.0)  # the duration should be higher than 1.0s

    def _update_task(self):
        #max_timer_dura = self.task_duration + self.task_renew_buff + 0.001
        #task_finish_mask = self._tar_progress >= self.task_duration
        max_timer_dura = self._task_duration + self.task_renew_buff + 0.001  # [N]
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

        #newly_finished = (self._tar_progress >= self.task_duration) & (~self._task_finished)
        newly_finished = (self._tar_progress >= self._task_duration) & (~self._task_finished)
        self._task_finished |= newly_finished
        self._ep_nodes_finished += newly_finished.long()
        self._ep_completion_steps_sum += torch.where(newly_finished, self._task_steps, zero_steps)

        if (not self.headless):
            for env_id, env_ptr in enumerate(self.envs):
                marker_handle = self._marker_handles[env_id]
                #if (self._tar_progress[env_id] >= self.task_duration):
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

    def _compute_task_obs(self, env_ids=None):
        reach_distance = self.task_reach_dist

        if (env_ids is None):
            root_states = self._humanoid_root_states
            tar_pos = self._tar_pos
            tar_rot = self._tar_rot
            reach_body_pos=self._rigid_body_pos[:, self._reach_body_id, :]
            #_tar_progress=self._tar_progress
            #_tar_progress=self._tar_progress/self.task_duration
            _tar_progress = self._tar_progress / self._task_duration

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
            #_tar_progress=self._tar_progress[env_ids]/self.task_duration
            _tar_progress = self._tar_progress[env_ids] / self._task_duration[env_ids]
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
        #task_progress= self._tar_progress/self.task_duration
        task_progress = self._tar_progress / self._task_duration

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

        if self._eval_logging:
            self._monitor_rewards(rwd)   # completes this step's monitoring row
        return

    # ==========================================================================================
    # 7. EVALUATION: VALIDATION LOG + MONITORING LOG
    # Active only in test mode (self.debug) with self.logging = True.
    # ==========================================================================================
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

    def _log_task_durations(self, env_ids):
        """One row per newly generated task node: episode, task index within the episode, node, hold time."""
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        cols = torch.stack([self._ep_id[env_ids],
                            self._ep_tasks_generated[env_ids],          # already counts this task -> 1-based
                            self._rebar_grid_active_idx[env_ids],
                            self._cur_node_col[env_ids],
                            self._cur_node_row[env_ids]], dim=-1).cpu().tolist()
        durs = self._task_duration[env_ids].cpu().tolist()
        for env_id, (ep, t_idx, k, c, r), d in zip(env_ids.tolist(), cols, durs):
            slab = self._rebar_grid_name_from_path(self.rebar_grid_urdf_dirs[k])
            self._task_duration_buffer.append([ep, env_id, t_idx, slab, c, r, round(d, 4)])
        # written to the CSV at the end of every episode (_write_episode_rows) and at the end of the run
        return

    def _flush_task_duration_log(self):
        if len(self._task_duration_buffer) == 0:
            return
        with open(self._task_duration_log_path, "a", newline="") as fh:
            csv.writer(fh).writerows(self._task_duration_buffer)
        self._task_duration_buffer = []
        return

    def _log_finished_episodes(self, fell, task_timeout, hit_max, slab_done):
        """Write one CSV row per env whose episode ended this step."""
        new_done = self.reset_buf.bool() & (~self._ep_logged)
        ids = new_done.nonzero(as_tuple=False).flatten().tolist()
        if len(ids) == 0:
            return

        # don't log past the episode budget
        ids = ids[:max(self._max_episode_before_exit - self.episode_counter, 0)]

        flags = torch.stack([fell.long(), task_timeout.long(), hit_max.long(), slab_done.long(),
                             self._task_finished.long()], dim=-1).cpu().tolist()
        reasons, falls, timeouts, drop_last = [], [], [], []
        for env_id in ids:
            f, to, mx, sd, cur_done = flags[env_id]
            # episode cut off by the step limit: the unfinished node in progress is not counted as generated
            drop_last.append(bool(mx) and not f and not to and not sd and not cur_done)
            if f:
                reasons.append("fall")
            elif sd:
                reasons.append("slab_done")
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

        rows = []
        for i, (env_id, reason, f, to, drop, s) in enumerate(zip(ids, reasons, falls, timeouts, drop_last, stats)):
            steps, nodes, tasks, comp_sum, reach_sum, reach_cnt = s
            if drop:
                tasks = max(tasks - 1, 0)

            avg_comp = round(comp_sum / nodes, 2) if nodes > 0 else ""
            avg_reach = round(reach_sum / reach_cnt, 2) if reach_cnt > 0 else ""

            self.episode_counter += 1          # number of finished episodes (used for the stop criterion)
            ep = ep_ids[i]
            # sweep used on the (last) slab of this episode; empty for random tying (headless)
            seq = "" if self.headless else ("a" if bool(self._sweep_along_col[env_id]) else "b")
            rows.append([ep, env_id, steps, reason,
                         nodes, tasks, avg_comp, avg_reach, f, seq])

            t = self._eval_totals
            t["steps"] += steps
            t["nodes"] += nodes
            t["tasks"] += tasks
            t["comp_sum"] += comp_sum
            t["reach_sum"] += reach_sum
            t["reach_cnt"] += reach_cnt
            t["falls"] += f
            t["timeouts"] += to
            t["slabs_done"] += int(reason == "slab_done")

            print(f"[episode {ep} | {self.episode_counter}/{self._max_episode_before_exit} finished] env {env_id} | "
                  f"end: {reason} after {steps} steps | nodes tied {nodes}/{tasks} generated | "
                  f"avg completion steps {avg_comp} | falls {f} | "
                  f"run total tasks {t['tasks']}/{self._max_tasks_before_exit}")

        with open(self._episode_log_path, "a", newline="") as fh:
            csv.writer(fh).writerows(rows)
        # task hold times of the episode(s) that just ended
        self._flush_task_duration_log()
        return

    def _end_simulation(self, stop_reason):
        """Write the summary CSV, print it, flush the monitoring log, and exit.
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
            ("num_slabs_done", t["slabs_done"]),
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


# --------------------------------------------------------------------------------------------------
# posture angles for the monitoring log (same as the wall-tying env)
# --------------------------------------------------------------------------------------------------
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