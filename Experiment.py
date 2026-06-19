import json
import time
from enum import Enum
import numpy as np
from matplotlib.sankey import RIGHT

from environment import Environment

from kinematics import UR5e_PARAMS, UR5e_without_camera_PARAMS, Transform
from planners import RRT_STAR
from building_blocks import BuildingBlocks3D
from visualizer import Visualize_UR

import inverse_kinematics

from environment import LocationType


def log(msg,dir=None):
    written_log = f"STEP: {msg}"
    print(written_log)
    dir_path = r"./outputs/"
    with open(dir_path + 'output.txt', 'a') as file:
        file.write(f"{written_log}\n")


class Gripper(str, Enum):
    OPEN = "OPEN",
    CLOSE = "CLOSE"
    STAY = "STAY"


def update_environment(env, active_arm, static_arm_conf, cubes_positions):
    env.set_active_arm(active_arm)
    env.update_obstacles(cubes_positions, static_arm_conf)


class Experiment:
    def __init__(self, cubes=None):
        # environment params
        self.cubes = cubes
        self.right_arm_base_delta = 0  # deviation from the first link 0 angle
        self.left_arm_base_delta = 0  # deviation from the first link 0 angle
        self.right_arm_meeting_safety = None
        self.left_arm_meeting_safety = None

        # tunable params
        self.max_itr = 1000
        self.max_step_size = 0.2
        self.goal_bias = 0.2
        self.resolution = 0.1
        # start confs
        self.right_arm_home = np.deg2rad([0, -90, 0, -90, 0, 0])
        self.left_arm_home = np.deg2rad([0, -90, 0, -90, 0, 0])
        # result dict
        self.experiment_result = []
        self.visual=True

    def push_step_info_into_single_cube_passing_data(self, description, active_id, command, static_conf, path, cubes,
                                                     gripper_pre, gripper_post):
        self.experiment_result[-1]["description"].append(description)
        self.experiment_result[-1]["active_id"].append(active_id)
        self.experiment_result[-1]["command"].append(command)
        self.experiment_result[-1]["static"].append(static_conf)
        self.experiment_result[-1]["path"].append(path)
        self.experiment_result[-1]["cubes"].append(cubes)
        self.experiment_result[-1]["gripper_pre"].append(gripper_pre)
        self.experiment_result[-1]["gripper_post"].append(gripper_post)

    def plan_single_arm(self, planner, start_conf, goal_conf, description, active_id, command, static_arm_conf,
                        cubes_real,
                        gripper_pre, gripper_post):
        path=None
        for j in range(3):
            if j>0:
                repeated= True
            else:
                repeated=False
            results = planner.find_path(start_conf=start_conf,
                                           goal_conf=goal_conf,
                                           manipulator=active_id,repeated=repeated)
            if results:
                path, cost=results[0],results[1]
                break

        if path is None:
            print("no path found")
        # create the arm plan
        self.push_step_info_into_single_cube_passing_data(description,
                                                          active_id,
                                                          command,
                                                          static_arm_conf.tolist(),
                                                          [path_element.tolist() for path_element in path],
                                                          [list(cube) for cube in cubes_real],
                                                          gripper_pre,
                                                          gripper_post)
        return path

    def plan_single_cube_passing(self, cube_i, cubes,
                                 left_arm_start, right_arm_start,
                                 env, bb_left, bb_right, planner_left, planner_right, left_arm_transform,
                                 right_arm_transform, ):
        # add a new step entry
        single_cube_passing_info = {
            "description": [],  # text to be displayed on the animation
            "active_id": [],  # active arm id
            "command": [],
            "static": [],  # static arm conf
            "path": [],  # active arm path
            "cubes": [],  # coordinates of cubes on the board at the given timestep
            "gripper_pre": [],  # active arm pre path gripper action (OPEN/CLOSE/STAY)
            "gripper_post": []  # active arm pre path gripper action (OPEN/CLOSE/STAY)
        }
        self.experiment_result.append(single_cube_passing_info)
        ###############################################################################
        # set variables
        description = "right_arm => [start -> cube pickup], left_arm static"
        active_arm = LocationType.RIGHT
        # start planning
        log(msg=description, dir=r"./outputs/")

        #################################################################################
        #                                                                               #
        #   #######  #######      ######   #######      #######                         #
        #      #     #     #      #     #  #     #     #       #                        #
        #      #     #     #      #     #  #     #             #                        #
        #      #     #     #      #     #  #     #       ######                         #
        #      #     #     #      #     #  #     #      #                               #
        #      #     #     #      #     #  #     #      #                               #
        #      #     #######      ######   #######      ########                        #
        #                                                                               #
        #################################################################################

        t1 = time.time()
        #computing the configuration above the 1st cube
        cube_pos = np.array(cubes[cube_i])
        h_above = 0.14
        cube_approach_pos = cube_pos + np.array([0, 0, h_above])
        cube_approach_orient = self.get_top_down_rpy(right_arm_transform)

        # TODO 2: find a conf for the arm to get the correct cube
        #compute conf from position and orientation closest to the former conf right_arm_start
        cube_approach = self.find_configuration(cube_approach_pos, cube_approach_orient, right_arm_transform,
                                                LocationType.RIGHT, bb_right, inverse_kinematics.DH_matrix_UR5e,
                                                right_arm_start)

        # plan the path
        self.plan_single_arm(planner_right, right_arm_start, cube_approach, description, active_arm, "move",
                             left_arm_start, cubes, Gripper.OPEN, Gripper.STAY)

        t2=time.time()
        log(msg="planning time - right arm: starting pose to cube approach pose: {}".format((t2-t1)))
        t1=time.time()
        ###############################################################################

        self.push_step_info_into_single_cube_passing_data("picking up a cube: go down",
                                                          LocationType.RIGHT,
                                                          "movel",
                                                          list(self.left_arm_home),
                                                          [0, 0, -0.14],
                                                          [],
                                                          Gripper.STAY,
                                                          Gripper.CLOSE)
        t2 = time.time()
        log(msg="planning time - right arm: grasping the cube: {}".format((t2 - t1)))
        #################################################################################
        #                                                                               #
        #   #######  #######      ######   #######      #######                         #
        #      #     #     #      #     #  #     #     #       #                        #
        #      #     #     #      #     #  #     #             #                        #
        #      #     #     #      #     #  #     #       ######                         #
        #      #     #     #      #     #  #     #             #                        #
        #      #     #     #      #     #  #     #     #       #                        #
        #      #     #######      ######   #######      #######                         #
        #                                                                               #
        #################################################################################
        t1=time.time()
        # RA lift cube in zone A
        self.push_step_info_into_single_cube_passing_data(
            "RA lifts cube", LocationType.RIGHT, "movel",
            list(left_arm_start), [0, 0, h_above],
            [], Gripper.STAY, Gripper.STAY
        )
        t2 = time.time()
        log(msg="planning time - right arm: lifting the cube: {}".format((t2 - t1)))
        t1 = time.time()

        # set variable
        description = "right_arm => [start -> meeting point], right_arm static"
        active_arm = LocationType.RIGHT
        # start planning
        log(msg=description, dir=r"./outputs/")

        # RA moves to meeting point
        self.path_RA_cube_to_meet = self.plan_single_arm(planner_right, cube_approach, self.right_arm_meeting_conf,
                                                         description, active_arm, "move",
                                                         left_arm_start, [], Gripper.STAY, Gripper.STAY)

        t2 = time.time()
        log(msg="planning time - right arm: path from cube approach position to the meeting point: {}".format((t2 - t1)))
        t1 = time.time()

        # set variables
        description = "left_arm => [cube pickup -> meeting point], right_arm static"
        active_arm = LocationType.LEFT
        # start planning
        log(msg=description, dir=r"./outputs/")

        # RB moves to meeting point
        self.plan_single_arm(
            planner_left, left_arm_start, self.left_arm_meeting_conf,
            description, active_arm, "move",
            self.right_arm_meeting_conf, [], Gripper.STAY, Gripper.OPEN
        )

        t2 = time.time()
        log(msg="planning time - left arm: path from left arm starting point to meeting point: {}".format((t2 - t1)))
        t1 = time.time()

        # handhover
        handover_vector = [0, -0.08, 0]

        # RB grasps cube at meeting point
        self.push_step_info_into_single_cube_passing_data(
            "passing the cube.", LocationType.LEFT, "movel",
            list(self.right_arm_meeting_conf), handover_vector,
            [], Gripper.STAY, Gripper.CLOSE  # RB closes gripper
        )

        t2 = time.time()
        log(msg="planning time - left arm: grasping the cube from right robot: {}".format((t2 - t1)))
        t1 = time.time()

        # RA opens gripper to release cube
        self.push_step_info_into_single_cube_passing_data(
            "passing the cube.", LocationType.RIGHT, "movel",
            list(self.left_arm_meeting_conf), [0, 0, 0],
            [], Gripper.STAY, Gripper.OPEN  # RA opens gripper
        )

        t2 = time.time()
        log(msg="planning time - right arm: oppening the gripper: {}".format((t2 - t1)))
        t1 = time.time()

        # RA opens gripper to release cube
        self.push_step_info_into_single_cube_passing_data(
            "passing the cube.", LocationType.RIGHT, "movel",
            list(self.left_arm_meeting_conf), [0, 0.1, 0],
            [], Gripper.STAY, Gripper.STAY  # RA opens gripper
        )

        t2 = time.time()
        log(msg="planning time - right arm: going backwards from meeting point: {}".format((t2 - t1)))
        t1 = time.time()

        # set variables
        description = "left_arm => [meeting point -> zone B], right_arm static"
        active_arm = LocationType.LEFT
        # start planning
        log(msg=description, dir=r"./outputs/")

        # RB moves cube to Zone B
        #calcualte position to appoach in the center of zone B world position
        #define position and orientation
        zone_b_bounds = env.cube_areas[LocationType.LEFT]
        zone_b_center_x = (zone_b_bounds[0][0] + zone_b_bounds[1][0]) / 2.0
        zone_b_center_y = (zone_b_bounds[0][1] + zone_b_bounds[1][1]) / 2.0
        zone_b_z = h_above
        zone_B_orient = self.get_top_down_rpy(left_arm_transform)

        zone_B_pos = np.array([zone_b_center_x, zone_b_center_y, zone_b_z])

        #compute conf from position and orientation closest to the former conf left_arm_meeting_conf
        zone_B_conf = self.find_configuration(zone_B_pos, zone_B_orient, left_arm_transform,
                                                LocationType.LEFT, bb_left, inverse_kinematics.DH_matrix_UR5e,
                                                self.left_arm_meeting_conf)


        #plan path from left meeting point to zone B
        self.plan_single_arm(
            planner_left, self.left_arm_meeting_conf, zone_B_conf,
            description, active_arm, "move",
            self.right_arm_meeting_conf, [], Gripper.STAY, Gripper.STAY
        )

        t2 = time.time()
        log(msg="planning time - left arm: path from meeting point to zone B: {}".format((t2 - t1)))
        t1 = time.time()

        # RB places cube in zone B
        self.push_step_info_into_single_cube_passing_data(
            "RB releases cube", LocationType.LEFT, "movel",
            list(self.right_arm_meeting_conf), [0, 0, -0.14],
            [], Gripper.STAY, Gripper.OPEN
        )

        t2 = time.time()
        log(msg="planning time - left arm: putting the cube in zone B down: {}".format((t2 - t1)))
        t1 = time.time()

        # arms end positions
        right_arm_end_conf = self.right_arm_meeting_conf
        left_arm_end_conf = zone_B_conf

        return left_arm_end_conf, right_arm_end_conf  # TODO 3: return left and right end position, so it can be the start position for the next interation.

    def plan_experiment(self):
        start_time = time.time()

        exp_id = 2
        ur_params_right = UR5e_PARAMS(inflation_factor=1.0)
        ur_params_left = UR5e_without_camera_PARAMS(inflation_factor=1.0)

        env = Environment(ur_params=ur_params_right)
        right_arm_rotation = [0, 0, -np.pi / 2]
        left_arm_rotation = [0, 0, np.pi / 2]
        transform_right_arm = Transform(ur_params=ur_params_right,
                                        ur_location=env.arm_base_location[LocationType.RIGHT],
                                        ur_rotation=right_arm_rotation)
        transform_left_arm = Transform(ur_params=ur_params_left, ur_location=env.arm_base_location[LocationType.LEFT],
                                       ur_rotation=left_arm_rotation)

        env.arm_transforms[LocationType.RIGHT] = transform_right_arm
        env.arm_transforms[LocationType.LEFT] = transform_left_arm

        bb_right = BuildingBlocks3D(
            transform=transform_right_arm,
            ur_params=ur_params_right,
            env=env,
            resolution=self.resolution,
            p_bias=self.goal_bias
        )

        bb_left = BuildingBlocks3D(
            transform=transform_left_arm,
            ur_params=ur_params_left,
            env=env,
            resolution=self.resolution,
            p_bias=self.goal_bias
        )

        rrt_star_planner_right = RRT_STAR(max_step_size=self.max_step_size,
                                          max_itr=self.max_itr,
                                          bb=bb_right)

        rrt_star_planner_left = RRT_STAR(max_step_size=self.max_step_size,
                                         max_itr=self.max_itr,
                                         bb=bb_left,)
        if self.visual:
            visualizer = Visualize_UR(ur_params_right, env=env, transform_right_arm=transform_right_arm,
                                      transform_left_arm=transform_left_arm)
        # cubes
        if self.cubes is None:
            self.cubes = self.get_cubes_for_experiment(exp_id, env)

        log(msg="calculate meeting point for the test.", dir=r"./outputs/")
        ################################################################################
        #                                                                               #
        #   #######  #######      ######   #######        #                             #
        #      #     #     #      #     #  #     #       ##                             #
        #      #     #     #      #     #  #     #      # #                             #
        #      #     #     #      #     #  #     #        #                             #
        #      #     #     #      #     #  #     #        #                             #
        #      #     #     #      #     #  #     #        #                             #
        #      #     #######      ######   #######      #####                           #
        #                                                                               #
        #################################################################################
        # TODO 1
        try:
            self.right_arm_meeting_conf, self.left_arm_meeting_conf = self.compute_meeting_config(
                RA_conf=self.right_arm_home,
                RB_conf=self.left_arm_home,
                transform_RA=transform_right_arm,
                transform_RB=transform_left_arm,
                building_block_RA=bb_right,
                building_block_RB=bb_left,
                DH_RA=ur_params_right.ur_DH,
                DH_RB=ur_params_left.ur_DH,
            )
            log(f"Meeting point found. RA: {self.right_arm_meeting_conf}, RB: {self.left_arm_meeting_conf}",
                dir=r"./outputs/")
        except ValueError as e:
            log(f"Error finding meeting point: {e}", dir=r"./outputs/")
            raise e

        log(msg="start planning the experiment.", dir=r"./outputs/")
        left_arm_start = self.left_arm_home
        right_arm_start = self.right_arm_home
        for i in range(len(self.cubes)):
            left_arm_start, right_arm_start = self.plan_single_cube_passing(i, self.cubes, left_arm_start,
                                                                            right_arm_start, env, bb_left, bb_right,
                                                                            rrt_star_planner_left,
                                                                            rrt_star_planner_right, transform_left_arm,
                                                                            transform_right_arm)

        t2 = time.time()
        print(f"It took t={t2 - start_time} seconds")
        # save the experiment to data:
        # Serializing json
        json_object = json.dumps(self.experiment_result, indent=4)
        # Writing to sample.json
        dir_path = r"./outputs/"
        with open(dir_path + "plan.json", "w") as outfile:
            outfile.write(json_object)
        if self.visual:
            # show the experiment then export it to a GIF
            visualizer.show_all_experiment(dir_path + "plan.json")

            visualizer.animate_by_pngs()

    def get_cubes_for_experiment(self, experiment_id, env):
        """
        Generates a list of initial cube positions for a specific experiment scenario.

        This method defines a 0.4m x 0.4m workspace grid and places cubes at specific
        coordinates based on the provided experiment ID. The coordinates are in world frame.

        Args:
            experiment_id (int): The identifier for the experiment scenario.
                - 1: A single cube scenario.
                - 2: A two-cube scenario.
            env (Environment): The environment object containing base offsets.

        Returns:
            list: A list of lists, where each inner list contains the [x, y, z]
                  coordinates of a cube. The z-coordinate is set to half the
                  cube's side length (0.02m) to place it on the surface.
        """
        cube_side = 0.04
        cubes = []
        offset = env.cube_area_corner[LocationType.RIGHT]
        if experiment_id == 1:
            x_min = 0.0
            x_max = 0.4
            y_min = 0.0
            y_max = 0.4
            dx = x_max - x_min
            dy = y_max - y_min
            x_slice = dx / 4.0
            y_slice = dy / 2.0
            # row 1: cube 1
            pos = np.array([x_min + 0.5 * x_slice, y_min + 0.5 * y_slice, cube_side / 2.0])
            cubes.append((pos + offset).tolist())
        elif experiment_id == 2:
            x_min = 0.0
            x_max = 0.4
            y_min = 0.0
            y_max = 0.4
            dx = x_max - x_min
            dy = y_max - y_min
            x_slice = dx / 4.0
            y_slice = dy / 2.0
            # row 1: cube 1
            pos1 = np.array([x_min + 0.5 * x_slice, y_min + 1.5 * y_slice, cube_side / 2.0])
            cubes.append((pos1 + offset).tolist())
            # row 1: cube 2
            pos2 = np.array([x_min + 0.5 * x_slice, y_min + 0.5 * y_slice, cube_side / 2.0])
            cubes.append((pos2 + offset).tolist())
        return cubes



    def rotation_matrix_to_rpy(self, R):
        """
        help function to extract rpy from rotation matrix
        """
        sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
        singular = sy < 1e-6

        if not singular:
            roll = np.arctan2(R[2, 1], R[2, 2])
            pitch = np.arctan2(-R[2, 0], sy)
            yaw = np.arctan2(R[1, 0], R[0, 0])
        else:
            roll = np.arctan2(-R[1, 2], R[1, 1])
            pitch = np.arctan2(-R[2, 0], sy)
            yaw = 0

        return np.array([roll, pitch, yaw])

    def compute_meeting_config(self,
                               RA_conf, RB_conf,
                               transform_RA, transform_RB,
                               building_block_RA, building_block_RB,
                               DH_RA, DH_RB,):

        # initiation
        DH_RA_Z = np.array(DH_RA)
        DH_RB_Z = np.array(DH_RB)

        DH_RA = inverse_kinematics.DH_matrix_UR5e
        DH_RB = inverse_kinematics.DH_matrix_UR5e

        T_RA_start_local = inverse_kinematics.forward_kinematic_solution(DH_RA_Z, RA_conf)
        T_RB_start_local = inverse_kinematics.forward_kinematic_solution(DH_RB_Z, RB_conf)

        T_RA_start_world = transform_RA.base_transform @ T_RA_start_local
        T_RB_start_world = transform_RB.base_transform @ T_RB_start_local

        start_pos_RA = T_RA_start_world[:3, 3]
        start_pos_RB = T_RB_start_world[:3, 3]

        center_z = max(min(start_pos_RA[2], start_pos_RB[2]), 0.3)

        # base locations in world frame
        base_RA_pos = transform_RA.base_transform[:3, 3]
        base_RB_pos = transform_RB.base_transform[:3, 3]

        #  meeting point center in world frame
        center_x = (base_RA_pos[0] + base_RB_pos[0]) / 2.0
        center_y = (base_RA_pos[1] + base_RB_pos[1]) / 2.0
        # center_z=0.45

        # search parameters
        x_offsets = [0, 0.05, -0.05, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3]
        y_offsets = [0, 0.05, -0.05, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3]
        z_offsets = [0, 0.05, -0.05, 0.1, 0.2, 0.3]

        diff=base_RB_pos-base_RA_pos
        if abs(diff[0]) > abs(diff[1]):
            direction_RA = np.array([np.sign(diff[0]), 0, 0])
        else:
            direction_RA = np.array([0, np.sign(diff[1]), 0])
        direction_RB = -direction_RA

        self.orientation_strategies = [
            {
                "name": "face-to-face",
                "RA_RPY": self.get_handshake_rpy(direction_RA,-np.pi/2),
                "RB_RPY": self.get_handshake_rpy(direction_RB)
            }
        ]
        print("orientation_strategies",self.orientation_strategies)

        log(f"searching meeting point", dir=r"./outputs/")

        for x_off in x_offsets:
            for y_off in y_offsets:
                for z_off in z_offsets:

                    meet_x = center_x + x_off
                    meet_y = center_y + y_off
                    meet_z = center_z + z_off

                    # gap to prevent collision
                    offset = 0.05
                    #caclulate the world poisitions for both robots at the meeting point
                    if base_RA_pos[0] > base_RB_pos[0]:
                        M_RA = np.array([meet_x + offset, meet_y, meet_z])
                        M_RB = np.array([meet_x - offset, meet_y, meet_z])
                    else:
                        M_RA = np.array([meet_x - offset, meet_y, meet_z])
                        M_RB = np.array([meet_x + offset, meet_y, meet_z])

                    #caclulate meeting point configuration for robot right -RA
                    ra_closest = self.find_configuration(M_RA, self.orientation_strategies[0]["RA_RPY"],
                                                            transform_RA,
                                                            LocationType.RIGHT, building_block_RA,
                                                            DH_RA,
                                                            RA_conf)
                    #caclulate meeting point configuration for robot left -RB
                    rb_closest = self.find_configuration(M_RB, self.orientation_strategies[0]["RB_RPY"],
                                                         transform_RB,
                                                         LocationType.LEFT, building_block_RB,
                                                         DH_RB,
                                                         RB_conf)

                    if ra_closest is not None and rb_closest is not None:
                            log(f"success: found meeting point", dir=r"./outputs/")
                            self.right_meeting_xy = M_RA
                            self.left_meeting_xy = M_RB
                            print("M_RA",M_RA)
                            print("M_RB",M_RB)
                            return ra_closest, rb_closest



        raise ValueError("Could not find collision-free meeting point after exhaustive grid search.")

    def get_handshake_rpy(self,approach_vec, twist_angle=0):
        """
        builds a rotation matrix where:
        Z (approach) = points at the other robot
        Y (up)       = points at world Z
        X            =  side vector
        """
        z_axis = approach_vec

        world_up = np.array([0, 0, 1])

        # Calculate X
        x_axis = np.cross(world_up, z_axis)
        if np.linalg.norm(x_axis) < 1e-6:
            x_axis = np.array([1, 0, 0])
        x_axis = x_axis / np.linalg.norm(x_axis)

        # Recalculate Y
        y_axis = np.cross(z_axis, x_axis)
        y_axis = y_axis / np.linalg.norm(y_axis)

        # caclaulate rotation Matrix
        R = np.eye(3)
        R[:3, 0] = x_axis
        R[:3, 1] = y_axis
        R[:3, 2] = z_axis

        if twist_angle != 0:
            c, s = np.cos(twist_angle), np.sin(twist_angle)
            R_twist = np.array([
                [c, -s, 0],
                [s, c, 0],
                [0, 0, 1]
            ])
            R_final = R @ R_twist
        else:
            R_final = R

        # getting rpy
        return self.rotation_matrix_to_rpy(R_final)

    def get_top_down_rpy(self, transform_obj, yaw_offset=0):
        """
        Calculates a top down orientation from robot to cube i
        """
        # get the rotation matrix
        R_base = transform_obj.get_base_orientation_in_world()


        R_flip = np.array([
            [1, 0, 0],
            [0, -1, 0],
            [0, 0, -1]
        ])

        # apply the flip to the base orientation
        R_target = R_base @ R_flip

        # apply yaw offset
        if yaw_offset != 0:
            c, s = np.cos(yaw_offset), np.sin(yaw_offset)
            R_yaw = np.array([
                [c, -s, 0],
                [s, c, 0],
                [0, 0, 1]
            ])
            R_target = R_target @ R_yaw

        return self.rotation_matrix_to_rpy(R_target)

    def normalize_angle(self, angle):
        """
        Normalizes an angle to the range [-pi, pi].
        """
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle

    def normalize_conf(self, conf):
        """
        Normalizes an entire configuration (list of angles).
        """
        return np.array([self.normalize_angle(a) for a in conf])

    def find_configuration(self, position, orientation, transform, activate_id, bb, DH, former_config):
        "the function take the robot parameters, current config, and target world position and orientation and return the target configuration"
        # use inverse kinematics to calculate the configurations
        IK_solutions = inverse_kinematics.inverse_kinematic_solution(
            DH,
            transform.get_base_to_tool_transform(position, orientation)
        )

        if len(IK_solutions) == 0:
            print("no solution")
            raise ValueError("Could not find IK solution")

        # normalize the configurations
        norm_sols = [self.normalize_conf(sol) for sol in IK_solutions]
        # take the valid configurations
        confs = bb.validate_IK_solutions(norm_sols,
                                         transform.get_base_to_tool_transform(position, orientation),
                                         activate_id)
        final_conf = self.find_closest_config(confs, bb, former_config)

        return final_conf

    def find_closest_config(self, confs, bb, former_config):
        "the function found the closest configuration the former config from a list of configurations"
        min_dis = np.inf
        ra_closest = None
        for i, conf in enumerate(confs):
            dis_potantial = bb.compute_distance(former_config, conf)
            if min_dis > dis_potantial:
                min_dis = dis_potantial
                ra_closest = conf
        return ra_closest


## Part 2 - Research Task  ##

    def plan_experiment_optimised(self):
        start_time = time.time()

        exp_id = 2
        ur_params_right = UR5e_PARAMS(inflation_factor=1.0)
        ur_params_left = UR5e_without_camera_PARAMS(inflation_factor=1.0)

        env = Environment(ur_params=ur_params_right)

        right_arm_rotation = [0, 0, -np.pi / 2]
        left_arm_rotation = [0, 0, np.pi / 2]
        transform_right_arm = Transform(ur_params=ur_params_right,
                                        ur_location=env.arm_base_location[LocationType.RIGHT],
                                        ur_rotation=right_arm_rotation)
        transform_left_arm = Transform(ur_params=ur_params_left, ur_location=env.arm_base_location[LocationType.LEFT],
                                       ur_rotation=left_arm_rotation)

        env.arm_transforms[LocationType.RIGHT] = transform_right_arm
        env.arm_transforms[LocationType.LEFT] = transform_left_arm

        bb_right = BuildingBlocks3D(
            transform=transform_right_arm,
            ur_params=ur_params_right,
            env=env,
            resolution=self.resolution,
            p_bias=self.goal_bias
        )

        bb_left = BuildingBlocks3D(
            transform=transform_left_arm,
            ur_params=ur_params_left,
            env=env,
            resolution=self.resolution,
            p_bias=self.goal_bias
        )

        rrt_star_planner_right = RRT_STAR(max_step_size=self.max_step_size,
                                          max_itr=self.max_itr,
                                          bb=bb_right)

        rrt_star_planner_left = RRT_STAR(max_step_size=self.max_step_size,
                                         max_itr=self.max_itr,
                                         bb=bb_left)
        if self.visual:
            visualizer = Visualize_UR(ur_params_right, env=env, transform_right_arm=transform_right_arm,
                                      transform_left_arm=transform_left_arm)
        # cubes
        if self.cubes is None:
            self.cubes = self.get_cubes_for_experiment(exp_id, env)

        log(msg="calculate meeting point for the test.", dir=r"./outputs/")
        ################################################################################

        # computing the meeting point
        try:
            self.right_arm_meeting_conf, self.left_arm_meeting_conf = self.compute_meeting_config(
                RA_conf=self.right_arm_home,
                RB_conf=self.left_arm_home,
                transform_RA=transform_right_arm,
                transform_RB=transform_left_arm,
                building_block_RA=bb_right,
                building_block_RB=bb_left,
                DH_RA=ur_params_right.ur_DH,
                DH_RB=ur_params_left.ur_DH,

            )
            log(f"Meeting point found. RA: {self.right_arm_meeting_conf}, RB: {self.left_arm_meeting_conf}",
                dir=r"./outputs/")
        except ValueError as e:
            log(f"Error finding meeting point: {e}", dir=r"./outputs/")
            raise e
        #define walls
        env.wall_x_right = self.left_meeting_xy[0]
        env.wall_x_left = self.right_meeting_xy[0]
        print("the env wal x:", env.wall_x_right)

        log(msg="start planning the experiment.", dir=r"./outputs/")
        left_arm_start = self.left_arm_home
        right_arm_start = self.right_arm_home
        for i in range(len(self.cubes)):
            #if first cube plan paths
            if i == 0:
                left_arm_start, right_arm_start = self.plan_first_cube_passing_optomised(i, self.cubes, left_arm_start,
                                                                                         right_arm_start, env, bb_left,
                                                                                         bb_right,
                                                                                         rrt_star_planner_left,
                                                                                         rrt_star_planner_right,
                                                                                         transform_left_arm,
                                                                                         transform_right_arm)
            else:
                left_arm_start, right_arm_start = self.plan_single_cube_passing_optomised(i, self.cubes, left_arm_start,
                                                                                          right_arm_start, env, bb_left,
                                                                                          bb_right,
                                                                                          rrt_star_planner_left,
                                                                                          rrt_star_planner_right,
                                                                                          transform_left_arm,
                                                                                          transform_right_arm)

        t2 = time.time()
        print(f"It took t={t2 - start_time} seconds")
        # save the experiment to data:
        # Serializing json
        json_object = json.dumps(self.experiment_result, indent=4)
        # Writing to sample.json
        dir_path = r"./outputs/"
        with open(dir_path + "plan.json", "w") as outfile:
            outfile.write(json_object)
        if self.visual:
            # show the experiment then export it to a GIF
            visualizer.show_all_experiment(dir_path + "plan.json")

            visualizer.animate_by_pngs()


    def plan_first_cube_passing_optomised(self, cube_i, cubes,
                                          left_arm_start, right_arm_start,
                                          env, bb_left, bb_right, planner_left, planner_right, left_arm_transform,
                                          right_arm_transform, ):
        # add a new step entry
        single_cube_passing_info = {
            "description": [],  # text to be displayed on the animation
            "active_id": [],  # active arm id
            "command": [],
            "static": [],  # static arm conf
            "path": [],  # active arm path
            "cubes": [],  # coordinates of cubes on the board at the given timestep
            "gripper_pre": [],  # active arm pre path gripper action (OPEN/CLOSE/STAY)
            "gripper_post": []  # active arm pre path gripper action (OPEN/CLOSE/STAY)
        }
        self.experiment_result.append(single_cube_passing_info)
        ###############################################################################
        t1=time.time()
        # set variables
        description = "right_arm => [start -> cube pickup], left_arm static"
        active_arm = LocationType.RIGHT
        # start planning
        log(msg=description, dir=r"./outputs/")

        #computing configuration for approach position above the 1st cube
        #compute the world position and orientation
        cube_pos = np.array(cubes[cube_i])
        h_above = 0.14
        cube_approach_pos = cube_pos + np.array([0, 0, h_above])
        cube_approach_orient = self.get_top_down_rpy(right_arm_transform)
        cube_approach = self.find_configuration(cube_approach_pos, cube_approach_orient, right_arm_transform,
                                                       LocationType.RIGHT, bb_right, inverse_kinematics.DH_matrix_UR5e,
                                                       right_arm_start)

        self.RA_cube=cube_approach

        # plan the path from the right starting pose to cube approach
        self.plan_single_arm(planner_right, right_arm_start, cube_approach, description, active_arm,
                                                "move",
                                                left_arm_start, cubes, Gripper.OPEN, Gripper.STAY)
        t2 = time.time()
        log(msg="planning time - right arm: starting pose to 1st cube approach pose: {}".format((t2 - t1)))
        t1 = time.time()

        ###############################################################################
        #RA go down and grasp the cube
        self.push_step_info_into_single_cube_passing_data("picking up a cube: go down",
                                                          LocationType.RIGHT,
                                                          "movel",
                                                          list(self.left_arm_home),
                                                          [0, 0, -0.14],
                                                          [],
                                                          Gripper.STAY,
                                                          Gripper.CLOSE)

        t2 = time.time()
        log(msg="planning time - right arm: picking up a cube, going down: {}".format((t2 - t1)))
        t1 = time.time()

        # RA lift the 1st cube
        self.push_step_info_into_single_cube_passing_data(
            "RA lifts cube", LocationType.RIGHT, "movel",
            list(left_arm_start), [0, 0, h_above],
            cubes, Gripper.STAY, Gripper.STAY
        )
        t2 = time.time()
        log(msg="planning time - right arm: picking up a cube, going up: {}".format((t2 - t1)))
        t1 = time.time()

        #planning right arm from cube to wall
        #wall activate for dual planning
        env.wall = True
        #define wall positions
        wall_pos_A = [env.wall_x_right + 0.1, self.right_meeting_xy[1], self.right_meeting_xy[2]]
        wall_pos_B = [env.wall_x_left - 0.1, self.left_meeting_xy[1], self.left_meeting_xy[2]]

        #calculate wall A orientation
        wall_orient_A=self.orientation_strategies[0]["RA_RPY"]
        #caclulate from position and orientation the target conf of the robot to the wall so it will be the closest to self.RA_cube
        self.RA_cube_to_wall=self.find_configuration(wall_pos_A, wall_orient_A, right_arm_transform,
                                              LocationType.RIGHT, bb_right, inverse_kinematics.DH_matrix_UR5e,
                                              self.RA_cube)


        #planning the path from cube approach to right wall - 3 trys
        results=None
        for j in range(3):
            if j>0:
                #use same tree as before - rmax step size 0.1
                repeated=True
                planner_right.max_step_size = 0.1
            else:
                repeated=False
            #find path
            results = planner_right.find_path(start_conf=cube_approach,
                                              goal_conf=self.RA_cube_to_wall,
                                              manipulator=LocationType.RIGHT,repeated=repeated)
            if results is not None:
                #if more than 1 try return to regular max step size
                if j>0:
                    planner_right.max_tep_size = self.max_step_size
                break
            if results is None:
                print("no path found")
        self.path_RA_cube_to_wall = results[0]

        t2 = time.time()
        log(msg="planning time - right arm: dual planning 1st cube approach to right wall: {}".format((t2 - t1)))
        t1 = time.time()

        #calculating path from left starting point to wall
        #finding configuration to wall
        wall_orient_B = self.orientation_strategies[0]["RB_RPY"]
        self.RB_cube_to_wall = self.find_configuration(wall_pos_B, wall_orient_B, left_arm_transform, LocationType.LEFT,
                                               bb_left,
                                               inverse_kinematics.DH_matrix_UR5e, left_arm_start)

        results=None
        for j in range(3):
            if j>0:
                repeated=True
                planner_left.max_step_size=0.1
            else:
                repeated=False
            results = planner_left.find_path(start_conf=left_arm_start,
                                             goal_conf=self.RB_cube_to_wall,
                                             manipulator=LocationType.LEFT,repeated=repeated)
            if results is not None:
                if j > 0:
                    planner_left.max_step_size = self.max_step_size
                break
            if results is None:
                print("no path found")

        self.path_RB_start_to_wall = results[0]
        t2 = time.time()
        log(msg="planning time - left arm: dual planning starting pose left arm to left wall: {}".format((t2 - t1)))

        # saving paths in plan.json
        # set variables
        description = "right_arm => [cube i -> meeting A], left_arm: [cube i => meeting B]"
        log(msg=description, dir=r"./outputs/")
        #save plan if we want to visualize or not
        if self.visual:
            active_arm = [LocationType.RIGHT, LocationType.LEFT]
            # start planning
            self.path_single_arm(description, active_arm, "move",
                                 None, cubes, [Gripper.STAY, Gripper.STAY], [Gripper.STAY, Gripper.OPEN], True,
                                 self.path_RA_cube_to_wall, self.path_RB_start_to_wall)
        else:

            self.path_single_arm(description, LocationType.RIGHT, "move",
                                 list(left_arm_start), cubes, Gripper.STAY, Gripper.STAY, False,
                                 self.path_RA_cube_to_wall)

            self.path_single_arm(description, LocationType.LEFT, "move",
                                 list(self.RA_cube_to_wall), cubes,  Gripper.STAY,  Gripper.OPEN, False,
                                self.path_RB_start_to_wall)

        #wall false for handover
        env.wall = False
        t1 = time.time()
        # handhover
        handover_vector = [0, -0.08, 0]

        # RB grasps cube at meeting point
        self.push_step_info_into_single_cube_passing_data(
            "passing the cube", LocationType.LEFT, "movel",
            list(self.right_arm_meeting_conf), handover_vector,
            [], Gripper.STAY, Gripper.CLOSE  # RB closes gripper
        )
        t2 = time.time()
        log(msg="planning time - left arm: left arm going forward and grasping the cube: {}".format((t2 - t1)))
        t1 = time.time()
        # RA opens gripper to release cube
        self.push_step_info_into_single_cube_passing_data(
            "passing the cube", LocationType.RIGHT, "movel",
            list(self.left_arm_meeting_conf), [0, 0, 0],
            [], Gripper.STAY, Gripper.OPEN  # RA opens gripper
        )
        t2 = time.time()
        log(msg="planning time - right arm: opening gripper: {}".format((t2 - t1)))
        t1 = time.time()
        # RA opens gripper to release cube
        self.push_step_info_into_single_cube_passing_data(
            "passing the cube", LocationType.RIGHT, "movel",
            list(self.left_arm_meeting_conf), [0, 0.1, 0],
            [], Gripper.STAY, Gripper.STAY  # RA opens gripper
        )
        t2 = time.time()
        log(msg="planning time - right arm: going backwards - away from the cube: {}".format((t2 - t1)))
        t1 = time.time()

        #wall true for dual arm planning
        env.wall = True
        # set variables
        description = "left_arm => [meeting point -> zone B], right_arm:[meeting point -> zone A]"
        active_arm = LocationType.LEFT
        # start planning
        log(msg=description, dir=r"./outputs/")

        #deining the position and orientation above zone B
        #zone B bounds
        zone_b_bounds = env.cube_areas[LocationType.LEFT]
        #middle of zone B
        zone_b_center_x = (zone_b_bounds[0][0] + zone_b_bounds[1][0]) / 2.0
        zone_b_center_y = (zone_b_bounds[0][1] + zone_b_bounds[1][1]) / 2.0
        #above
        zone_b_z = h_above

        zone_B_pos = np.array([zone_b_center_x, zone_b_center_y, zone_b_z])
        zone_B_orient = self.get_top_down_rpy(left_arm_transform)

        #find configuration above zone B from position and orientation and former position
        self.RB_cube=self.find_configuration(zone_B_pos, zone_B_orient, left_arm_transform, LocationType.LEFT, bb_left,
                                              inverse_kinematics.DH_matrix_UR5e, self.RB_cube_to_wall)


        #tring to fins a path 3 times
        for j in range(3):
            if j>0:
                #use same tree in planner
                repeated=True
                #fix the max step to 0.1
                planner_left.max_step_size=0.1
            else:
                repeated=False
            #plan the path
            results = planner_left.find_path(start_conf=self.RB_cube_to_wall,
                                                                     goal_conf=self.RB_cube,
                                                                     manipulator=LocationType.LEFT,repeated=repeated)
            if results is not None:
                if j>0:
                    planner_right.max_step_size=self.max_step_size
                break
        self.path_RB_wall_to_cube, cost=results[0],results[1]
        #check if path exists
        if self.path_RB_wall_to_cube is None:
            print("no path found")
        t2 = time.time()
        log(msg="planning time - left arm: move from wall to left zone: {}".format((t2 - t1)))
        t2=time.time()

        #if last cube move only left robot
        if cube_i >= len(cubes) - 1:
            # RB moves cube to Zone B
            env.wall = False
            self.path_single_arm(
                description, active_arm, "move",
                list(self.RA_cube_to_wall), cubes, Gripper.STAY, Gripper.STAY, dual=False,
                pathB=self.path_RB_wall_to_cube
            )

            # RB places cube in zone B
            self.push_step_info_into_single_cube_passing_data(
                "RB releases cube", LocationType.LEFT, "movel",
                list(self.RA_cube_to_wall), [0, 0, -0.14],
                cubes, Gripper.STAY, Gripper.OPEN
            )
            t2 = time.time()
            log(msg="planning time - left arm: put cube down: {}".format((t2 - t1)))

        else:
            t2=time.time()
            #flip path to wall to 1st cube - caching
            self.path_RA_wall_to_cube = np.flip(self.path_RA_cube_to_wall, axis=0)
            t2 = time.time()
            log(msg="planning time - right arm: path from wall to next cube: {}".format((t2 - t1)))
            t1 = time.time()
            # flip path to zone B to wall - caching
            self.path_RB_cube_to_wall = np.flip(self.path_RB_wall_to_cube, axis=0)
            t2 = time.time()
            log(msg="planning time - left arm: planning zone B to wall: {}".format((t2 - t1)))

            #saving paths in plan.json
            env.wall = True
            description = "left_arm => [meeting point -> zone B], right_arm ==> [metting point-> zone A]"
            log(msg=description, dir=r"./outputs/")
            #if wanting to visualize or not plan saving
            if self.visual:
                active_arm = [LocationType.RIGHT, LocationType.LEFT]
                self.path_single_arm(
                    description, active_arm, "move",
                    None, cubes, [Gripper.STAY, Gripper.STAY], [Gripper.STAY, Gripper.STAY], dual=True,
                    pathA=self.path_RA_wall_to_cube,
                    pathB=self.path_RB_wall_to_cube
                )

            else:
                self.path_single_arm(
                    description, LocationType.RIGHT, "move",
                    list(self.RB_cube_to_wall), cubes, Gripper.STAY, Gripper.STAY, dual=False,
                    pathA=self.path_RA_wall_to_cube
                )

                self.path_single_arm(
                    description, LocationType.LEFT, "move",
                    list(self.RA_cube), cubes, Gripper.STAY, Gripper.STAY, dual=False,
                    pathB=self.path_RB_wall_to_cube
                )

            t1 = time.time()
            # RB places cube in zone B
            self.push_step_info_into_single_cube_passing_data(
                "RB releases cube", LocationType.LEFT, "movel",
                cube_approach.tolist(), [0, 0, -0.14],
                cubes, Gripper.STAY, Gripper.OPEN
            )
            t2 = time.time()
            log(msg="planning time - left arm: put cube down: {}".format((t2 - t1)))

        self.RA_cube = list(cube_approach)
        left_arm_end_conf = self.RB_cube
        right_arm_end_conf = self.RA_cube

        return left_arm_end_conf, right_arm_end_conf  # return left and right end position, so it can be the start position for the next interation.




    def plan_single_cube_passing_optomised(self, cube_i, cubes,
                                           left_arm_start, right_arm_start,
                                           env, bb_left, bb_right, planner_left, planner_right, left_arm_transform,
                                           right_arm_transform, ):
        # add a new step entry
        single_cube_passing_info = {
            "description": [],  # text to be displayed on the animation
            "active_id": [],  # active arm id
            "command": [],
            "static": [],  # static arm conf
            "path": [],  # active arm path
            "cubes": [],  # coordinates of cubes on the board at the given timestep
            "gripper_pre": [],  # active arm pre path gripper action (OPEN/CLOSE/STAY)
            "gripper_post": []  # active arm pre path gripper action (OPEN/CLOSE/STAY)
        }
        self.experiment_result.append(single_cube_passing_info)
        ###############################################################################

        t1 = time.time()
        # set variables
        description = "right_arm => [start -> cube pickup], left_arm static"
        active_arm = LocationType.RIGHT
        # start planning
        log(msg=description, dir=r"./outputs/")

        #calculating configuration above the current cube
        #calculate position and orientation above current cube
        cube_pos = np.array(cubes[cube_i])
        h_above = 0.14
        cube_approach_pos = cube_pos + np.array([0, 0, h_above])
        cube_approach_orient = self.get_top_down_rpy(right_arm_transform)

        #find the cube approach config from target orientation and position
        cube_approach=self.find_configuration(cube_approach_pos, cube_approach_orient, right_arm_transform, LocationType.RIGHT, bb_right, inverse_kinematics.DH_matrix_UR5e, right_arm_start)


        # plan the path from the 1st cube (right starting point) to the current cube
        start_to_cube_RA = self.plan_single_arm(planner_right, right_arm_start, cube_approach, description, active_arm,
                                                "move",
                                                left_arm_start, cubes, Gripper.OPEN, Gripper.STAY)
        t2 = time.time()
        log(msg="planning time - right arm: path from 1st cube approach position to the current cube approach position: {}".format((t2 - t1)))
        t1 = time.time()

        #flip the path
        cube_to_start_RA = np.flip(start_to_cube_RA, axis=0)

        ###############################################################################

        self.push_step_info_into_single_cube_passing_data("picking up a cube: go down",
                                                          LocationType.RIGHT,
                                                          "movel",
                                                          list(self.left_arm_home),
                                                          [0, 0, -0.14],
                                                          [],
                                                          Gripper.STAY,
                                                          Gripper.CLOSE)
        t2 = time.time()
        log(msg="planning time - right arm: picking up the cube - going down: {}".format((t2 - t1)))
        t1 = time.time()

        # RA lift cube in cube i
        self.push_step_info_into_single_cube_passing_data(
            "RA lifts cube", LocationType.RIGHT, "movel",
            list(left_arm_start), [0, 0, h_above],
            cubes, Gripper.STAY, Gripper.STAY
        )

        t2 = time.time()
        log(msg="planning time - right arm: picking up the cube - going up: {}".format((t2 - t1)))
        t1 = time.time()

        #save plan to json - this time planning is only saving path
        # set variables
        description = "right_arm => [cube i -> meeting A], left_arm => [cube =>meeting B]"
        log(msg=description, dir=r"./outputs/")
        path_to_wall_ra = list(cube_to_start_RA[:-1]) + list(self.path_RA_cube_to_wall)
        # if wanting to visualize or not plan saving
        if self.visual:
            active_arm = [LocationType.RIGHT, LocationType.LEFT]
            self.path_single_arm(description, active_arm, "move",
                                 None, cubes, [Gripper.STAY, Gripper.STAY], [Gripper.STAY, Gripper.OPEN], True,
                                 path_to_wall_ra, self.path_RB_cube_to_wall)
        else:
            self.path_single_arm(description, LocationType.RIGHT, "move",
                                 list(left_arm_start), cubes, Gripper.STAY, Gripper.STAY, False,
                                 path_to_wall_ra)

            self.path_single_arm(description, LocationType.LEFT, "move",
                                 list(self.RA_cube_to_wall), cubes, Gripper.STAY,  Gripper.OPEN, False,
                                 self.path_RB_cube_to_wall)

        t2 = time.time()
        log(msg="planning time - right arm: dual path for right_arm => [cube i -> meeting A]: {}".format((t2 - t1)))
        log(msg="planning time - left arm: dual path for left_arm => [cube =>meeting B]: {}".format((t2 - t1)))
        t1 = time.time()

        #wall false when handhover
        env.wall = False
        # handhover
        handover_vector = [0, -0.08, 0]

        # RB grasps cube at meeting point
        self.push_step_info_into_single_cube_passing_data(
            "passing the cube", LocationType.LEFT, "movel",
            list(self.right_arm_meeting_conf), handover_vector,
            [], Gripper.STAY, Gripper.CLOSE  # RB closes gripper
        )
        t2 = time.time()
        log(msg="planning time - left arm: going forward and grasping the cube from right robot: {}".format((t2 - t1)))
        t1 = time.time()
        # RA opens gripper to release cube
        self.push_step_info_into_single_cube_passing_data(
            "passing the cube", LocationType.RIGHT, "movel",
            list(self.left_arm_meeting_conf), [0, 0, 0],
            [], Gripper.STAY, Gripper.OPEN  # RA opens gripper
        )
        t2 = time.time()
        log(msg="planning time - right arm: openning gripper: {}".format(
            (t2 - t1)))
        t1 = time.time()
        # RA opens gripper to release cube
        self.push_step_info_into_single_cube_passing_data(
            "passing the cube", LocationType.RIGHT, "movel",
            list(self.left_arm_meeting_conf), [0, 0.1, 0],
            [], Gripper.STAY, Gripper.STAY  # RA opens gripper
        )
        t2 = time.time()
        log(msg="planning time - right arm: going backwards from left robot: {}".format((t2 - t1)))
        t1 = time.time()

        #if last cube move only the left arm robot
        if cube_i >= len(cubes) - 1:
            # set variables
            description = "left_arm => [meeting point -> zone B], right_arm static"
            active_arm = LocationType.LEFT
            # start planning
            log(msg=description, dir=r"./outputs/")
            env.wall = False
            # RB moves cube to Zone B
            self.path_single_arm(
                description, active_arm, "move",
                list(self.RA_cube_to_wall), cubes, Gripper.STAY, Gripper.STAY, dual=False,
                pathB=self.path_RB_wall_to_cube
            )
            t2 = time.time()
            log(msg="planning time - left arm: going from wall to zone B: {}".format(
                (t2 - t1)))
            t1 = time.time()

            right_arm_end_conf = self.right_arm_meeting_conf

        else:

            env.wall = True
            # RB moves cube to Zone B
            description = "left_arm => [wall  -> zone B], right_arm ==> [wall-> zone A]"
            log(msg=description, dir=r"./outputs/")
            if self.visual:
                active_arm = [LocationType.RIGHT, LocationType.LEFT]
                self.path_single_arm(
                    description, active_arm, "move",
                    None, cubes, [Gripper.STAY, Gripper.STAY], [Gripper.STAY, Gripper.STAY], dual=True,
                    pathA=self.path_RA_wall_to_cube, pathB=self.path_RB_wall_to_cube
                )
            else:
                self.path_single_arm(
                    description, LocationType.RIGHT, "move",
                    list(self.RB_cube_to_wall), cubes, Gripper.STAY, Gripper.STAY, dual=False,
                    pathA=self.path_RA_wall_to_cube
                )
                self.path_single_arm(
                    description, LocationType.LEFT, "move",
                    list(self.RA_cube), cubes,  Gripper.STAY,  Gripper.STAY, dual=False,
                    pathB=self.path_RB_wall_to_cube
                )
            t2 = time.time()
            log(msg="planning time - right arm: dual path for right_arm => [wall-> zone A]: {}".format(
                (t2 - t1)))
            log(msg="planning time - left arm: dual path for left_arm => [wall  -> zone B]: {}".format((t2 - t1)))
            t1 = time.time()

            right_arm_end_conf = self.RA_cube

        # RB places cube in zone B
        self.push_step_info_into_single_cube_passing_data(
            "RB releases cube", LocationType.LEFT, "movel",
            list(self.right_arm_meeting_conf), [0, 0, -0.14],
            cubes, Gripper.STAY, Gripper.OPEN
        )
        t2 = time.time()
        log(msg="planning time - left arm: putting down the cube in zone B: {}".format(
            (t2 - t1)))

        left_arm_end_conf = self.RB_cube

        return left_arm_end_conf, right_arm_end_conf  # TODO 3: return left and right end position, so it can be the start position for the next interation.


    def path_single_arm(self, description, active_id, command, static_arm_conf, cubes_real,
                        gripper_pre, gripper_post, dual=False, pathA=None, pathB=None):

        if pathA is None and pathB is None:
            print("no path sent")
        elif pathA is not None:
            path = pathA
        else:
            path = pathB
        # create the arm plan
        if dual:
            self.plan_dual_arm(description, pathA, pathB, [list(cube) for cube in cubes_real], gripper_pre,
                               gripper_post)

        else:

            self.push_step_info_into_single_cube_passing_data(description,
                                                              active_id,
                                                              command,
                                                              static_arm_conf,
                                                              [path_element.tolist() for path_element in path],
                                                              [list(cube) for cube in cubes_real],
                                                              gripper_pre,
                                                              gripper_post)

    def plan_dual_arm(self, description, path_RA, path_RB, cubes, gripper_pre, gripper_post):
        """
        Plans a coordinated movement of both arms simultaneously.
        Assumes path_RA and path_RB are lists of joint configurations.
        """
        # Ensure both paths have same length for synchronization
        path_RA, path_RB = self.interpolate_path(path_RA, path_RB)
        self.experiment_result[-1]["description"].append(description)
        self.experiment_result[-1]["active_id"].append("BOTH")
        self.experiment_result[-1]["command"].append("move")
        self.experiment_result[-1]["static"].append([None, None])
        self.experiment_result[-1]["path"].append([path_RA.tolist(), path_RB.tolist()])
        self.experiment_result[-1]["cubes"].append([list(cube) for cube in cubes])
        self.experiment_result[-1]["gripper_pre"].append(gripper_pre)
        self.experiment_result[-1]["gripper_post"].append(gripper_post)

    def interpolate_path(self, path1, path2):
        """
        Make two paths the same length by holding the last step of the shorter path.

        """
        path1 = list(path1)
        path2 = list(path2)
        len1 = len(path1)
        len2 = len(path2)
        max_len = max(len1, len2)

        # Pad path1 if shorter
        while len(path1) < max_len:
            path1.append(path1[-1])

        # Pad path2 if shorter
        while len(path2) < max_len:
            path2.append(path2[-1])

        return np.array(path1), np.array(path2)

