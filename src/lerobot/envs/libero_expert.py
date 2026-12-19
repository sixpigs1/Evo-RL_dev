"""State-feedback manipulation primitives for the LIBERO Panda."""

from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

MOTION_PROFILES = ("arc", "curve", "sweep", "order", "clearance", "high")
SUPPORTED_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
UP = np.array([0., 0., 1.])
PANDA_TABLETOP_ROTATION = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])

# Rim radius and height in metres, approach clearance in metres, yaw in radians.
BOWL_APPROACH_PROFILES = {
    "pick_up_the_black_bowl_next_to_the_ramekin": (.045, .037, .070, .60),
    "pick_up_the_black_bowl_on_the_cookie_box": (.045, .037, .070, .35),
    "pick_up_the_black_bowl_next_to_the_cookie_box": (.053, .039, .062, .39),
    "pick_up_the_black_bowl_on_the_wooden_cabinet": (0.046, 0.03, 0.075, 0.13),
    "pick_up_the_black_bowl_on_the_stove": (.045, .037, .070, .35),
    "pick_up_the_black_bowl_in_the_top_drawer": (.047, .032, .068, .785),
}


class LiberoExpert:
    def __init__(self, wrapper, *, previous_action=None, preview_drawer_paths=True, motion_profile="arc"):
        if wrapper.control_mode != "relative":
            raise ValueError("LIBERO expert uses relative OSC_POSE actions")
        seed = getattr(wrapper, "motion_seed", None)
        self.motion_rng = np.random.default_rng([seed, 1]) if seed is not None and previous_action is None else None
        if motion_profile not in MOTION_PROFILES:
            raise ValueError(f"Unknown motion profile: {motion_profile}")
        self.motion_profile = motion_profile
        self._approach_used = False
        self.route = None
        if self.motion_rng is not None:
            # Balance direct and wider reaches over consecutive groups of eight.
            rng = np.random.default_rng([seed // 8, 72])
            level = rng.permutation(8)[seed % 8]
            if self.motion_profile in ("curve", "sweep", "high"):
                level = (seed * 5) % 8
            self.route = (level / 7., (-1 if level % 2 else 1))
        self.env = wrapper._env.env
        placements = [g for g in self.env.parsed_problem["goal_state"] if g[0] in {"in", "on"}]
        objects = {g[1] for g in placements}
        self.independent_transfers = (
            self.motion_profile == "order" and self.route is not None and len(objects) >= 2
            and objects.isdisjoint(g[2] for g in placements)
        )
        self.robot = self.env.robots[0]
        self.model = self.env.sim.model._model
        self.data = self.env.sim.data._data
        self.direct_approach = any(
            wrapper.task.startswith(prefix) for prefix in (
                "pick_up_the_black_bowl_on_the_cookie_box",
                "pick_up_the_black_bowl_on_the_ramekin",
            )
        ) or any(goal[0] == "in" and "basket" in goal[-1] for goal in self.env.parsed_problem["goal_state"])
        self.constrained_bowl = wrapper.task.startswith((
            "pick_up_the_black_bowl_next_to_the_ramekin",
            "pick_up_the_black_bowl_from_table_center",
            "pick_up_the_black_bowl_in_the_top_drawer",
            "pick_up_the_black_bowl_on_the_stove",
        ))
        self.bowl_by_cookie_box = wrapper.task.startswith("pick_up_the_black_bowl_next_to_the_cookie_box")
        self.constrained_bowl |= self.bowl_by_cookie_box
        self.mug_and_pudding = wrapper.task.startswith("LIVING_ROOM_SCENE6_put_the_white_mug")
        self.cup_rim_grasps = self.mug_and_pudding or wrapper.task.startswith(
            "LIVING_ROOM_SCENE5_put_the_white_mug"
        )
        self.two_small_boxes = wrapper.task.startswith("LIVING_ROOM_SCENE2_put_both_the_cream_cheese")
        self.wide_rim_grasp = wrapper.task.startswith((
            "pick_up_the_black_bowl_between_the_plate_and_the_ramekin",
            "pick_up_the_black_bowl_from_table_center",
            "pick_up_the_black_bowl_on_the_stove",
            "pick_up_the_black_bowl_on_the_wooden_cabinet",
        ))
        self.bowl_approach = next(
            (profile for task, profile in BOWL_APPROACH_PROFILES.items() if wrapper.task.startswith(task)),
            (.046, .034, .085, 0.) if self.wide_rim_grasp else (.039, .028, .085, 0.),
        )
        on_cabinet = wrapper.task.startswith("pick_up_the_black_bowl_on_the_wooden_cabinet")
        in_top_drawer = wrapper.task.startswith("pick_up_the_black_bowl_in_the_top_drawer")
        self.bowl_on_cabinet = on_cabinet
        self.track_bowl_placement = on_cabinet or in_top_drawer
        self.top_drawer_rim = in_top_drawer
        top_drawer_task = "open_the_top_drawer_and_put_the_bowl_inside"
        self.moved_drawer_bowl = wrapper.task.startswith(top_drawer_task + "_moved_level")
        self.perturbed_top_drawer = wrapper.task.startswith(top_drawer_task + "_")
        self.fill_top_drawer = wrapper.task == top_drawer_task or self.perturbed_top_drawer
        self.bowl_grasp_retry = self.bowl_approach
        self.bowl_by_ramekin = wrapper.task.startswith("pick_up_the_black_bowl_next_to_the_ramekin")
        self.short_rim_lift = on_cabinet or self.bowl_by_ramekin
        self.two_moka_pots = wrapper.task.startswith("KITCHEN_SCENE8_put_both_moka_pots")
        self.moka_lid_grasp = self.two_moka_pots or wrapper.task.startswith(
            "KITCHEN_SCENE3_turn_on_the_stove"
        )
        self.stage = "plan"
        self.failure = None
        self.grip = -1.
        self.previous = np.zeros(3)
        self.rotation = self.data.site_xmat[self.robot.eef_site_id].reshape(3, 3).copy()
        self.angular = np.zeros(3)
        self.recovery = previous_action is not None
        self.reset_wrist_rotation = getattr(wrapper, "_reset_wrist_rotation", self.rotation)
        if self.recovery:
            action = np.asarray(previous_action)
            self.previous[:] = action[:3]
            self.angular[:] = action[3:6]
            self.grip = float(action[6])
        initial_pose = wrapper.task.partition("_initstate_")[2].partition("_")[0]
        perturbed_robot_start = not self.recovery and initial_pose.isdecimal() and int(initial_pose) > 0
        self.perturbed_two_pots = perturbed_robot_start and self.two_moka_pots
        self.retry_carton_grasp = perturbed_robot_start
        book_task = "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy"
        self.approach_upright_book = not self.recovery and (
            wrapper.task.startswith((book_task + "_add_", book_task + "_level"))
            or (perturbed_robot_start and wrapper.task.startswith(book_task + "_"))
        )
        stove_bowl_task = "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate"
        self.align_grasp_wrist = not self.recovery and (
            wrapper.task.startswith(tuple(
                task + suffix
                for task in (
                    stove_bowl_task,
                    "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
                    "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
                )
                for suffix in ("_add_", "_level")
            ))
            or (perturbed_robot_start and wrapper.task.startswith((
                "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate_",
                "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate_",
            )))
        )
        self.robot_drawer_bowl = self.perturbed_top_drawer and perturbed_robot_start
        if self.robot_drawer_bowl:
            self.top_drawer_reference_wrist = self.reset_wrist_rotation
            self.reset_wrist_rotation = PANDA_TABLETOP_ROTATION
        goals = self.env.parsed_problem["goal_state"]
        self._preview_mug_carry = not self.recovery and any(
            goal[0] == "in" and goal[1].startswith("white_yellow_mug_")
            and goal[2].endswith("_heating_region") for goal in goals
        )
        self._closing_microwave = self._preview_mug_carry and any(
            goal[0] == "close" and goal[1].startswith("microwave_") for goal in goals
        )
        self.settle_cookie_wrist = perturbed_robot_start and self.bowl_by_cookie_box
        table_center_bowl = "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate"
        cookie_box_bowl = "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate"
        cabinet_bowl = "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate"
        use_oblique_rim = (
            wrapper.task in (table_center_bowl, cookie_box_bowl, cabinet_bowl)
            or (perturbed_robot_start and wrapper.task.startswith((cookie_box_bowl + "_", cabinet_bowl + "_")))
            or wrapper.task.startswith(tuple(
                task + suffix for task in (cookie_box_bowl, cabinet_bowl) for suffix in ("_add_", "_level")
            ))
        ) or (wrapper.task.startswith((
            "put_the_bowl_on_top_of_the_cabinet_", "put_the_bowl_on_the_plate_", "put_the_bowl_on_the_stove_",
        )) and ("_moved_" in wrapper.task or "_add_" in wrapper.task))
        self.approach_displaced_bowl = not self.recovery and use_oblique_rim
        bottom_drawer_task = "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it"
        bottom_layout_variant = wrapper.task.startswith((bottom_drawer_task + "_add_", bottom_drawer_task + "_level"))
        self.approach_bottom_drawer_rim = not self.recovery and (
            wrapper.task == bottom_drawer_task
            or bottom_layout_variant
            or (perturbed_robot_start and wrapper.task.startswith(bottom_drawer_task + "_"))
        )
        self.align_oblique_bowl_wrist = self.approach_displaced_bowl and wrapper.task.startswith("put_the_bowl_on_the_stove_")
        suffix = wrapper.task.removeprefix(cookie_box_bowl)
        self.stop_blocked_grasp = not self.recovery and (
            wrapper.task == "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket"
            or wrapper.task.startswith((
                "pick_up_the_chocolate_pudding_and_place_it_in_the_basket_add_",
                "pick_up_the_chocolate_pudding_and_place_it_in_the_basket_level",
                "pick_up_the_tomato_sauce_and_place_it_in_the_basket_add_",
                "pick_up_the_tomato_sauce_and_place_it_in_the_basket_level",
            ))
        )
        self.approach_cookie_near_rim = (
            self.bowl_by_cookie_box and not self.recovery and not perturbed_robot_start
            and suffix.startswith(("_table_", "_tb_", "_view_", "_language_", "_light_"))
        )
        self.retry_middle_drawer = perturbed_robot_start and wrapper.task.startswith(
            "open_the_middle_drawer_of_the_cabinet_"
        )
        self.middle_drawer_attempts = 0
        self.perturbed_goal_bowl = perturbed_robot_start and wrapper.task.startswith(
            ("put_the_bowl_on_the_plate_", "put_the_bowl_on_the_stove_")
        )
        if perturbed_robot_start:
            tabletop_placement = all(
                goal[0] in {"in", "on"}
                and any(surface in goal[-1] for surface in ("plate", "basket", "caddy"))
                for goal in goals
            )
            wine_placement = wrapper.task.startswith(
                ("put_the_wine_bottle_on_the_rack_", "put_the_wine_bottle_on_top_of_the_cabinet_")
            )
            use_tabletop_wrist = (
                tabletop_placement or self.perturbed_goal_bowl or self.perturbed_two_pots or wine_placement
            )
            if use_tabletop_wrist and not self.track_bowl_placement:
                # Start top-down grasps from the standard Panda tool axes
                # even if the Plus perturbation leaves the wrist tilted.
                if Rotation.from_matrix(PANDA_TABLETOP_ROTATION @ self.rotation.T).magnitude() > .15:
                    self.reset_wrist_rotation = PANDA_TABLETOP_ROTATION
                    self.rotation = PANDA_TABLETOP_ROTATION
        self.relocated_containers = set()
        self._wrapper = wrapper
        self._preview_paths = preview_drawer_paths
        self._alternate_drawer_wrist = False
        self._drawer_descent_error = None
        self._drawer_opening_shortfall = 0.
        self._drawer_placement_ready = False
        self._drawer_grasp_profile = 0
        self._drawer_mirror_regrasp = False
        self._drawer_clearance_path = False
        self._carry_grasp_profile = "nominal"
        self._transfer_ready = False
        self._preview_moka_carry = perturbed_robot_start and wrapper.task.startswith(
            "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_"
        )
        self._preview_dual_moka = self.two_moka_pots and not self.recovery and any(
            marker in wrapper.task for marker in ("_add_", "_level", "_moved_")
        )
        self._preview_milk_carry = perturbed_robot_start and wrapper.task.startswith(
            "pick_up_the_milk_and_place_it_in_the_basket_"
        )
        paired_basket = (
            len(goals) == 2
            and all(len(goal) == 3 and goal[0] == "in" and "basket" in goal[2] for goal in goals)
            and goals[0][2] == goals[1][2]
        )
        self._preview_pair_carton_layout = not self.recovery and paired_basket and self.two_small_boxes
        self._preview_object_order = self._preview_pair_carton_layout or (
            perturbed_robot_start and (paired_basket or self.mug_and_pudding)
        )
        self._preview_carton_carry = any(
            predicate in {"in", "on"} and carton.startswith("cream_cheese") and "bowl" in bowl
            and bowl in self.env.objects_dict and (perturbed_robot_start or self._bowl_needs_relocation(bowl))
            for predicate, carton, *targets in self.env.parsed_problem["goal_state"]
            for bowl in targets
        ) and not self.recovery
        self._preview_constrained_bowl = (
            perturbed_robot_start and (self.top_drawer_rim or wrapper.task.startswith(stove_bowl_task + "_"))
        ) or (self.approach_displaced_bowl and wrapper.task.startswith("put_the_bowl_on_the_plate_"))
        self._preview_low_carton = not self.recovery and wrapper.task.startswith((
            "pick_up_the_cream_cheese_and_place_it_in_the_basket_add_",
            "pick_up_the_cream_cheese_and_place_it_in_the_basket_level",
            "pick_up_the_cream_cheese_and_place_it_in_the_basket_moved_",
        ))
        self._preview_axis_grasp = self._preview_low_carton or (not self.recovery and wrapper.task.startswith(tuple(
            task + suffix
            for task in (
                "put_the_wine_bottle_on_the_rack",
                "pick_up_the_chocolate_pudding_and_place_it_in_the_basket",
            )
            for suffix in ("_add_", "_level", "_moved_")
        )))
        self._preview_plate_push = not self.recovery and any(
            self._is_plate_push(goal) for goal in goals
        )
        self._preview_cabinet_release = (self.approach_displaced_bowl or perturbed_robot_start) and any(
            goal[0] == "on" and "bowl" in goal[1] and "cabinet" in goal[2] for goal in goals
        ) and not self.recovery
        self._preview_bowl_surface = self.approach_displaced_bowl and any(
            goal[0] == "on" and "bowl" in goal[1] and ("plate" in goal[2] or "stove" in goal[2])
            for goal in goals
        )
        self._preview_carry = self._preview_bowl_surface or (
            self.approach_upright_book or self._preview_moka_carry or self._preview_constrained_bowl
            or self._preview_axis_grasp or self._preview_dual_moka or self._preview_plate_push
            or self._preview_mug_carry or self._preview_milk_carry or self._preview_carton_carry
            or self._preview_object_order
        ) or (
            (self.approach_displaced_bowl or perturbed_robot_start)
            and wrapper.task.startswith("put_the_bowl_on_top_of_the_cabinet_")
        )
        self.plan = self._plan()

    @property
    def tcp(self):
        return self.data.site_xpos[self.robot.eef_site_id].copy()

    def position(self, name):
        return self.env.object_states_dict[name].get_geom_state()["pos"].copy()

    def _action(self, target):
        error = (target - self.tcp) / .05
        desired = np.clip(error, -.88, .88)
        self.previous += np.clip(desired - self.previous, -.19, .19)
        current = self.data.site_xmat[self.robot.eef_site_id].reshape(3, 3)
        error_rotation = Rotation.from_matrix(self.rotation @ current.T).as_rotvec()
        angular = np.clip(error_rotation / .5, -.45, .45)
        self.angular += np.clip(angular - self.angular, -.12, .12)
        return np.r_[self.previous, self.angular, self.grip].astype(np.float32)

    def _curved_approach(self, goal):
        """Track a family of bowed, speed-limited free-space reaches."""
        start = self.tcp
        delta = goal - start
        distance = np.linalg.norm(delta)
        if distance < .10 or self.grip > 0 or self._approach_used:
            return
        self._approach_used = True
        breadth, side = self.route
        if breadth < .1:
            return
        lateral = np.cross(UP, delta)
        if np.linalg.norm(lateral) < .04:
            lateral = np.array([0., 1., 0.])
        lateral /= np.linalg.norm(lateral)
        # The via point represents the maximum clearance halfway through the reach.
        offset = lateral * side * (.048 + .095 * breadth)
        offset[2] = self.motion_rng.uniform(.045, .115)
        wrist = self.rotation
        budget = self._wrapper._max_episode_steps
        if self.motion_profile == "high":
            tilt, yaw = .40, 1.45 + .20 * breadth
            duration = round(15 + min(140, budget * .28) * breadth ** .12)
        elif self.motion_profile == "sweep":
            tilt, yaw = .34, 1.30 + .40 * breadth
            duration = round(20 + min(116, budget * .34) * breadth ** 1.25)
        else:
            tilt, yaw = .26, 1.02 + .38 * breadth
            duration = round(20 + min(116, budget * .29) * breadth ** 1.8)
        spin = np.r_[self.motion_rng.uniform(-tilt, tilt, 2), side * yaw]
        self.stage = "approach_waypoint"
        try:
            for step in range(1, duration + 1):
                t = step / duration
                progress = t * t * (3. - 2. * t)
                bend = np.sin(np.pi * progress)
                turn = np.sin(np.pi * t) ** .8 if self.motion_profile == "high" else bend
                self.rotation = Rotation.from_rotvec(spin * turn).as_matrix() @ wrist
                yield self._action(start + progress * delta + bend * offset)
        finally:
            self.rotation = wrist

    def _vary_approach(self, goal, *, pushing=False):
        """Take a variable high route and correct the lateral error before descent."""
        if self.motion_profile in ("curve", "high", "sweep"):
            yield from self._curved_approach(goal)
            return
        delta = goal - self.tcp
        distance = np.linalg.norm(delta)
        if distance < .10:
            return
        rng = self.motion_rng
        breadth, side = self.route
        if (self.grip > 0 and not pushing) or self.env.sim.data.time > 9.0:
            return
        fraction = rng.uniform(.42, .73)
        waypoint = self.tcp + fraction * delta
        lateral = np.cross(UP, delta)
        if np.linalg.norm(lateral) < .04:
            lateral = np.array([0., 1., 0.])
        lateral /= np.linalg.norm(lateral)
        waypoint += lateral * side * (.020 + breadth * .125)
        waypoint[2] = max(waypoint[2], goal[2]) + rng.uniform(.018, .095)
        speed = .98 - .83 * breadth
        if self.motion_profile == "clearance" and self.top_drawer_rim:
            speed = .94 - .82 * breadth
        if pushing:
            speed = max(speed, .45)
        self.stage = "approach_waypoint"
        wrist = self.rotation
        yaw = side * (.73 + .48 * breadth)
        tilt = rng.uniform(-.25, .25, 2)
        initial = max(np.linalg.norm(waypoint - self.tcp), .02)
        try:
            for step in range(60):
                direction = waypoint - self.tcp
                remaining = np.linalg.norm(direction)
                if remaining < .018:
                    break
                blend = min(1., (step + 1) / 10., remaining / (.3 * initial), (60 - step) / 10.)
                turn = Rotation.from_rotvec(np.r_[tilt, yaw] * blend)
                self.rotation = turn.as_matrix() @ wrist
                yield self._action(self.tcp + direction * min(1., speed * .05 / remaining))
        finally:
            self.rotation = wrist

    def _move(self, stage, goal, steps=35, tolerance=.009):
        alignment = self.motion_profile == "sweep" and stage in {
            "align_bottle_pinch_at_clearance", "align_with_thin_faces",
        }
        if self.motion_rng is not None and (stage.startswith(("approach", "hover")) or alignment):
            yield from self._vary_approach(goal, pushing=self.motion_profile == "clearance" and stage == "approach_push")
        self.stage = stage
        # Vary long free-space segments only. The contact target stays fixed.
        offset = None
        distance = np.linalg.norm(goal - self.tcp)
        if self.motion_rng is not None and distance > .12 and stage.startswith("transfer"):
            rng = self.motion_rng
            offset = rng.uniform([-.10, -.10, .015], [.10, .10, .095])
            offset *= min(1., .32 * distance / np.linalg.norm(offset))
            speed = rng.uniform(.50, 1.)
            # Let the wrist follow the bend during free transport, restoring
            # the planned grasp orientation before entering the drop zone.
            yaw = self.route[1] * rng.uniform(.30, .62)
            steps += 10
        watch_progress = self.stop_blocked_grasp and stage in {
            "approach", "descend", "reach_handle", "descend_to_bowl_rim",
        }
        best_error = np.inf
        stalled_steps = 0
        for _ in range(steps):
            error = np.linalg.norm(self.tcp - goal)
            if self.route and self.motion_profile == "clearance" and error < .036 and stage in {
                "top_handle_hover", "top_handle_lower", "top_handle_clear", "clear_front_of_top_drawer",
                "clear_left_of_top_drawer", "lift_above_open_drawer",
            }:
                return
            if error < tolerance and np.linalg.norm(self.previous) < .2:
                return
            if watch_progress:
                if error < best_error - .0015:
                    best_error = error
                    stalled_steps = 0
                else:
                    stalled_steps += 1
                    if stalled_steps >= 12 and error > .050:
                        return
            if offset is None:
                yield self._action(goal)
            else:
                # Approach through a displaced waypoint, then correct using live TCP.
                progress = np.clip(1. - error / distance, 0., 1.)
                target = goal + offset * np.sin(np.pi * progress) ** 2
                direction = target - self.tcp
                scale = min(1., .044 * speed / max(np.abs(direction).max(), 1e-8))
                wrist = self.rotation
                turn = yaw * np.sin(np.pi * progress) ** 2
                self.rotation = Rotation.from_rotvec(UP * turn).as_matrix() @ wrist
                action = self._action(self.tcp + scale * direction)
                self.rotation = wrist
                yield action

    def _rim_move(self, stage, goal, steps, tolerance):
        if self.motion_rng is not None and stage == "approach":
            yield from self._vary_approach(goal)
        self.stage = stage
        best = np.inf
        idle = 0
        for _ in range(steps):
            error = np.linalg.norm(self.tcp - goal)
            if error < tolerance and np.linalg.norm(self.previous) < .2:
                return
            if error < best - .002:
                best = error
                idle = 0
            else:
                idle += 1
                if idle >= 7 and error > .018:
                    return
            yield self._action(goal)

    def _hold(self, stage, grip, steps):
        self.stage = stage
        self.grip = grip
        target = self.tcp
        for _ in range(steps):
            yield self._action(target)

    def _held(self, name):
        return self.env._check_grasp(self.robot.gripper, self.env.objects_dict[name].contact_geoms)

    def _bounds(self, name):
        geoms = [self.model.geom(geom).id for geom in self.env.objects_dict[name].contact_geoms]
        centers = self.data.geom_xpos[geoms]
        rotations = self.data.geom_xmat[geoms].reshape(-1, 3, 3)
        aabbs = self.model.geom_aabb[geoms]
        centers = centers + np.einsum("nij,nj->ni", rotations, aabbs[:, :3])
        half = np.einsum("nij,nj->ni", abs(rotations), aabbs[:, 3:])
        return (centers - half).min(axis=0), (centers + half).max(axis=0)

    def _grasp_near_bowl_rim(self, name):
        if self.approach_bottom_drawer_rim:
            radius, height, tilt_degrees = .048, .034, 0.
            phase = "bottom_drawer_bowl_rim"
        else:
            radius, height, tilt_degrees = .052, .041, 18.
            phase = "cookie_rim"
        nominal = PANDA_TABLETOP_ROTATION
        self.grip = -1.
        # Keep the palm behind the fingertips when reaching for the closer rim.
        for heading in (np.pi, np.pi - .45, np.pi + .45):
            radial = np.array([np.cos(heading), np.sin(heading), 0.])
            yaw = (heading - np.pi / 2 + np.pi / 2) % np.pi - np.pi / 2
            wrist = Rotation.from_rotvec(UP * yaw).as_matrix() @ nominal
            tilt = np.cross(UP, radial) * np.deg2rad(tilt_degrees)
            self.rotation = Rotation.from_rotvec(tilt).as_matrix() @ wrist
            grasp = self.position(name) + radius * radial + height * UP
            hover = grasp + .15 * UP
            if self.tcp[2] < hover[2] - .02:
                yield from self._move(f"raise_{phase}", np.r_[self.tcp[:2], hover[2]], 28)
            yield from self._move(f"approach_{phase}", hover, 42)
            if np.linalg.norm(self.tcp[:2] - hover[:2]) > .04:
                continue
            yield from self._hold(f"pre_shape_{phase}", 1., 2)
            self.grip = 0.
            yield from self._move(f"descend_{phase}", grasp, 35, .008)
            if np.linalg.norm(self.tcp - grasp) < .026:
                yield from self._hold(f"grasp_{phase}", 1., 12)
                if self._held(name):
                    yield from self._move(f"lift_{phase}", self.tcp + .070 * UP, 22)
                    if self._held(name):
                        return
            yield from self._hold(f"release_{phase}", -1., 6)
            yield from self._move(f"retreat_{phase}", self.tcp + .055 * UP, 18)
        self.rotation = nominal

    def _nearer_symmetric_wrist(self, nominal):
        """Choose the shorter wrist turn for the same parallel-jaw pinch axis."""
        actual = self.data.site_xmat[self.robot.eef_site_id].reshape(3, 3)
        symmetric = nominal @ Rotation.from_euler("z", np.pi).as_matrix()
        nominal_turn = Rotation.from_matrix(nominal @ actual.T).magnitude()
        symmetric_turn = Rotation.from_matrix(symmetric @ actual.T).magnitude()
        if symmetric_turn + .20 < nominal_turn:
            return symmetric
        return nominal

    def _settle_grasp_wrist(self, hover):
        if np.linalg.norm(self.tcp - hover) > .035:
            return
        for _ in range(18):
            wrist = self.data.site_xmat[self.robot.eef_site_id].reshape(3, 3)
            if Rotation.from_matrix(self.rotation @ wrist.T).magnitude() < .16:
                break
            yield self._action(hover)

    def _grasp_reachable_bowl_rim(self, name):
        from lerobot.envs.libero_rim_planning import rank_rim_poses

        nominal = self.rotation.copy()
        collision_ranked = self._carry_grasp_profile in {"collision_symmetric_rim", "collision_wide_rim"}
        target_geoms = None
        if collision_ranked:
            target_geoms = {self.model.geom(geom).id for geom in self.env.objects_dict[name].contact_geoms}
        poses = rank_rim_poses(
            self.model, self.data, self.robot.robot_model.joints, self.robot.eef_site_id,
            self.model.body("robot0_base").id, self.position(name), self._bounds(name), PANDA_TABLETOP_ROTATION,
            ignored_contact_geoms=target_geoms,
        )
        nominal_error = min(
            pose.error for pose in poses if pose.tilt == 22. and abs(pose.bearing_offset) <= .55
        )
        if nominal_error < .035 or nominal_error - min(pose.error for pose in poses) < .018:
            return

        for pose in poses[:3]:
            if pose.error > .05:
                continue
            self.rotation = pose.wrist
            self.grip = -1.
            hover = pose.contact + .14 * UP + .045 * pose.radial
            if self.tcp[2] < hover[2] - .02:
                yield from self._move("rise_for_reachable_rim", np.r_[self.tcp[:2], hover[2]], 27)
            yield from self._move("approach_reachable_rim", hover, 45)
            if np.linalg.norm(self.tcp - hover) < .043:
                yield from self._hold("preshape_reachable_rim", 1., 2)
                self.grip = 0.
                yield from self._move("descend_to_reachable_rim", pose.contact, 34, .007)
                if np.linalg.norm(self.tcp - pose.contact) < .032:
                    yield from self._hold("pinch_reachable_rim", 1., 13)
                    if self._held(name):
                        yield from self._move("lift_reachable_rim", self.tcp + .075 * UP, 22)
                        if self._held(name):
                            return
            yield from self._hold("release_reachable_rim", -1., 5)
            yield from self._move("clear_reachable_rim", self.tcp + .054 * UP, 17)
        self.rotation = nominal

    def _select_bowl_pull_direction(self, name, center, toward_base):
        lower, upper = self._bounds(name)
        radius = .5 * min((upper - lower)[:2])
        neighbors = [self._bounds(other) for other in self.env.objects_dict if other != name]
        nearby = [
            (low[:2], high[:2]) for low, high in neighbors
            if np.linalg.norm((low[:2] + high[:2]) * .5 - center[:2]) < .32
        ]

        def clearance(direction):
            points = center[:2] + np.linspace(.05, .15, 4)[:, None] * direction[:2]
            gaps = [
                float(np.linalg.norm(np.maximum(np.maximum(low - point, point - high), 0.))) - radius
                for low, high in nearby for point in points
            ]
            return min(gaps, default=.12) + .04 * np.dot(direction, toward_base)

        angles = (0., -.55, .55, -1.05, 1.05, -1.5, 1.5)
        directions = [Rotation.from_rotvec(UP * angle).apply(toward_base) for angle in angles]
        return max(directions, key=clearance)

    def _grasp_oblique_bowl_rim(self, name):
        if self._carry_grasp_profile == "recenter_bowl":
            base = self.data.xpos[self.model.body("robot0_base").id]
            center = self.position(name)
            direction = base - center
            direction[2] = 0.
            direction /= np.linalg.norm(direction)
            if self._preview_bowl_surface:
                direction = self._select_bowl_pull_direction(name, center, direction)
            lower, upper = self._bounds(name)
            z = max(lower[2] + .022, upper[2] - .024)
            probe = np.r_[center[:2] + .014 * direction[:2], z]
            original = self.rotation.copy()
            bearing = np.arctan2(direction[1], direction[0])
            self.rotation = Rotation.from_rotvec(UP * (bearing % np.pi - np.pi / 2)).as_matrix() @ PANDA_TABLETOP_ROTATION
            yield from self._hold("close_empty_jaws_before_bowl_pull", 1., 10)
            yield from self._move("hover_above_bowl_interior", probe + .16 * UP, 42)
            yield from self._settle_grasp_wrist(probe + .16 * UP)
            yield from self._move("enter_bowl_interior", probe, 30, .007)
            if np.linalg.norm(self.tcp - probe) < .033:
                yield from self._move("pull_bowl_with_inner_wall_contact", probe + .155 * direction, 44, .010)
            yield from self._move("clear_bowl_after_pull", self.tcp + .085 * UP, 20)
            yield from self._hold("open_after_bowl_pull", -1., 7)
            self.rotation = original

        yield from self._grasp_reachable_bowl_rim(name)
        if self._held(name):
            return

        # Face the reachable rim and use the live bounds to locate contact.
        nominal = self.rotation.copy()
        base = self.data.xpos[self.model.body("robot0_base").id]
        wide = self._carry_grasp_profile in {"wide", "collision_wide_rim"}
        shifts = (.85, -.85, 0.) if wide else (0., .55, -.55)
        tilt_degrees = 30. if wide else 22.
        contact_depth = .015 if wide else .010
        for shift in shifts:
            center = self.position(name)
            toward_base = base - center
            toward_base[2] = 0.
            toward_base /= np.linalg.norm(toward_base)
            angle = np.arctan2(toward_base[1], toward_base[0]) + shift
            radial = np.array([np.cos(angle), np.sin(angle), 0.])
            lower, upper = self._bounds(name)
            radius = np.clip((upper[:2] - lower[:2]).min() * .44, .034, .055)
            yaw = angle % np.pi - np.pi / 2
            wrist = Rotation.from_rotvec(UP * yaw).as_matrix() @ PANDA_TABLETOP_ROTATION
            tilt = Rotation.from_rotvec(np.cross(UP, radial) * np.deg2rad(tilt_degrees)).as_matrix()
            self.rotation = tilt @ wrist
            if self._carry_grasp_profile in {"symmetric", "collision_symmetric_rim"}:
                self.rotation = self._nearer_symmetric_wrist(self.rotation)
            contact = center + radius * radial
            contact[2] = upper[2] - contact_depth
            if self._carry_grasp_profile == "low_hover":
                hover = contact + .085 * UP + .018 * radial
            else:
                hover = contact + .13 * UP + .045 * radial
            self.grip = -1.
            if self.tcp[2] < hover[2] - .018:
                yield from self._move("raise_for_oblique_bowl_grasp", np.r_[self.tcp[:2], hover[2]], 27)
            yield from self._move("approach_oblique_bowl_grasp", hover, 42)
            if self.align_oblique_bowl_wrist:
                yield from self._settle_grasp_wrist(hover)
            if np.linalg.norm(self.tcp[:2] - hover[:2]) > .045:
                continue
            yield from self._hold("preshape_oblique_bowl_grasp", 1., 2)
            self.grip = 0.
            yield from self._move("descend_to_bowl_rim", contact, 36, .008)
            if np.linalg.norm(self.tcp - contact) < .031:
                yield from self._hold("grasp_bowl_rim", 1., 13)
                if self._held(name):
                    yield from self._move("lift_bowl_rim", self.tcp + .065 * UP, 23)
                    if self._held(name):
                        return
            yield from self._hold("release_bowl_rim", -1., 6)
            yield from self._move("clear_bowl_rim", self.tcp + .06 * UP, 18)
        self.rotation = nominal

    def _retry_carton_grasp(self, name):
        # Try two perpendicular pinch axes in the object frame.
        nominal = self.rotation.copy()
        obj = self.env.objects_dict[name]
        body = self.model.body(obj.root_body).id
        for offset in (0., np.pi / 2):
            direction = self.data.xmat[body].reshape(3, 3)[:, 0]
            angle = np.arctan2(direction[1], direction[0]) + offset
            yaw = angle % np.pi - np.pi / 2
            self.rotation = Rotation.from_rotvec(UP * yaw).as_matrix() @ PANDA_TABLETOP_ROTATION
            lower, upper = self._bounds(name)
            grasp = (lower + upper) * .5
            grasp[2] = lower[2] + .65 * (upper[2] - lower[2])
            hover = grasp + .115 * UP
            self.grip = -1.
            if self.tcp[2] < hover[2] - .02:
                yield from self._move("raise_above_carton", np.r_[self.tcp[:2], hover[2]], 25)
            yield from self._move("approach_carton", hover, 43)
            if np.linalg.norm(self.tcp[:2] - hover[:2]) < .042:
                yield from self._hold("preshape_carton", 1., 2)
                self.grip = 0.
                yield from self._move("descend_to_carton", grasp, 29, .007)
                if np.linalg.norm(self.tcp - grasp) < .034:
                    yield from self._hold("grasp_carton", 1., 13)
                    if self._held(name):
                        yield from self._move("lift_carton", self.tcp + .09 * UP, 23)
                        if self._held(name):
                            return
            yield from self._hold("release_carton", -1., 5)
            yield from self._move("clear_carton", self.tcp + .07 * UP, 17)
        self.rotation = nominal

    def _grasp_upright_thin_object(self, name):
        if self._carry_grasp_profile == "clear_book_neighbor":
            # Clear a movable neighbor before lowering the open fingers beside the book.
            center = self.position(name)
            obstacles = []
            for neighbor, obj in self.env.objects_dict.items():
                if neighbor == name or not self.model.body(obj.root_body).jntnum:
                    continue
                delta = self.position(neighbor) - center
                distance = np.linalg.norm(delta[:2])
                if .04 < distance < .13:
                    lower, upper = self._bounds(neighbor)
                    obstacles.append((distance, neighbor, delta, lower, upper))
            if obstacles:
                _, neighbor, delta, lower, upper = min(obstacles, key=lambda item: item[0])
                normal = np.r_[delta[:2] / np.linalg.norm(delta[:2]), 0.]
                contact = self.position(neighbor) - normal * (.5 * np.dot(upper - lower, np.abs(normal)) + .018)
                contact[2] = upper[2] - .025
                wrist = self.rotation.copy()
                self.rotation = PANDA_TABLETOP_ROTATION
                yield from self._hold("close_empty_jaws_before_clearing_book", 1., 9)
                yield from self._move("above_clearance_stroke", contact + .14 * UP, 42)
                yield from self._move("engage_obstacle_side", contact, 34, .009)
                yield from self._move("push_obstacle_away_from_book", contact + .14 * normal, 45, .010)
                yield from self._move("lift_after_clearance_stroke", self.tcp + .11 * UP, 18)
                yield from self._hold("open_after_clearance_stroke", -1., 6)
                self.rotation = wrist

        nominal = self.rotation.copy()
        geoms = [self.model.geom(geom).id for geom in self.env.objects_dict[name].contact_geoms]
        box = max(geoms, key=lambda geom: np.prod(self.model.geom_size[geom]))
        thickness_axis = int(np.argmin(self.model.geom_size[box]))
        low_hover = self._carry_grasp_profile == "low_hover"
        height_fractions = (.87, .72) if low_hover else (.83, .65)
        hover_height = .07 if low_hover else .11
        for height_fraction in height_fractions:
            face_normal = self.data.geom_xmat[box].reshape(3, 3)[:, thickness_axis]
            if np.linalg.norm(face_normal[:2]) < .72:
                break
            angle = np.arctan2(face_normal[1], face_normal[0])
            yaw = angle % np.pi - np.pi / 2
            self.rotation = Rotation.from_rotvec(UP * yaw).as_matrix() @ PANDA_TABLETOP_ROTATION
            lower, upper = self._bounds(name)
            grasp = (lower + upper) * .5
            grasp[2] = lower[2] + height_fraction * (upper[2] - lower[2])
            hover = grasp + hover_height * UP
            self.grip = -1.
            if self.tcp[2] < hover[2] - .02:
                yield from self._move("raise_over_upright_object", np.r_[self.tcp[:2], hover[2]], 30)
            yield from self._move("align_with_thin_faces", hover, 42)
            for _ in range(14):
                wrist = self.data.site_xmat[self.robot.eef_site_id].reshape(3, 3)
                if Rotation.from_matrix(self.rotation @ wrist.T).magnitude() < .17:
                    break
                yield self._action(hover)
            if np.linalg.norm(self.tcp[:2] - hover[:2]) < .042:
                yield from self._hold("preshape_thin_object_grasp", 1., 2)
                self.grip = 0.
                yield from self._move("descend_to_thin_faces", grasp, 32, .006)
                if np.linalg.norm(self.tcp - grasp) < .032:
                    yield from self._hold("pinch_thin_faces", 1., 12)
                    if self._held(name):
                        yield from self._move("lift_thin_object", self.tcp + .095 * UP, 26)
                        if self._held(name):
                            return
            yield from self._hold("release_thin_object", -1., 5)
            yield from self._move("clear_thin_object", self.tcp + .07 * UP, 20)
        self.rotation = nominal

    def _bottle_body_geometry(self, name):
        geoms = [self.model.geom(geom).id for geom in self.env.objects_dict[name].contact_geoms]
        body = max(geoms, key=lambda geom: np.prod(self.model.geom_size[geom]))
        axis = int(np.argmax(self.model.geom_size[body]))
        return body, self.data.geom_xmat[body].reshape(3, 3)[:, axis].copy()

    def _grasp_rack_bottle(self, name):
        for offset in (0., -.014, .014):
            body, axis = self._bottle_body_geometry(name)
            grasp = self.data.geom_xpos[body] + offset * axis - .004 * UP
            horizontal = axis.copy()
            horizontal[2] = 0.
            span = np.linalg.norm(horizontal)
            heading = np.arctan2(axis[1], axis[0]) + np.pi / 2
            if span <= .30:
                heading = np.arctan2(self.rotation[1, 0], self.rotation[0, 0])
            yaw = heading % np.pi - np.pi / 2
            palm = Rotation.from_rotvec(UP * yaw).as_matrix() @ PANDA_TABLETOP_ROTATION
            if span > .30:
                pitch = .26 if offset <= 0. else -.26
                palm = Rotation.from_rotvec(np.cross(UP, horizontal / span) * pitch).as_matrix() @ palm
            self.rotation = self._nearer_symmetric_wrist(palm)
            hover = grasp + .105 * UP
            self.grip = -1.
            yield from self._move("align_bottle_pinch_at_clearance", hover, 33)
            yield from self._settle_grasp_wrist(hover)
            yield from self._hold("preshape_bottle_body_pinch", 1., 2)
            self.grip = 0.
            yield from self._move("descend_to_bottle_cross_section", grasp, 30, .006)
            if np.linalg.norm(self.tcp - grasp) < .029:
                yield from self._hold("pinch_across_bottle_axis", 1., 12)
                if self._held(name):
                    yield from self._move("lift_after_bottle_axis_pinch", self.tcp + .09 * UP, 22)
                    if self._held(name):
                        return
            yield from self._hold("release_missed_bottle_pinch", -1., 6)
            yield from self._move("clear_bottle_axis_pinch", self.tcp + .08 * UP, 19)

    def _clear_neighbor_of_low_carton(self, name, heading_offset):
        center = self.position(name)
        protected = {goal[1] for goal in self.env.parsed_problem["goal_state"]}
        obstacles = []
        for other, obj in self.env.objects_dict.items():
            if other == name or other in protected or not self.model.body(obj.root_body).jntnum:
                continue
            lower, upper = self._bounds(other)
            distance = np.linalg.norm(self.position(other)[:2] - center[:2])
            if upper[2] > center[2] + .04 and .025 < distance < .13:
                obstacles.append((distance, other, lower, upper))
        if not obstacles:
            return
        _, other, lower, upper = min(obstacles, key=lambda candidate: candidate[0])
        radial = self.position(other) - center
        heading = np.arctan2(radial[1], radial[0]) + heading_offset
        outward = np.array([np.cos(heading), np.sin(heading), 0.])
        width = .5 * np.dot(upper - lower, np.abs(outward))
        contact = (lower + upper) * .5 - (width + .016) * outward
        contact[2] = lower[2] + .60 * (upper[2] - lower[2])
        wrist = self.rotation.copy()
        self.rotation = PANDA_TABLETOP_ROTATION.copy()
        yield from self._hold("close_empty_jaws_for_clearance", 1., 8)
        yield from self._move("approach_neighbor_for_carton_clearance", contact + .14 * UP, 44)
        yield from self._move("contact_neighbor_above_carton", contact, 35)
        yield from self._move("push_neighbor_away_from_carton", contact + .135 * outward, 42)
        yield from self._move("retreat_from_cleared_neighbor", self.tcp + .10 * UP, 22)
        yield from self._hold("open_after_neighbor_clearance", -1., 7)
        self.rotation = wrist

    def _stage_tipped_moka_pot(self, name, body):
        from lerobot.envs.libero_grasp_planning import rank_parallel_jaw_grasps

        geoms = self.env.objects_dict[name].contact_geoms
        ids = sorted(self.model.geom(geom).id for geom in geoms)
        center = self.position(name)
        top = self._bounds(name)[1][2]
        horizontal_points = [
            center[:2],
            *(self.data.geom_xpos[geom, :2] for geom in ids if self.data.geom_xpos[geom, 2] > center[2] - .007),
        ]
        points = [np.array([*xy, z]) for xy, z in product(horizontal_points, (top - .009, top - .022, top - .034))]
        gripper = self.robot.gripper
        pads = [gripper.important_geoms[f"{side}_fingerpad"][0] for side in ("left", "right")]
        poses = rank_parallel_jaw_grasps(
            self.model, self.data, self.robot.robot_model.joints, gripper.joints,
            pads, self.robot.eef_site_id, geoms, points, PANDA_TABLETOP_ROTATION,
        )
        if not poses:
            return
        # Try an alternate from the five lowest-cost grasps. The leading
        # kinematic score alone does not account for rolling during closure.
        _, point, hover, self.rotation = poses[:5][-1]
        self.grip = -1.
        yield from self._move("approach_tipped_pot", hover, 53)
        yield from self._settle_grasp_wrist(hover)
        yield from self._move("descend_to_tipped_pot", point, 44, .003)
        yield from self._hold("grasp_tipped_pot", 1., 21)
        if not self._held(name):
            yield from self._hold("release_tipped_pot_grasp", -1., 6)
            return

        support = self._bounds(name)[0][2]
        yield from self._move("lift_tipped_pot", self.tcp + .095 * UP, 30)
        # Make room to roll the pot above its support before a longer carry.
        direction = self.data.xpos[self.model.body("robot0_base").id] - self.position(name)
        direction[2] = 0.
        direction /= np.linalg.norm(direction)
        waypoint = self.tcp + .045 * direction + .030 * np.cross(UP, direction)
        yield from self._move("stage_tipped_pot", waypoint, 35)
        if self._held(name):
            up = self.data.xmat[body].reshape(3, 3)[:, 2].copy()
            axis = np.cross(up, UP)
            sine = np.linalg.norm(axis)
            if sine > .03:
                correction = Rotation.from_rotvec(axis / sine * np.arctan2(sine, up[2])).as_matrix()
                self.rotation = correction @ self.rotation
                for _ in range(2):
                    yield from self._settle_grasp_wrist(self.tcp.copy())
            if self._held(name):
                drop = max(0., self._bounds(name)[0][2] - support - .010)
                yield from self._move("lower_reoriented_pot", self.tcp - drop * UP, 28)
        yield from self._hold("release_staged_pot", -1., 12)
        yield from self._move("retreat_from_staged_pot", self.tcp + .090 * UP, 23)

    def _rank_tableware_rim_grasps(self, name, *, toward_base=None, plate_tilt=None):
        from lerobot.envs.libero_grasp_planning import rank_parallel_jaw_grasps

        center = self.position(name)
        lower, upper = self._bounds(name)
        radius = .5 * min((upper - lower)[:2])
        points = []
        angles = np.linspace(0., 2. * np.pi, 16, endpoint=False)
        fractions, depths = (.78, 1.), (.007, .016, .024)
        if plate_tilt is not None:
            fractions, depths = (.65, .81, 1.), (.006, .014, .022)
        for angle, fraction, depth in product(angles, fractions, depths):
            point = center + radius * fraction * np.array([np.cos(angle), np.sin(angle), 0.])
            if toward_base is not None and np.dot(point[:2] - center[:2], toward_base[:2]) <= 0.:
                continue
            point[2] = upper[2] - depth
            points.append(point)

        gripper = self.robot.gripper
        pads = [gripper.important_geoms[f"{side}_fingerpad"][0] for side in ("left", "right")]
        tilt = plate_tilt
        if toward_base is not None:
            tilt = Rotation.from_rotvec(.46 * np.cross(UP, toward_base)).as_matrix()
        return rank_parallel_jaw_grasps(
            self.model, self.data, self.robot.robot_model.joints, gripper.joints,
            pads, self.robot.eef_site_id, self.env.objects_dict[name].contact_geoms,
            points, PANDA_TABLETOP_ROTATION, tilt=tilt,
        )

    def _slide_bowl_into_workspace(self, name):
        toward_base = self.data.xpos[self.model.body("robot0_base").id] - self.position(name)
        toward_base[2] = 0.
        distance = np.linalg.norm(toward_base)
        if distance < .01:
            return False
        toward_base /= distance
        poses = self._rank_tableware_rim_grasps(name, toward_base=toward_base)
        if not poses:
            return False

        _, point, hover, self.rotation = poses[0]
        point = point - .007 * UP
        self.grip = -1.
        yield from self._move("hover_at_outer_bowl_rim", hover, 46)
        yield from self._settle_grasp_wrist(hover)
        yield from self._hold("preshape_outer_bowl_rim", 1., 2)
        self.grip = 0.
        yield from self._move("descend_to_outer_bowl_rim", point, 42, .004)
        self.stage = "pinch_outer_bowl_rim"
        self.grip = 1.
        for _ in range(20):
            yield self._action(point)
            if self._held(name):
                break
        if not self._held(name):
            yield from self._hold("release_outer_bowl_rim", -1., 6)
            return False

        initial = self.position(name)
        # Unload the support slightly and slide obliquely to clear the
        # approach corridor before planning a new grasp from the live pose.
        height = self.tcp[2] + .008
        direction = Rotation.from_rotvec(-.50 * UP).apply(toward_base)
        self.stage = "slide_bowl_into_workspace"
        for _ in range(65):
            if np.dot(self.position(name) - initial, direction) > .085:
                break
            yield self._action(np.r_[self.tcp[:2] + .016 * direction[:2], height])
        yield from self._hold("release_slid_bowl", -1., 9)
        yield from self._move("clear_slid_bowl", self.tcp + .085 * UP, 24)
        self.rotation = PANDA_TABLETOP_ROTATION.copy()
        return True

    def _grasp(self, name):
        if self._carry_grasp_profile == "slide_bowl_rim" and "bowl" in name:
            slid = yield from self._slide_bowl_into_workspace(name)
            if not slid:
                return
        if self._carry_grasp_profile == "tipped_pot_grasp" and name.startswith("moka_pot"):
            body = self.model.body(self.env.objects_dict[name].root_body).id
            if abs(self.data.xmat[body].reshape(3, 3)[2, 2]) < .55:
                wrist = self.rotation.copy()
                yield from self._stage_tipped_moka_pot(name, body)
                self.rotation = wrist
                if self.data.xmat[body].reshape(3, 3)[2, 2] < .8:
                    return
        if self._carry_grasp_profile in {"clear_low_carton_neighbor", "clear_carton_pair"} and "cream_cheese" in name:
            heading_offset = .85 if self._carry_grasp_profile == "clear_carton_pair" else -.52
            yield from self._clear_neighbor_of_low_carton(name, heading_offset)
            yield from self._retry_carton_grasp(name)
            if self._held(name):
                return
        if self._carry_grasp_profile in {"rack_bottle_x", "rack_bottle_y"} and "wine_bottle" in name:
            yield from self._grasp_rack_bottle(name)
            if self._held(name):
                return

        if self.approach_upright_book and "book" in name:
            yield from self._grasp_upright_thin_object(name)
            if self._held(name):
                return
        oblique_grasp = (
            self._carry_grasp_profile in {"nominal", "slide_bowl_rim"} and self.approach_displaced_bowl
        ) or self._carry_grasp_profile in (
            "low_hover", "symmetric", "wide", "collision_symmetric_rim", "collision_wide_rim", "recenter_bowl"
        )
        if oblique_grasp and "bowl" in name:
            yield from self._grasp_oblique_bowl_rim(name)
            if self._held(name):
                return
        if (self.approach_cookie_near_rim or self.approach_bottom_drawer_rim) and "bowl" in name:
            yield from self._grasp_near_bowl_rim(name)
            if self._held(name):
                return
        if self._carry_grasp_profile == "carton_faces" and (self.two_small_boxes or "milk" in name):
            yield from self._retry_carton_grasp(name)
            if self._held(name):
                return
        if self._carry_grasp_profile in {"axis_aligned", "axis_carton_entry"}:
            yield from self._retry_carton_grasp(name)
            if self._held(name):
                return
        guarded_rim = self.top_drawer_rim and "bowl" in name
        if guarded_rim and self.motion_rng is not None and self.motion_profile == "clearance":
            self.rotation = PANDA_TABLETOP_ROTATION.copy()
        move_to_grasp = self._rim_move if guarded_rim else self._move
        grasp_steps = 10
        if self.bowl_by_ramekin and "bowl" in name:
            # The rim may settle between the jaws after the usual close dwell.
            grasp_steps = 14
        elif guarded_rim:
            grasp_steps = 12
        rim_grasp = self.cup_rim_grasps and "mug" in name
        second_pot = self.two_moka_pots and name.endswith("_2")
        if "bowl" in name:
            if self._carry_grasp_profile == "near_rim":
                yield from self._grasp_near_bowl_rim(name)
                if self._held(name):
                    return
            elif self._carry_grasp_profile == "topdown":
                self.rotation = PANDA_TABLETOP_ROTATION.copy()
        use_reset_wrist = self.two_small_boxes or rim_grasp or second_pot
        nominal = self.reset_wrist_rotation.copy() if use_reset_wrist else self.rotation.copy()
        if self.recovery and self.wide_rim_grasp and "bowl" in name:
            # Replanning uses the calibrated grasp frame even if the caller
            # has already rolled the wrist away from its standard approach.
            nominal = self.reset_wrist_rotation.copy()
        approaches = (
            ((1, 0.), (-1, 0.), (0, 0.)) if self.direct_approach else
            ((1, 0.), (-1, np.pi / 2), (1, -np.pi / 2), (-1, np.pi))
        )
        if self.constrained_bowl and "bowl" in name:
            center = self.position(name)
            neighbors = [self.position(obj) for obj in self.env.objects_dict if obj != name]
            def clearance(approach):
                side, heading = approach
                offset = Rotation.from_rotvec(UP * heading).apply(nominal[:, 0]) * side * .055
                point = center + offset
                return min((np.linalg.norm(point[:2] - neighbor[:2]) for neighbor in neighbors
                            if abs(neighbor[2] - center[2]) < .06), default=np.inf)

            approaches = sorted((*approaches, (-1, -np.pi / 2), (1, np.pi / 2)), key=clearance, reverse=True)
        box_grasp = self.two_small_boxes and ("cream_cheese" in name or "butter" in name)
        if box_grasp:
            approaches = ((1, 0.), (-1, np.pi / 2), (1, -np.pi / 2), (-1, np.pi))
        if guarded_rim and self.motion_rng is not None and self.motion_profile == "clearance":
            approaches = ((1, 0.), (-1, np.pi), (1, -np.pi / 2), (-1, np.pi / 2))
        for attempt, (side, heading) in enumerate(approaches):
            bowl_approach = self.bowl_grasp_retry if attempt % 2 else self.bowl_approach
            if self.perturbed_goal_bowl and "bowl" in name:
                bowl_approach = (.046, .034, .080, .17)
            point = self.position(name)
            lid_grasp = self.moka_lid_grasp and "moka_pot" in name
            if "bowl" in name or "mug" in name or lid_grasp:
                lid_yaw = .55 if second_pot else .35
                yaw = bowl_approach[3] if "bowl" in name else (lid_yaw if lid_grasp else 0.)
                self.rotation = Rotation.from_rotvec(UP * (heading + yaw)).as_matrix() @ nominal
                fingers = self.rotation[:, 0].copy()
                fingers[2] = 0.
            else:
                fingers = np.array([0., 1., 0.])
            low, high = self._bounds(name)
            if "bowl" in name:
                radius, height, _, _ = bowl_approach
                point += side * radius * fingers
                point[2] += height
            elif name.startswith("ketchup_"):
                point[:2] = (low[:2] + high[:2]) * .5
                point[2] = low[2] + (high[2] - low[2]) * .90
                self.rotation = nominal
            elif lid_grasp:
                point[:2] = (low[:2] + high[:2]) * .5
                point[2] = low[2] + (high[2] - low[2]) * .80
                if self._carry_grasp_profile in ("lid_knob", "low_lid_knob") or (
                    self.perturbed_two_pots and second_pot and attempt >= 1
                ):
                    # Locate the lid knob in the pot's live frame. Whole-pot
                    # bounds include the offset handle and spout.
                    geoms = [self.model.geom(geom).id for geom in self.env.objects_dict[name].contact_geoms]
                    knob = max(geoms, key=lambda geom: self.model.geom_pos[geom, 2])
                    point = self.data.geom_xpos[knob].copy() + .004 * UP
            elif rim_grasp:
                geom_ids = [self.model.geom(geom).id for geom in self.env.objects_dict[name].contact_geoms]
                heights = self.model.geom_pos[geom_ids, 2].round(3)
                # The cup wall uses a ring of boxes at a shared height. Its
                # center and radius exclude the protruding handle.
                ring_ids = [geom for geom, z in zip(geom_ids, heights, strict=True)
                            if z > .04 and np.count_nonzero(heights == z) >= 4]
                ring = self.data.geom_xpos[ring_ids or geom_ids, :2]
                center = ring.mean(axis=0)
                radius = np.median(np.linalg.norm(ring - center, axis=1))
                point[:2] = center + side * radius * 1.10 * fingers[:2]
                point[2] = high[2] - .012
            elif "mug" in name or "moka_pot" in name:
                point[2] = low[2] + (high[2] - low[2]) * .76
                point += side * (high[1] - low[1]) * .20 * fingers
            else:
                point[2] = low[2] + (high[2] - low[2]) * (.60 if side else .78)
                point[0] += side * .004
            if self.mug_and_pudding and "chocolate_pudding" in name:
                self.rotation = Rotation.from_rotvec(UP * heading).as_matrix() @ self.reset_wrist_rotation
                point[:2] = (low[:2] + high[:2]) * .5
                point[2] = low[2] + (high[2] - low[2]) * .70
            if box_grasp:
                self.rotation = Rotation.from_rotvec(UP * (heading + .35)).as_matrix() @ nominal
                point[:2] = (low[:2] + high[:2]) * .5
                point[2] = low[2] + (high[2] - low[2]) * .58
            if lid_grasp and self._carry_grasp_profile in ("symmetric", "low_lid_knob"):
                self.rotation = self._nearer_symmetric_wrist(self.rotation)
            self.grip = -1.
            hover_height = bowl_approach[2] if "bowl" in name else .085
            if lid_grasp and self._carry_grasp_profile == "low_lid_knob":
                hover_height = .045
            hover = point + UP * hover_height
            if (not self.direct_approach or box_grasp) and self.tcp[2] < hover[2] - .025:
                yield from self._move("clear_obstacles", np.r_[self.tcp[:2], hover[2]], 24)
            approach_steps = 32 if self.bowl_by_cookie_box else (35 if self.direct_approach else 55)
            yield from move_to_grasp("approach", hover, approach_steps, .009)
            if guarded_rim and self.motion_rng is not None and self.motion_profile == "clearance":
                yield from self._settle_grasp_wrist(hover)
            if self.align_grasp_wrist or self.align_oblique_bowl_wrist:
                yield from self._settle_grasp_wrist(hover)
            if self.settle_cookie_wrist and np.linalg.norm(self.tcp - hover) < .038:
                # Near the cookie box, finish turning the wrist before descending.
                for _ in range(16):
                    current = self.data.site_xmat[self.robot.eef_site_id].reshape(3, 3)
                    error = Rotation.from_matrix(self.rotation @ current.T).magnitude()
                    if error < .15:
                        break
                    self.stage = "settle_grasp_wrist"
                    yield self._action(hover)
            if self.constrained_bowl and np.linalg.norm(self.tcp[:2] - hover[:2]) > .037:
                yield from self._move("retreat_blocked_approach", self.tcp + UP * .045, 14)
                continue
            if self.bowl_by_cookie_box or self.bowl_on_cabinet or guarded_rim:
                # Narrow the jaws before lowering them past nearby walls.
                yield from self._hold("pre_shape_rim_grasp", 1., 2)
                self.grip = 0.
                yield from self._move("descend", point, 21, .008)
                if np.linalg.norm(self.tcp - point) > .028:
                    yield from self._move("retreat_blocked_descent", self.tcp + UP * .05, 13)
                    continue
            else:
                yield from move_to_grasp("descend", point, 30 if self.direct_approach else 25, .005)
            if box_grasp and "cream_cheese" in name and attempt == 0 and np.linalg.norm(self.tcp - point) > 0.054:
                wrist = self.rotation.copy()
                # A closed jaw fits in the gap alongside the carton. Slide
                # the low package lengthwise into an unobstructed pinch pose.
                center = self.position(name)
                approach = center - np.array([.061, 0., 0.])
                approach[2] = point[2] + .014
                self.rotation = Rotation.from_rotvec(UP * 0.35).as_matrix() @ nominal
                self.grip = 1.
                yield from self._move("raise_for_box_slide", self.tcp + .07 * UP, 17)
                yield from self._move("approach_box_slide", approach + .085 * UP, 27)
                yield from self._move("lower_to_box_slide", approach, 22)
                yield from self._move("slide_box_clear", approach + np.array([0.125, 0., 0.]), 29)
                self.rotation = wrist
                self.grip = -1.
                yield from self._move("retreat_box_slide", self.tcp + .095 * UP, 18)
                point += self.position(name) - center
                yield from self._move("reapproach_box", point + .085 * UP, 25)
                yield from self._move("descend", point, 29, .005)
            yield from self._hold("grasp", 1., grasp_steps)
            if self._held(name):
                lift = .095
                if self.bowl_by_cookie_box:
                    lift = .065
                elif guarded_rim:
                    lift = .075
                elif self.short_rim_lift and "bowl" in name:
                    lift = .055
                yield from self._move("lift", self.tcp + UP * lift)
                if self._held(name):
                    return
            if attempt == 1 and self.retry_carton_grasp and "cream_cheese" in name:
                yield from self._retry_carton_grasp(name)
                if self._held(name):
                    return
            yield from self._hold("release_failed_grasp", -1., 6)
            retreat_height, retreat_steps = (.05, 14) if self.bowl_by_cookie_box else (.06, 18)
            yield from self._move("retreat", self.tcp + UP * retreat_height, retreat_steps)
        self.rotation = nominal

    def _bowl_needs_relocation(self, bowl):
        origin = self.data.xpos[self.model.body("robot0_base").id]
        reach = np.linalg.norm((self.position(bowl) - origin)[:2])
        return .82 < reach < 1.10

    def _relocate_bowl_into_workspace(self, bowl, table_height, *, carton):
        """Bring a distant movable container within the arm's placement range."""
        if self._carry_grasp_profile == "tilted_carton_direct":
            return
        if bowl in self.relocated_containers or not self._bowl_needs_relocation(bowl):
            return
        self.relocated_containers.add(bowl)

        origin = self.data.xpos[self.model.body("robot0_base").id]
        initial_wrist = self.rotation.copy()
        yield from self._grasp_oblique_bowl_rim(bowl)
        if self._held(bowl):
            direction = origin - self.position(bowl)
            direction[2] = 0.
            direction /= np.linalg.norm(direction)
            destination = self.tcp + .12 * direction
            if self._carry_grasp_profile in {"clear_carton", "tilted_clear_carton"}:
                sideways = np.cross(UP, direction)
                side = np.sign(np.dot(self.position(bowl) - self.position(carton), sideways))
                destination = self.tcp + .13 * direction + side * .065 * sideways
            if self._carry_grasp_profile == "staged_bowl_relocation":
                yield from self._move("draw_bowl_toward_base", self.tcp + .055 * direction, 25)
                self.rotation = self._nearer_symmetric_wrist(initial_wrist)
            yield from self._move("relocate_container", destination, 45)
            lower_bound, _ = self._bounds(bowl)
            release_pose = self.tcp.copy()
            release_pose[2] -= max(0., lower_bound[2] - table_height - .014)
            yield from self._move("lower_container_to_support", release_pose, 36)
            yield from self._hold("release_relocated_container", -1., 12)
            yield from self._move("clear_relocated_container", self.tcp + .085 * UP, 25)
        self.rotation = initial_wrist

    def _place(self, name, target, occupied):
        if not self.recovery and "cream_cheese" in name and "bowl" in target and target in self.env.objects_dict:
            table_height = self._bounds(name)[0][2]
            yield from self._relocate_bowl_into_workspace(target, table_height, carton=name)

        if target == "microwave_1_heating_region" and not self.recovery:
            yield from self._place_mug_by_handle(name, target)
            return
        if self.recovery and self._held(name):
            self.grip = 1.
        else:
            yield from self._grasp(name)
        if not self._held(name):
            return
        if target == "microwave_1_heating_region":
            yield from self._insert_mug(name, target)
            return
        delta = self.tcp - self.position(name)
        goal = self.position(target)
        if target in self.env.objects_dict:
            goal[2] = self._bounds(target)[1][2]
        if self.two_moka_pots and "cook_region" in target:
            # Separate the pots across the cooking surface, perpendicular to
            # the front-to-back direction of the placement approach.
            spacing = .055 if self._carry_grasp_profile == "wider_pots" else .035
            goal[0] += -spacing if name.endswith("_1") else spacing
        if "basket" in target:
            offset = -.026 if occupied == 0 else .042
            if self.independent_transfers:
                offset *= self.route[1]
                goal[1] += self.motion_rng.uniform(-.012, .012)
            goal[0] += offset
            goal[2] += .045
        goal[2] += self.position(name)[2] - self._bounds(name)[0][2] + .012
        goal += delta
        track_cookie_placement = self.bowl_by_cookie_box and not self.recovery
        track_placement = (
            (self.track_bowl_placement or track_cookie_placement) and "bowl" in name and "plate" in target
        )
        if track_cookie_placement:
            height = max(self.tcp[2], goal[2] + .085)
        elif track_placement and self.top_drawer_rim:
            # Maintain lift height until the bowl is fully clear of the drawer.
            height = max(self.tcp[2], goal[2] + .068)
        elif track_placement:
            height = max(self.tcp[2] - .023, goal[2] + .070)
        else:
            height = max(self.tcp[2], goal[2] + .105)
            if self.independent_transfers:
                height += .055 * self.route[0]
        if not self.direct_approach and self.tcp[2] < height - .02:
            yield from self._move("raise_for_transfer", np.r_[self.tcp[:2], height], 30)
        if self.recovery:
            for action in self._move("transfer", np.r_[goal[:2], height], 82):
                if not self._held(name):
                    return
                yield action
        elif track_cookie_placement:
            # Start descending while aligning the bowl over the plate.
            for action in self._move("transfer", np.r_[goal[:2], height], 65):
                difference = self.position(name)[:2] - self.position(target)[:2]
                if np.linalg.norm(difference) < .08 and abs(self.tcp[2] - height) < .035:
                    break
                yield action
        else:
            yield from self._move("transfer", np.r_[goal[:2], height], 82)
        if self._preview_carry and not (
            self._preview_carton_carry or self._preview_milk_carry
            or self._preview_object_order or self._preview_constrained_bowl or self._preview_axis_grasp
            or self._preview_dual_moka
        ):
            self._transfer_ready = self._held(name) and np.linalg.norm(self.tcp[:2] - goal[:2]) < .035
        tilted_carton = self._carry_grasp_profile in {"tilted_clear_carton", "tilted_carton_direct"}
        if tilted_carton and self._held(name):
            geoms = [self.model.geom(geom).id for geom in self.env.objects_dict[name].contact_geoms]
            body = max(geoms, key=lambda geom: np.prod(self.model.geom_size[geom]))
            axis = int(np.argmax(self.model.geom_size[body]))
            long_axis = self.data.geom_xmat[body].reshape(3, 3)[:, axis].copy()
            if long_axis[2] < 0.:
                long_axis = -long_axis
            tilt_axis = np.cross(long_axis, UP)
            magnitude = np.linalg.norm(tilt_axis)
            if magnitude > .1:
                self.rotation = Rotation.from_rotvec(tilt_axis / magnitude * .60).as_matrix() @ self.rotation
                yield from self._settle_grasp_wrist(self.tcp.copy())
        if track_placement or (self.recovery and self.wide_rim_grasp and "bowl" in name and "plate" in target):
            # Rim grasps can rotate or slip by a few millimetres while carrying.
            # Align the object in world coordinates before opening the gripper.
            goal[:2] = self.tcp[:2] + self.position(target)[:2] - self.position(name)[:2]
        if self._carry_grasp_profile in {"rack_bottle_x", "rack_bottle_y"} and self._held(name):
            _, axis = self._bottle_body_geometry(name)
            angle = np.arctan2(axis[1], axis[0])
            target_yaw = 0. if self._carry_grasp_profile == "rack_bottle_x" else np.pi / 2
            yaw = (target_yaw - angle + np.pi / 2) % np.pi - np.pi / 2
            self.rotation = Rotation.from_rotvec(UP * yaw).as_matrix() @ self.rotation
            yield from self._settle_grasp_wrist(self.tcp.copy())
            top = self.position(target)[2]
            self.stage = "place_bottle_by_collision_center"
            for _ in range(44):
                if not self._held(name):
                    break
                lower, upper = self._bounds(name)
                collision_center = (lower[:2] + upper[:2]) * .5
                # Keep the bottle reference inside the success region while
                # accounting for the offset of its physical support footprint.
                anchor = .10 * collision_center + .90 * self.position(name)[:2]
                error = self.position(target)[:2] - anchor
                dz = top + .012 - lower[2]
                if np.linalg.norm(error) < .011 and abs(dz) < .013:
                    break
                correction = np.r_[np.clip(error, -.026, .026), np.clip(dz, -.018, .018)]
                yield self._action(self.tcp + correction)
        elif (self._carry_grasp_profile == "axis_carton_entry" or tilted_carton) and self._held(name):
            release_height = .012 if tilted_carton else .010
            horizontal_tolerance = .011 if tilted_carton else .015
            self.stage = "align_carton_above_bowl"
            for _ in range(24):
                residual = self.position(target)[:2] - self.position(name)[:2]
                if not self._held(name) or np.linalg.norm(residual) < .012:
                    break
                yield self._action(self.tcp + np.r_[np.clip(residual, -.035, .035), 0.])
            self.stage = "lower_carton_into_bowl"
            for _ in range(30):
                residual = self.position(target)[:2] - self.position(name)[:2]
                bottom = self._bounds(name)[0][2]
                rim = self._bounds(target)[1][2]
                if not self._held(name) or (bottom < rim + release_height + .004 and np.linalg.norm(residual) < horizontal_tolerance):
                    break
                offset = np.r_[np.clip(residual, -.025, .025), np.clip(rim + release_height - bottom, -.020, .015)]
                yield self._action(self.tcp + offset)
        elif track_placement:
            self.stage = "place"
            limit = .052 if track_cookie_placement else .03
            for _ in range(35):
                if self._held(name):
                    residual = self.position(target)[:2] - self.position(name)[:2]
                    if np.linalg.norm(residual) < .012 and abs(self.tcp[2] - goal[2]) < .013:
                        break
                    goal[:2] = self.tcp[:2] + np.clip(residual, -limit, limit)
                yield self._action(goal)
        else:
            yield from self._move("place", goal, 35)
        if self._preview_carton_carry:
            offset = self.position(name)[:2] - self.position(target)[:2]
            self._transfer_ready = self._held(name) and np.linalg.norm(offset) < .022
        yield from self._hold("release", -1., 10 if self.two_moka_pots else 9)
        retreat_height, retreat_steps = (.14, 26) if self.two_small_boxes else (.085, 22)
        yield from self._move("retreat", self.tcp + UP * retreat_height, retreat_steps)

    @property
    def _use_mug_clearance(self):
        return self._preview_mug_carry and self._carry_grasp_profile != "direct_mug_entry"

    def _place_mug_by_handle(self, name, target):
        mug = self.env.objects_dict[name]
        body = self.model.body(mug.root_body).id
        frame = self.data.xmat[body].reshape(3, 3)
        outward = frame[:, 0].copy()
        outward[2] = 0.
        outward /= np.linalg.norm(outward)
        normal = -outward
        jaw = np.cross(UP, normal)
        grasp_rotation = np.column_stack((jaw, np.cross(normal, jaw), normal))
        tilt_degrees = 74. if self._carry_grasp_profile == "steeper_handle" else 60.
        self.rotation = Rotation.from_rotvec(jaw * np.deg2rad(tilt_degrees)).as_matrix() @ grasp_rotation
        # The handle collision box of the white-and-yellow mug is on local +X.
        grasp = self.data.xpos[body] + frame @ np.array([.06406, 0., .05598]) + .010 * UP + .004 * outward
        pregrasp = grasp + .10 * outward
        self.grip = -1.
        if self._carry_grasp_profile == "lift_before_handle":
            desired_wrist = self.rotation.copy()
            self.rotation = self.data.site_xmat[self.robot.eef_site_id].reshape(3, 3).copy()
            yield from self._move("lift_clear_before_mug", self.tcp + .11 * UP, 25)
            self.rotation = desired_wrist
        hover = pregrasp + .075 * UP
        if self._carry_grasp_profile in {"microwave_door_clearance", "microwave_deep_seat"}:
            site = self.model.site(target).id
            front = -self.data.site_xmat[site].reshape(3, 3)[:, 1]
            if np.dot(self.tcp - self.position(target), front) < .46:
                # Keep the current wrist while retreating beyond the door swing.
                desired_wrist = self.rotation.copy()
                self.rotation = self.data.site_xmat[self.robot.eef_site_id].reshape(3, 3).copy()
                yield from self._move("back_away_from_microwave_door", self.tcp + .16 * front, 37)
                clear = hover.copy()
                clear[2] = max(hover[2], self.tcp[2])
                yield from self._move("cross_in_front_of_microwave_door", clear, 46)
                self.rotation = desired_wrist
                yield from self._move("turn_above_mug_grasp", clear, 27)
        yield from self._move("hover_mug_handle", hover, 38)
        yield from self._move("lower_to_mug_handle", pregrasp, 25)
        yield from self._move("reach_mug_handle", grasp, 30)
        yield from self._hold("grip_mug_handle", 1., 13)
        if not self._held(name):
            return
        yield from self._move("lift_mug_handle", self.tcp + .11 * UP, 25)

        site = self.model.site(target).id
        oven_frame = self.data.site_xmat[site].reshape(3, 3)
        front, sideways = -oven_frame[:, 1], oven_frame[:, 0]
        azimuth = np.arctan2(front[1], front[0]) - np.arctan2(outward[1], outward[0])
        self.rotation = Rotation.from_rotvec(UP * azimuth).as_matrix() @ self.rotation
        self.rotation = Rotation.from_rotvec(sideways * np.deg2rad(tilt_degrees)).as_matrix() @ self.rotation
        # Seat the cup farther from the swing of the closing door when
        # the standard entry leaves it near the front of the cavity.
        inset = .050 if self._carry_grasp_profile == "microwave_deep_seat" else .025
        center = self.position(target) - .040 * sideways - inset * front
        hover = center + .175 * front
        hover[2] = max(self.tcp[2], center[2] + .12)
        yield from self._move("carry_handle_to_microwave", hover, 54)
        if not self._held(name):
            return
        offset = self.tcp - self.position(name)
        center[2] += self.position(name)[2] - self._bounds(name)[0][2] - .064
        goal = center + offset
        outside = goal + .14 * front
        along_front = np.dot(self.tcp - outside, front)
        if self._use_mug_clearance and along_front < -.025:
            hinge = self.model.joint(self.env.get_object("microwave_1").joints[0]).id
            angle = self.data.qpos[self.model.jnt_qposadr[hinge]]
            if angle < -1.47:
                # The mug leads the gripper and can overhang the oven roof.
                # Move out before descending when the open door leaves room.
                clearance = (.016 - along_front) * front
                yield from self._move("clear_oven_lip_before_lowering", self.tcp + clearance, 27)
        yield from self._move("lower_handle_outside", outside, 34)
        if self._closing_microwave and self._use_mug_clearance and self._held(name) and self.tcp[2] - outside[2] > .085:
            # The near-side door edge is in the descent lane. Use the far side
            # of the aperture to descend, then restore the centered entry path.
            bypass = outside + .060 * front + .065 * sideways
            yield from self._move("move_around_microwave_door_edge", np.r_[bypass[:2], self.tcp[2]], 26)
            yield from self._move("lower_clear_of_microwave_door", bypass, 29)
            yield from self._move("align_with_microwave_aperture", outside + .022 * front, 22)
        yield from self._move("insert_handle_held_mug", goal, 48)
        if (
            self._use_mug_clearance and self._held(name)
            and not self.env._eval_predicate(("in", name, target))
            and np.linalg.norm(self.tcp - goal) > .027
        ):
            # Recover room to lower in front of the shell and track the live cup
            # while re-entering. Contact can change its pose inside the fingers.
            yield from self._move("back_out_to_clear_microwave_lip", self.tcp + .10 * front, 23)
            if self._held(name):
                retry_center = self.position(target) - .023 * sideways - .018 * front
                retry_center[2] += self.position(name)[2] - self._bounds(name)[0][2] - .060
                outside = retry_center + .175 * front
                for stage, waypoint, steps in (
                    ("reestablish_microwave_entry_height", outside, 28),
                    ("reinsert_handle_held_mug", retry_center, 42),
                ):
                    self.stage = stage
                    for _ in range(steps):
                        error = waypoint - self.position(name)
                        if np.linalg.norm(error) < .014 or not self._held(name):
                            break
                        yield self._action(self.tcp + np.clip(error, -.08, .08))
        yield from self._hold("release_handle_held_mug", -1., 11)
        yield from self._move("withdraw_from_mug_handle", self.tcp + .13 * front, 30)
        self.rotation = self.reset_wrist_rotation.copy()
        yield from self._move("clear_microwave_front", self.tcp + .085 * UP, 16)

    def _insert_mug(self, name, target):
        # The cavity is accessible from its front. Lowering directly above the
        # heating region collides with the roof even with the door open.
        site = self.model.site(target).id
        orientation = self.data.site_xmat[site].reshape(3, 3)
        front = -orientation[:, 1]
        sideways = orientation[:, 0]
        target_center = self.position(target) - .035 * sideways + .020 * front
        staging = target_center + .165 * front
        staging[2] = max(self.tcp[2], target_center[2] + .14)
        yield from self._move("transfer_to_mouth", staging, 65)
        self.rotation = Rotation.from_rotvec(sideways * np.deg2rad(75)).as_matrix() @ self.rotation
        yield from self._hold("tilt_at_mouth", 1., 20)
        if not self._held(name):
            return
        offset = self.tcp - self.position(name)
        floor = target_center[2] - .072
        target_center[2] = floor + self.position(name)[2] - self._bounds(name)[0][2] + .006
        final = target_center + offset
        entry = final + .15 * front
        yield from self._move("lower_outside_mouth", entry, 38)
        yield from self._move("insert_through_mouth", final, 52)
        yield from self._hold("release_inserted", -1., 10)
        yield from self._move("retreat_from_mouth", self.tcp + .15 * front, 40)
        yield from self._move("clear_shell", self.tcp + UP * .10, 23)

    def _follow_microwave_handle(self, handle_at, height, steps, tolerance):
        for _ in range(steps):
            goal = handle_at() + UP * height
            if np.linalg.norm(self.tcp - goal) < tolerance and np.linalg.norm(self.previous) < .2:
                return
            yield self._action(goal)

    def _seat_microwave_door(self, joint):
        site = self.model.site("microwave_1_heating_region").id
        frame = self.data.site_xmat[site].reshape(3, 3)
        front, up = -frame[:, 1], frame[:, 2]
        # Apply pressure to the panel away from its hinge and handle.
        panel = self.data.xanchor[joint] + .20 * frame[:, 0] + .02 * up
        outside = panel + .145 * front
        self.rotation = np.column_stack((np.cross(-front, up), -up, -front))
        yield from self._hold("close_empty_fingers_for_door_push", 1., 9)
        yield from self._move("reach_in_front_of_microwave_panel", outside, 40)
        yield from self._move("push_microwave_panel_closed", panel - .055 * front, 38)
        yield from self._move("back_off_closed_microwave_panel", outside, 24)

    def _articulate(self, predicate, name):
        state = self.env.object_states_dict[name]
        obj = self.env.get_object(getattr(state, "parent_name", name))
        ids = [self.model.joint(joint).id for joint in obj.joints]
        if hasattr(state, "parent_name"):
            site = self.model.site(name).id
            body = self.model.site_bodyid[site]
            ids = [joint for joint in ids if self.model.jnt_bodyid[joint] == body]
        if len(ids) != 1:
            raise ValueError(f"Expected one articulation joint for {name}, found {len(ids)}")
        joint = ids[0]
        body = self.model.jnt_bodyid[joint]
        axis = self.data.xaxis[joint].copy()
        anchor = self.data.xanchor[joint].copy()
        slide = int(self.model.jnt_type[joint]) == 2
        q = float(self.data.qpos[self.model.jnt_qposadr[joint]])
        lo, hi = self.model.jnt_range[joint]
        opening = predicate in {"open", "turnon"}
        extreme = lo if abs(lo) >= abs(hi) else hi
        target = extreme if opening else np.clip(0., lo, hi)
        candidates = [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == body]
        handles = [
            g for g in candidates
            if "handle" in (self.model.geom(g).name or "")
            or (self.model.geom_type[g] == 7 and self.model.geom_dataid[g] >= 0
                and "handle" in (self.model.mesh(self.model.geom_dataid[g]).name or ""))
        ]
        geoms = handles or [
            g for g in candidates if self.model.geom_contype[g] or self.model.geom_conaffinity[g]
        ]
        if not geoms:
            raise ValueError(f"No handle geometry for {name}")
        if slide:
            direction = axis * np.sign(extreme)
            handle = max((self.data.geom_xpos[g] for g in geoms), key=lambda p: np.dot(p, direction)).copy()
        else:
            handle = max((self.data.geom_xpos[g] for g in geoms), key=lambda p: np.linalg.norm(p-anchor)).copy()
        self.grip = -1.
        original_rotation = self.rotation.copy()
        if slide and predicate == "close" and name.endswith("_bottom_region"):
            # A vertical grasp can hit the work surface or the drawer above.
            # Present the closed fingers horizontally and push from the front.
            direction = axis * np.sign(q)
            front = max((self.data.geom_xpos[g] for g in candidates),
                        key=lambda point: np.dot(point, direction)).copy()
            self.grip = 1.
            start = front + .10 * direction - .015 * UP
            hover = start.copy()
            hover[2] = max(self.tcp[2], front[2] + .16)
            if self.tcp[2] < hover[2] - .015:
                yield from self._move("lift_above_drawer", np.r_[self.tcp[:2], hover[2]], 29)
            yield from self._move("approach_drawer_front", hover, 46)
            self.rotation = np.column_stack((np.cross(-direction, UP), -UP, -direction))
            yield from self._move("lower_to_drawer_front", start, 34)
            yield from self._move("push_drawer_closed", start - (.123 + abs(q)) * direction, 46)
            if not self.env._eval_predicate((predicate, name)):
                q_now = float(self.data.qpos[self.model.jnt_qposadr[joint]])
                new_front = front + axis * (q_now - q)
                self.rotation = self.rotation @ Rotation.from_euler("y", 12, degrees=True).as_matrix()
                restart = new_front + .080 * direction - .012 * UP
                yield from self._move("reposition_in_front_of_drawer", restart, 28)
                yield from self._move("push_drawer_closed", restart - (.110 + abs(q_now)) * direction, 45)
            self.rotation = original_rotation
            yield from self._move("retreat_drawer_front", self.tcp + direction * .07 + UP * .035, 20)
            return
        if "stove" in name:
            handle = anchor + UP * .031
            yield from self._move("approach_knob", handle + UP * .09, 55)
            yield from self._move("reach_knob", handle, 28)
            yield from self._hold("grip_knob", 1., 10)
            for angle in np.linspace(0, target - q, 7)[1:]:
                self.rotation = Rotation.from_rotvec(axis * angle).as_matrix() @ original_rotation
                yield from self._hold("turn_knob", 1., 9)
                if self.env._eval_predicate((predicate, name)):
                    break
            yield from self._hold("release_knob", -1., 6)
            self.rotation = original_rotation
            yield from self._move("retreat", self.tcp + UP * .08, 22)
            return
        if slide:
            frame = np.column_stack((UP, np.cross(-direction, UP), -direction))
            opening_middle = opening and name == "wooden_cabinet_1_middle_region"
            retry_middle = False
            if opening_middle and self.retry_middle_drawer:
                retry_middle = self.middle_drawer_attempts > 0
                self.middle_drawer_attempts += 1

            approach = handle + .085 * direction
            approach_steps = 55
            if retry_middle:
                # Move outside the fixture before trying the symmetric wrist
                # pose. The jaw axis stays aligned to the handle.
                clear = handle + .24 * direction - .16 * np.cross(direction, UP) + .20 * UP
                self.rotation = PANDA_TABLETOP_ROTATION
                yield from self._move("clear_middle_drawer_fixture", clear, 48)
                frame = frame @ Rotation.from_euler("z", 180, degrees=True).as_matrix()
                approach_steps = 45
            self.rotation = frame
            if opening_middle and not retry_middle and not self.recovery:
                self.rotation = self._nearer_symmetric_wrist(frame)
            yield from self._move("approach_handle", approach + UP * .07, approach_steps)
            if opening and self.retry_middle_drawer:
                # Let the gripper face the bar before lowering into the fixture.
                hover = approach + .07 * UP
                self.stage = "settle_slide_wrist"
                for _ in range(23):
                    wrist = self.data.site_xmat[self.robot.eef_site_id].reshape(3, 3)
                    if Rotation.from_matrix(self.rotation @ wrist.T).magnitude() < .17:
                        break
                    yield self._action(hover)
            yield from self._move("lower_to_handle", approach, 25)
        closing_microwave = predicate == "close" and name == "microwave_1"
        if closing_microwave:
            # Contact on the way to the handle can move the hinge.
            def current_handle():
                current_q = float(self.data.qpos[self.model.jnt_qposadr[joint]])
                return anchor + Rotation.from_rotvec(axis * (current_q - q)).apply(handle - anchor)

            self.stage = "follow_above_handle"
            yield from self._follow_microwave_handle(current_handle, .065, 60, .009)
            if self._closing_microwave and self._use_mug_clearance and np.linalg.norm(self.tcp - current_handle() - .065 * UP) > .095:
                # Return via the space in front of the cavity so the wrist can
                # adopt a top-down pose before trying the extended handle again.
                site = self.model.site("microwave_1_heating_region").id
                oven_frame = self.data.site_xmat[site].reshape(3, 3)
                middle = self.data.site_xpos[site] - .30 * oven_frame[:, 1] + .17 * UP
                self.rotation = self.data.site_xmat[self.robot.eef_site_id].reshape(3, 3).copy()
                yield from self._move("back_to_microwave_workspace", middle, 52)
                self.rotation = PANDA_TABLETOP_ROTATION.copy()
                yield from self._hold("align_for_microwave_handle", -1., 32)
                self.stage = "follow_above_handle"
                yield from self._follow_microwave_handle(current_handle, .065, 47, .009)
            self.stage = "follow_down_to_handle"
            yield from self._follow_microwave_handle(current_handle, 0., 30, .008)
        else:
            if not slide:
                yield from self._move("approach_handle", handle + UP * .065, 50)
            yield from self._move("reach_handle", handle, 25)
        yield from self._hold("grip_handle", 1., 8)
        if slide:
            yield from self._move("slide", handle + axis * (target - q), 50)
        else:
            arc_start = float(self.data.qpos[self.model.jnt_qposadr[joint]]) if closing_microwave else q
            grasp_rotation = self.rotation.copy()
            for q_target in np.linspace(arc_start, target, 9)[1:]:
                position = anchor + Rotation.from_rotvec(axis * (q_target - q)).apply(handle - anchor)
                if closing_microwave:
                    # Follow part of the handle's rotation to preserve the pinch
                    # while keeping the wrist within the Panda's range.
                    angle = 0.4 * (q_target - arc_start)
                    self.rotation = Rotation.from_rotvec(axis * angle).as_matrix() @ grasp_rotation
                yield from self._move("turn", position, 10)
        yield from self._hold("release_handle", -1., 6)
        if slide:
            yield from self._move("back_from_handle", self.tcp + direction * .07, 20)
        self.rotation = original_rotation
        yield from self._move("retreat", self.tcp + UP * .08, 22)
        if (
            closing_microwave and self._carry_grasp_profile in {"microwave_door_clearance", "microwave_deep_seat"}
            and self.data.qpos[self.model.jnt_qposadr[joint]] > -.5
            and not self.env._eval_predicate((predicate, name))
        ):
            yield from self._seat_microwave_door(joint)

    def _push_plate_in_short_strokes(self, name, target, *, inner_rim=False):
        desired = self.position(target)
        original_rotation = self.rotation.copy()
        inner_rim = inner_rim or self._carry_grasp_profile == "inner_plate_strokes"
        contact_radius = .62 if inner_rim else .87
        contact_height = .002 if inner_rim else .007
        for _ in range(3):
            center = self.position(name)
            delta = desired - center
            delta[2] = 0.
            distance = np.linalg.norm(delta)
            if distance < .01 or self.env._eval_predicate(("on", name, target)):
                break
            direction = delta / distance
            lower, upper = self._bounds(name)
            radius = (upper[:2] - lower[:2]).min() * .5
            angle = np.arctan2(direction[1], direction[0])
            wrist = Rotation.from_rotvec(UP * (angle - np.pi / 2)).as_matrix() @ PANDA_TABLETOP_ROTATION
            self.rotation = Rotation.from_rotvec(np.cross(UP, direction) * np.deg2rad(28)).as_matrix() @ wrist
            start = center - direction * radius * contact_radius
            start[2] = lower[2] + contact_height
            self.grip = 1.
            hover = start + .11 * UP
            yield from self._move("hover_over_plate_contact", hover, 38)
            yield from self._settle_grasp_wrist(hover)
            yield from self._move("probe_plate_rim", start, 32, .005)
            initial = self.position(name)
            best = 0.
            idle = 0
            self.stage = "push_with_contact_watch"
            for _ in range(65):
                travelled = float(np.dot(self.position(name) - initial, direction))
                if travelled > best + .001:
                    best = travelled
                    idle = 0
                else:
                    idle += 1
                if idle > 18 or self.env._eval_predicate(("on", name, target)):
                    break
                yield self._action(start + direction * (max(0., travelled) + .031))
            yield from self._move("clear_plate_for_next_stroke", self.tcp + .085 * UP, 16)
        self.rotation = original_rotation

    def _slide_plate_clear(self, name, target, *, heading_offset):
        poses = self._rank_tableware_rim_grasps(name)
        if not poses:
            return

        wrist = self.rotation.copy()
        # Sample a close alternative to the highest-ranked pinch. The pose
        # rank estimates static contact before the plate moves in the jaws.
        _, point, hover, self.rotation = poses[min(2, len(poses) - 1)]
        self.grip = -1.
        yield from self._move("approach_plate_rim", hover, 46)
        yield from self._settle_grasp_wrist(hover)
        yield from self._move("descend_to_plate_rim", point, 42, .004)
        yield from self._hold("grasp_plate_rim", 1., 18)
        if self._held(name):
            initial = self.position(name)
            direction = self.position(target) - initial
            direction[2] = 0.
            distance = np.linalg.norm(direction)
            if distance > .01:
                direction = Rotation.from_rotvec(UP * heading_offset).apply(direction / distance)
                height = self.tcp[2]
                self.stage = "slide_plate_clear_of_obstruction"
                for _ in range(72):
                    if np.dot(self.position(name) - initial, direction) > .11:
                        break
                    yield self._action(np.r_[self.tcp[:2] + .020 * direction[:2], height])
            yield from self._hold("release_extracted_plate", -1., 10)
            yield from self._move("clear_extracted_plate", self.tcp + .085 * UP, 26)
        else:
            yield from self._hold("release_failed_plate_grasp", -1., 6)
        self.rotation = wrist

    def _slide_plate_with_oblique_rim_pinch(
        self, name, target, *, pitch, tilt_heading, pose_rank, heading, travel,
        max_steps, preshape=2, depth=.003,
    ):
        direction = self.position(target) - self.position(name)
        direction[2] = 0.
        distance = np.linalg.norm(direction)
        if distance < .01:
            return
        direction /= distance
        tilt_axis = Rotation.from_rotvec(UP * tilt_heading).apply(direction)
        tilt = Rotation.from_rotvec(np.cross(UP, tilt_axis) * pitch).as_matrix()
        poses = self._rank_tableware_rim_grasps(name, plate_tilt=tilt)
        if not poses:
            return

        wrist = self.rotation.copy()
        _, point, hover, self.rotation = poses[min(pose_rank, len(poses) - 1)]
        point = point - depth * UP
        self.grip = -1.
        yield from self._move("hover_for_oblique_plate_grasp", hover, 50)
        yield from self._settle_grasp_wrist(hover)
        if preshape:
            yield from self._hold("preshape_oblique_plate_grasp", 1., preshape)
            self.grip = 0.
        yield from self._move("approach_oblique_plate_grasp", point, 45, .004)
        self.grip = 1.
        self.stage = "pinch_oblique_plate_rim"
        for _ in range(20):
            yield self._action(point)
            if self._held(name):
                break
        if self._held(name):
            initial = self.position(name)
            pull = Rotation.from_rotvec(UP * heading).apply(direction)
            height = self.tcp[2] + .003
            self.stage = "slide_plate_along_table"
            for _ in range(max_steps):
                if np.dot(self.position(name) - initial, pull) > travel:
                    break
                yield self._action(np.r_[self.tcp[:2] + .020 * pull[:2], height])
        yield from self._hold("release_oblique_plate_rim", -1., 10)
        yield from self._move("clear_oblique_plate_rim", self.tcp + .09 * UP, 24)
        self.rotation = wrist

    def _finish_plate_push_from_live_pose(self, name, target):
        for stroke in range(3):
            if self.env._eval_predicate(("on", name, target)):
                return
            center = self.position(name)
            direction = self.position(target) - center
            direction[2] = 0.
            distance = np.linalg.norm(direction)
            if distance < .004:
                return
            direction /= distance
            lower, _ = self._bounds(name)
            contact = center - .054 * direction
            contact[2] = lower[2] + .003 + .006
            yaw = np.arctan2(direction[1], direction[0]) - np.pi / 2
            self.rotation = Rotation.from_rotvec(UP * yaw).as_matrix() @ PANDA_TABLETOP_ROTATION
            self.grip = 1.
            hover = contact + .090 * UP
            yield from self._move("hover_for_low_plate_push", hover, 27)
            yield from self._settle_grasp_wrist(hover)
            yield from self._move("reach_low_plate_contact", contact, 22, .006)
            length = .18 if stroke == 0 else min(.18, distance + .035)
            yield from self._move("sweep_plate_toward_goal", contact + length * direction, 45, .009)
            yield from self._move("clear_low_plate_push", self.tcp + .055 * UP, 15)

    def _push(self, name, target):
        if self._carry_grasp_profile == "slide_plate_low_finish":
            yield from self._slide_plate_with_oblique_rim_pinch(
                name, target, pitch=1.25, tilt_heading=-.35, pose_rank=6, heading=.65,
                travel=.165, max_steps=110, preshape=0, depth=0.,
            )
            if not self.env._eval_predicate(("on", name, target)):
                yield from self._slide_plate_with_oblique_rim_pinch(
                    name, target, pitch=.38, tilt_heading=0., pose_rank=0, heading=0.,
                    travel=.165, max_steps=110, depth=.006,
                )
            yield from self._finish_plate_push_from_live_pose(name, target)
            return
        if self._carry_grasp_profile == "slide_plate_regrasp":
            # Clear the cabinet first, then recompute the second pinch from
            # the measured resting pose and slide toward the destination.
            yield from self._slide_plate_with_oblique_rim_pinch(
                name, target, pitch=1.04, tilt_heading=-.8, pose_rank=6, heading=.72,
                travel=.165, max_steps=110, preshape=0, depth=0.,
            )
            if not self.env._eval_predicate(("on", name, target)):
                yield from self._slide_plate_with_oblique_rim_pinch(
                    name, target, pitch=.70, tilt_heading=-.8, pose_rank=2, heading=0., travel=.165, max_steps=110,
                )
            if not self.env._eval_predicate(("on", name, target)):
                yield from self._push_plate_in_short_strokes(name, target, inner_rim=True)
            return
        if self._carry_grasp_profile in {"slide_plate_oblique", "slide_plate_wide_clearance"}:
            if self._carry_grasp_profile == "slide_plate_wide_clearance":
                yield from self._slide_plate_with_oblique_rim_pinch(
                    name, target, pitch=.38, tilt_heading=0., pose_rank=0, heading=-.82, travel=.160, max_steps=110,
                )
            else:
                yield from self._slide_plate_with_oblique_rim_pinch(
                    name, target, pitch=.55, tilt_heading=.8, pose_rank=1, heading=-.65, travel=.110, max_steps=66,
                )
            for _ in range(2):
                if self.env._eval_predicate(("on", name, target)):
                    break
                yield from self._push_plate_in_short_strokes(name, target)
            return
        if self._carry_grasp_profile in {"slide_plate_right", "slide_plate_left"}:
            heading_offset = -.65 if self._carry_grasp_profile == "slide_plate_right" else .65
            yield from self._slide_plate_clear(name, target, heading_offset=heading_offset)
            yield from self._push_plate_in_short_strokes(name, target)
            return
        if self._carry_grasp_profile in ("short_plate_strokes", "inner_plate_strokes"):
            yield from self._push_plate_in_short_strokes(name, target)
            return
        point = self.position(name)
        goal = self.position(target)
        direction = goal - point
        direction[2] = 0.
        separation = np.linalg.norm(direction)
        if separation < .004:
            return
        direction /= separation
        low, high = self._bounds(name)
        original_rotation = self.rotation.copy()
        # Approach above adjacent objects, then contact the inside of the plate rim
        # with the narrow face of the closed gripper.
        wrist = original_rotation
        if not self.recovery and Rotation.from_matrix(PANDA_TABLETOP_ROTATION @ wrist.T).magnitude() > .15:
            wrist = PANDA_TABLETOP_ROTATION
        self.rotation = Rotation.from_rotvec(UP * (np.pi / 2)).as_matrix() @ wrist
        self.grip = 1.
        # A shallow pass can skim over the rim. Approach closer to the
        # outer edge and keep contact through the receiving region.
        low_sweep = self._carry_grasp_profile == "low_rim_sweep"
        radius = .070 if low_sweep else .050
        point -= direction * radius
        point[2] = low[2] + (.002 if low_sweep else .008)
        hover = np.r_[point[:2], max(self.tcp[2], high[2] + .22)]
        yield from self._move("approach_push", hover, 64)
        yield from self._move("lower_to_push", point, 38, .005)
        travel = separation + (radius + .065 if low_sweep else .055)
        yield from self._move("push", point + direction * travel, 85)
        self.rotation = original_rotation
        yield from self._move("retreat", self.tcp + UP * .08, 16)

    def _preview_expert_path(
        self, *, alternate_wrist=False, grasp_profile=0, until_placement=False, carry_grasp_profile=None,
        full_drawer_rollout=False, mirror_regrasp=False, drawer_clearance_path=False,
    ):
        shadow = self._wrapper.make_planning_env()
        if shadow is None:
            return None
        try:
            slide_tableware = carry_grasp_profile in {
                "slide_plate_right", "slide_plate_left", "slide_plate_oblique", "slide_plate_wide_clearance",
                "slide_plate_regrasp", "slide_plate_low_finish", "slide_bowl_rim",
            }
            expert = LiberoExpert(shadow, preview_drawer_paths=False, motion_profile=self.motion_profile)
            # Reset replicas must agree before their kinematic scores are comparable.
            fields = ("qpos", "qvel", "act", "ctrl", "qacc_warmstart")
            states = [(getattr(self.data, field), getattr(expert.data, field)) for field in fields]
            # The RGB and headless loaders can differ by round-off in the
            # contact warm start after reset, even for identical initial states.
            if (
                self._preview_low_carton or self._preview_pair_carton_layout
                or carry_grasp_profile == "tipped_pot_grasp" or slide_tableware
            ):
                matches = all(np.allclose(live, replica, rtol=0., atol=1e-11) for live, replica in states)
            else:
                matches = all(np.array_equal(live, replica) for live, replica in states)
            if not matches:
                return None
            expert._alternate_drawer_wrist = alternate_wrist
            expert._drawer_grasp_profile = grasp_profile
            expert._drawer_mirror_regrasp = mirror_regrasp
            expert._drawer_clearance_path = drawer_clearance_path
            if carry_grasp_profile is not None:
                expert._carry_grasp_profile = carry_grasp_profile
            while True:
                action = expert.action()
                if carry_grasp_profile is not None:
                    if expert._transfer_ready and not (
                        expert._preview_carton_carry or expert.approach_upright_book or expert._preview_cabinet_release or expert._preview_bowl_surface
                    ):
                        return 0.
                elif until_placement:
                    if expert._drawer_placement_ready:
                        return 0.
                elif not full_drawer_rollout and expert._drawer_descent_error is not None:
                    return expert._drawer_descent_error + .15 * expert._drawer_opening_shortfall
                if expert.failure:
                    return np.inf
                _, _, done, timeout, info = shadow.step(action)
                if done and info["is_success"] and full_drawer_rollout:
                    if not mirror_regrasp and grasp_profile != 4:
                        return 0.
                    _, name, _ = expert.env.parsed_problem["goal_state"][0]
                    for _ in range(60 if grasp_profile == 4 else 24):
                        shadow._env.step(expert.action())
                    return 0. if shadow._env.check_success() and not expert._held(name) else np.inf
                if done and info["is_success"] and carry_grasp_profile in {"microwave_door_clearance", "microwave_deep_seat"}:
                    _, mug, _ = next(goal for goal in expert.env.parsed_problem["goal_state"] if goal[0] == "in")
                    for _ in range(60):
                        shadow._env.step(expert.action())
                    return 0. if shadow._env.check_success() and not expert._held(mug) else np.inf
                if done and info["is_success"] and (slide_tableware or carry_grasp_profile in {
                    "tilted_carton_direct", "clear_low_carton_neighbor", "clear_carton_pair", "tipped_pot_grasp",
                }):
                    objects = [
                        goal[1] for goal in expert.env.parsed_problem["goal_state"]
                        if goal[0] in {"on", "in"}
                    ]
                    for _ in range(60):
                        shadow._env.step(expert.action())
                    return 0. if shadow._env.check_success() and not any(expert._held(name) for name in objects) else np.inf
                if done and info["is_success"] and carry_grasp_profile in {"rack_bottle_x", "rack_bottle_y", "tilted_clear_carton"}:
                    _, name, _ = expert.env.parsed_problem["goal_state"][0]
                    if expert._held(name):
                        return np.inf
                    # The wrapper has terminated; only advance the isolated
                    # simulator to check that the released object stays in place.
                    for _ in range(24):
                        shadow._env.step(expert.action())
                    return 0. if shadow._env.check_success() and not expert._held(name) else np.inf
                if done and info["is_success"] and (
                    expert._preview_dual_moka or expert._preview_plate_push or expert._preview_mug_carry
                    or expert._preview_carton_carry or expert.approach_upright_book or expert._preview_cabinet_release or expert._preview_bowl_surface
                    or until_placement
                ):
                    return 0.
                if expert._preview_milk_carry and expert.stage in {"release", "retreat"}:
                    _, carton, basket = expert.env.parsed_problem["goal_state"][0]
                    if not expert._held(carton) and expert.env._eval_predicate(("in", carton, basket)):
                        return 0.
                check_release = (
                    expert._preview_object_order or expert._preview_constrained_bowl or expert._preview_axis_grasp
                    or expert._preview_dual_moka
                )
                if check_release and carry_grasp_profile != "tipped_pot_grasp" and expert.stage in {"release", "retreat"}:
                    goals = expert.env.parsed_problem["goal_state"]
                    if all(expert.env._eval_predicate(tuple(goal)) and not expert._held(goal[1]) for goal in goals):
                        return 0.
                if done or timeout:
                    return np.inf
        finally:
            shadow.close()

    def _preview_top_drawer_wrist(self):
        nominal = self._preview_expert_path()
        if nominal is None:
            return False
        alternate = self._preview_expert_path(alternate_wrist=True)
        return alternate is not None and alternate < nominal

    def _preview_top_drawer_grasp(self):
        # Keep the nominal grasp if it can carry the bowl to the open drawer.
        selected = 0
        for profile in (0, 1, 2, 3):
            error = self._preview_expert_path(grasp_profile=profile, until_placement=True)
            if error is None:
                return selected
            if error == 0.:
                selected = profile
                break
        _, bowl, _ = self.env.parsed_problem["goal_state"][0]
        if self.position(bowl)[0] > .17:
            outcome = self._preview_expert_path(grasp_profile=selected, full_drawer_rollout=True)
            if outcome is not None and outcome != 0.:
                if self._preview_expert_path(grasp_profile=4, full_drawer_rollout=True) == 0.:
                    return 4
        return selected

    @staticmethod
    def _is_plate_push(goal):
        return (
            len(goal) == 3 and goal[0] == "on"
            and goal[1].startswith("plate_") and goal[2].endswith("_stove_front_region")
        )

    def _preview_carry_grasp(self):
        if self._preview_moka_carry:
            profiles = ("nominal", "symmetric", "lid_knob", "low_lid_knob")
        elif self._preview_dual_moka:
            profiles = ("nominal", "reverse_order", "low_lid_knob", "wider_pots", "tipped_pot_grasp")
        elif self._preview_plate_push:
            profiles = (
                "nominal", "low_rim_sweep", "short_plate_strokes", "inner_plate_strokes",
                "slide_plate_right", "slide_plate_left", "slide_plate_oblique", "slide_plate_wide_clearance",
                "slide_plate_regrasp", "slide_plate_low_finish",
            )
        elif self._preview_mug_carry:
            profiles = ("nominal", "direct_mug_entry")
            if self._closing_microwave:
                profiles += ("steeper_handle", "lift_before_handle")
            profiles += ("microwave_door_clearance", "microwave_deep_seat")
        elif self._preview_carton_carry:
            profiles = ("nominal", "tilted_clear_carton", "clear_carton", "staged_bowl_relocation", "axis_carton_entry")
            if any(
                target in self.env.objects_dict and self._bowl_needs_relocation(target)
                for predicate, carton, *targets in self.env.parsed_problem["goal_state"]
                for target in targets
                if predicate in {"in", "on"} and carton.startswith("cream_cheese") and "bowl" in target
            ):
                profiles += ("tilted_carton_direct",)
        elif self._preview_milk_carry:
            profiles = ("nominal", "carton_faces")
        elif self._preview_object_order:
            profiles = ("nominal", "reverse_order")
            if self.two_small_boxes:
                profiles += ("carton_faces",)
            if self._preview_pair_carton_layout:
                profiles += ("clear_carton_pair",)
        elif self._preview_low_carton:
            profiles = ("nominal", "clear_low_carton_neighbor")
        elif self._preview_axis_grasp:
            profiles = ("nominal", "axis_aligned")
            if any(
                goal[0] == "on" and "wine_bottle" in goal[1] and "wine_rack" in goal[2]
                for goal in self.env.parsed_problem["goal_state"]
            ):
                profiles += ("rack_bottle_y", "rack_bottle_x")
        elif self.approach_upright_book:
            profiles = ("nominal", "low_hover", "clear_book_neighbor")
        elif self._preview_constrained_bowl:
            profiles = ("nominal", "low_hover", "symmetric", "wide", "topdown", "near_rim")
        else:
            profiles = ("nominal", "low_hover", "symmetric", "wide")
            if self._preview_cabinet_release:
                profiles += ("collision_symmetric_rim", "collision_wide_rim", "recenter_bowl")
        if self._preview_bowl_surface:
            profiles += ("collision_symmetric_rim", "collision_wide_rim", "recenter_bowl")
            if self._wrapper.task.startswith(("put_the_bowl_on_the_plate_", "put_the_bowl_on_the_stove_")):
                profiles += ("slide_bowl_rim",)
        for profile in profiles:
            error = self._preview_expert_path(carry_grasp_profile=profile)
            if error is None:
                break
            if error == 0.:
                return profile
        return "nominal"

    def _pull_top_drawer_for_bowl(self, target, *, staged=False, mirror=False):
        site = self.model.site(target).id
        body = self.model.site_bodyid[site]
        joint = self.model.body_jntadr[body]
        address = self.model.jnt_qposadr[joint]
        outward = -self.data.xaxis[joint].copy()
        handle = self.position(target) + .112 * outward + np.array([.020, 0., .005])
        self.rotation = np.column_stack((UP, np.cross(-outward, UP), -outward))
        if self._drawer_mirror_regrasp:
            self.rotation = self.rotation @ Rotation.from_euler("z", np.pi).as_matrix()
        self.rotation = self.rotation @ Rotation.from_euler("y", -20, degrees=True).as_matrix()
        standoff = handle + .077 * outward
        if staged:
            if mirror:
                # Symmetric jaws can revisit the same handle without the original wrist roll.
                self.rotation = self.rotation @ Rotation.from_euler("z", np.pi).as_matrix()
            self.stage = "settle_handle_wrist"
            waypoint = self.tcp
            for _ in range(48 if mirror else 31):
                wrist = self.data.site_xmat[self.robot.eef_site_id].reshape(3, 3)
                if Rotation.from_matrix(self.rotation @ wrist.T).magnitude() < .19:
                    break
                yield self._action(waypoint)
            yield from self._move("top_safe_handle_hover", standoff + .11 * UP + .04 * outward, 44)
            yield from self._move("top_handle_hover", standoff + .045 * UP, 28)
        else:
            if self.route is not None and self.motion_profile == "clearance":
                breadth, side = self.route
                if breadth > .49:
                    via = self.tcp + .47 * (standoff - self.tcp)
                    via[:2] += [side * .12, -.120]
                    via[2] += .07 * breadth
                    wrist = self.rotation
                    self.rotation = self.reset_wrist_rotation
                    self.stage = "clear_handle_corridor"
                    for _ in range(int(46 + 5 * breadth)):
                        path = via - self.tcp
                        if np.linalg.norm(path) < .012:
                            break
                        yield self._action(self.tcp + path * min(1., .0095 / np.linalg.norm(path)))
                    self.rotation = wrist
            if self._alternate_drawer_wrist and not self._drawer_mirror_regrasp:
                self.rotation = self._nearer_symmetric_wrist(self.rotation)
            yield from self._move("top_handle_hover", standoff + .045 * UP, 38)
        yield from self._move("top_handle_lower", standoff, 17)
        yield from self._move("top_handle_reach", handle, 30)
        reach_error = np.linalg.norm(self.tcp - handle)
        if self.robot_drawer_bowl and not staged and reach_error > .040:
            yield from self._hold("release_missed_top_handle", -1., 5)
            yield from self._move("clear_missed_top_handle", self.tcp + .06 * outward + .075 * UP, 17)
            return False
        yield from self._hold("top_handle_close", 1., 12)
        pull_goal = self.tcp + .20 * outward + .02 * UP
        self.stage = "top_handle_pull"
        for _ in range(34):
            if self.data.qpos[address] <= -.150:
                break
            yield self._action(pull_goal)
        yield from self._hold("top_handle_release", -1., 6)
        yield from self._move("top_handle_clear", self.tcp + .045 * outward + .08 * UP, 15)
        return reach_error < .028

    def _grasp_relocated_drawer_bowl(self, name):
        nominal = PANDA_TABLETOP_ROTATION
        center = self.position(name)
        self.rotation = nominal
        self.grip = -1.
        outside = np.array([.085, max(.15, center[1] + .055), 1.225])
        yield from self._move("clear_open_drawer_for_relocated_bowl", outside, 33)
        base_yaw = np.arctan2(nominal[1, 0], nominal[0, 0])
        bearings = (np.pi, np.pi - .38, np.pi + .48)
        if self._drawer_grasp_profile == 1:
            bearings = (np.pi - .76, np.pi - .38, np.pi)
        for attempt, bearing in enumerate(bearings):
            center = self.position(name)
            radial = np.array([np.cos(bearing), np.sin(bearing), 0.])
            heading = (bearing - base_yaw + np.pi / 2) % np.pi - np.pi / 2
            wrist = Rotation.from_rotvec(UP * heading).as_matrix() @ nominal
            tilt = np.deg2rad(20 + attempt * 12 if center[0] < .29 else 35 + attempt * 13)
            self.rotation = Rotation.from_rotvec(np.cross(UP, radial) * tilt).as_matrix() @ wrist
            grasp = center + (.053 if attempt == 0 else .061) * radial + .040 * UP
            hover = grasp + .177 * UP
            if self._drawer_grasp_profile == 2:
                hover = grasp + .115 * UP + .03 * radial
            self.grip = -1.
            if self.tcp[2] < hover[2] - .016:
                yield from self._move("raise_for_relocated_bowl", np.r_[self.tcp[:2], hover[2]], 24)
            yield from self._move("hover_relocated_bowl", hover, 42)
            if np.linalg.norm(self.tcp[:2] - hover[:2]) < .044:
                yield from self._hold("preshape_relocated_bowl", 1., 2)
                self.grip = 0.
                yield from self._move("descend_relocated_bowl", grasp, 32, .008)
                if np.linalg.norm(self.tcp - grasp) < .032:
                    yield from self._hold("grasp_relocated_bowl", 1., 14)
                    if self._held(name):
                        yield from self._move("lift_relocated_bowl", self.tcp + .093 * UP, 21)
                        if self._held(name):
                            return
            yield from self._hold("release_relocated_bowl", -1., 5)
            yield from self._move("retreat_relocated_bowl", self.tcp + .069 * UP, 15)

    def _recover_drawer_bowl(self, name):
        yield from self._hold("release_lost_drawer_bowl", -1., 5)
        self.rotation = Rotation.from_rotvec(UP * .58).as_matrix() @ PANDA_TABLETOP_ROTATION
        direction = self.rotation[:, 0]
        grasp = self.position(name) + .053 * direction + .039 * UP
        yield from self._move("hover_dropped_drawer_bowl", grasp + .100 * UP, 26)
        yield from self._hold("preshape_dropped_drawer_bowl", 1., 2)
        self.grip = 0.
        yield from self._move("descend_dropped_drawer_bowl", grasp, 24, .007)
        if np.linalg.norm(self.tcp - grasp) < .023:
            yield from self._hold("recover_drawer_bowl", 1., 13)
            yield from self._move("lift_recovered_drawer_bowl", self.tcp + .058 * UP, 17)

    def _stage_bowl_before_opening_drawer(self, name):
        nominal = self.rotation.copy()
        lower, _ = self._bounds(name)
        yield from self._grasp_oblique_bowl_rim(name)
        if self._held(name):
            origin = self.data.xpos[self.model.body("robot0_base").id]
            direction = origin - self.position(name)
            direction[2] = 0.
            direction /= np.linalg.norm(direction)
            yield from self._move("bring_bowl_inward_before_opening", self.tcp + .16 * direction, 48)
            height = self._bounds(name)[0][2] - lower[2]
            yield from self._move("set_bowl_down_before_opening", self.tcp - max(0., height - .008) * UP, 35)
            yield from self._hold("release_staged_bowl", -1., 10)
            yield from self._move("clear_staged_bowl", self.tcp + .11 * UP, 28)
        self.rotation = nominal

    def _fill_drawer_after_staging_bowl(self, name, target):
        # Grasp the relocated bowl with the drawer closed so the forearm can
        # pass through the space the extended drawer would occupy.
        self._drawer_grasp_profile = 2
        wrist = self.rotation.copy()
        rest, _ = self._bounds(name)
        site = self.model.site(target).id
        body = self.model.site_bodyid[site]
        joint = self.model.body_jntadr[body]
        address = self.model.jnt_qposadr[joint]
        outward = -self.data.xaxis[joint].copy()
        left = np.cross(UP, outward)
        staging = self.position(target) + .350 * outward + .106 * left
        yield from self._grasp_relocated_drawer_bowl(name)
        if not self._held(name):
            return
        travel = staging - self.position(name)
        travel[2] = .035
        yield from self._move("stage_bowl_before_opening", self.tcp + travel, 44)
        lower, _ = self._bounds(name)
        yield from self._move("seat_staged_bowl_on_table", self.tcp - max(0., lower[2] - rest[2] - .008) * UP, 30)
        yield from self._hold("release_staged_bowl", -1., 10)
        yield from self._move("clear_staged_bowl_before_opening", self.tcp + .13 * UP, 24)
        self.rotation = wrist
        self._drawer_mirror_regrasp = True
        yield from self._pull_top_drawer_for_bowl(target)
        self._drawer_mirror_regrasp = False
        if self.data.qpos[address] > -.085:
            return
        self.rotation = wrist
        yield from self._grasp_relocated_drawer_bowl(name)
        if self._held(name):
            yield from self._place_bowl_in_top_drawer(name, target, address, .035)

    def _fill_open_top_drawer(self, name, target):
        if self._drawer_grasp_profile == 4:
            yield from self._fill_drawer_after_staging_bowl(name, target)
            return
        if self._drawer_grasp_profile == 3 and self.position(name)[0] > .17:
            yield from self._stage_bowl_before_opening_drawer(name)
        reached_handle = yield from self._pull_top_drawer_for_bowl(target)
        site = self.model.site(target).id
        body = self.model.site_bodyid[site]
        address = self.model.jnt_qposadr[self.model.body_jntadr[body]]
        if self.robot_drawer_bowl and self.data.qpos[address] > -.105:
            self.rotation = self.reset_wrist_rotation
            yield from self._move("clear_failed_top_handle", self.tcp + .08 * UP, 20)
            clear = np.array([-.116, .109, 1.294]) if reached_handle else np.array([-.16, .10, 1.24])
            yield from self._move("clear_robot_initial_pose", clear, 33)
            yield from self._pull_top_drawer_for_bowl(target, staged=True, mirror=reached_handle)
        self._drawer_opening_shortfall = max(0., self.data.qpos[address] + .105)
        if self.robot_drawer_bowl and self.data.qpos[address] <= -.145:
            # With the drawer fully extended, use the calibrated grasp pose
            # to keep the palm clear of the drawer while picking up the bowl.
            self.reset_wrist_rotation = self.top_drawer_reference_wrist
        # Translate around the drawer front before turning the wrist down.
        # Turning earlier brings the palm over the drawer and blocks the descent.
        clear = np.array([self.tcp[0], 0.18, 1.19])
        yield from self._move("clear_front_of_top_drawer", clear, 21)
        clear[0] = -0.17
        if self.route and self.motion_profile == "clearance":
            self.rotation = self.reset_wrist_rotation
        yield from self._move("clear_left_of_top_drawer", clear, 24)
        self.rotation = self.reset_wrist_rotation
        self.stage = "restore_bowl_grasp_wrist"
        for _ in range(24):
            rotation = self.data.site_xmat[self.robot.eef_site_id].reshape(3, 3)
            angle = Rotation.from_matrix(self.rotation @ rotation.T).magnitude()
            if angle < .18 and np.linalg.norm(self.tcp - clear) < .014:
                break
            yield self._action(clear)

        if self.moved_drawer_bowl and self.position(name)[0] > .17:
            yield from self._grasp_relocated_drawer_bowl(name)
            if self._held(name):
                yield from self._move("lift_relocated_bowl_above_drawer", np.r_[self.tcp[:2], 1.24], 27)
                self.rotation = Rotation.from_rotvec(UP * .62).as_matrix() @ self.reset_wrist_rotation
                yield from self._move("carry_relocated_bowl_round_drawer", np.array([.07, .11, 1.24]), 34)
                if self._held(name):
                    yield from self._place_bowl_in_top_drawer(name, target, address, .049, far_bowl=True)
            return
        # The Plus benchmark uses 30 settling steps. Approaching the rim
        # from the side gives the gripper clearance from the open drawer.
        if self.perturbed_top_drawer:
            yaw, hover, approach_steps, forward = .62, .12, 48, .053
        else:
            yaw, hover, approach_steps, forward = -.33, .10, 31, .045
        self.rotation = Rotation.from_rotvec(UP * yaw).as_matrix() @ self.reset_wrist_rotation
        direction = self.rotation[:, 0].copy()
        direction[2] = 0.
        grasp = self.position(name) + .053 * direction + .039 * UP
        hover_point = grasp + hover * UP
        if self.robot_drawer_bowl:
            self.rotation = self._nearer_symmetric_wrist(self.rotation)
        yield from self._move("bowl_hover", hover_point, approach_steps)
        if self.robot_drawer_bowl:
            yield from self._settle_grasp_wrist(hover_point)
        yield from self._hold("bowl_preshape", 1., 2)
        self.grip = 0.
        yield from self._move("bowl_descend", grasp, 22, .006)
        self._drawer_descent_error = float(np.linalg.norm(self.tcp - grasp))
        yield from self._hold("bowl_grasp", 1., 12 if self.robot_drawer_bowl else 8)
        if self.robot_drawer_bowl:
            for _ in range(3):
                yield from self._move("bowl_lift", self.tcp + .025 * UP, 11)
        else:
            yield from self._move("bowl_lift", self.tcp + .068 * UP, 18)
        if self._drawer_mirror_regrasp and not self._held(name):
            yield from self._grasp_oblique_bowl_rim(name)
        yield from self._place_bowl_in_top_drawer(name, target, address, forward)

    def _level_bowl_clear_of_drawer(self, name, outward):
        # The rim grasp can leave the bowl tilted. Level it beyond the
        # extended drawer, where the bowl is free to rotate.
        yield from self._move("clear_drawer_with_bowl", self.tcp + .080 * outward, 24)
        bowl_up = self.data.xmat[self.env.obj_body_id[name]].reshape(3, 3)[:, 2]
        axis = np.cross(bowl_up, UP)
        norm = np.linalg.norm(axis)
        if norm > .01:
            angle = np.arctan2(norm, np.dot(bowl_up, UP))
            wrist = self.data.site_xmat[self.robot.eef_site_id].reshape(3, 3)
            self.rotation = Rotation.from_rotvec(angle * axis / norm).as_matrix() @ wrist
            yield from self._move("level_bowl_outside_drawer", self.tcp, 24)

    def _place_bowl_in_top_drawer(self, name, target, address, forward, *, far_bowl=False):
        if self._drawer_clearance_path:
            site = self.model.site(target).id
            body = self.model.site_bodyid[site]
            outward = -self.data.xaxis[self.model.body_jntadr[body]].copy()
        for attempt in range(2 if self.robot_drawer_bowl else 1):
            if attempt or not self._held(name):
                if not self.robot_drawer_bowl:
                    return
                yield from self._recover_drawer_bowl(name)
                if not self._held(name):
                    return
            if self.robot_drawer_bowl:
                opening = max(0., -self.data.qpos[address] - .115)
                forward = max(.028, .053 - .55 * opening)
                destination = self.position(target) + np.array([0., forward, .014])
            elif far_bowl:
                destination = self.position(target) + np.array([0., forward, .014])
            else:
                destination = self.position(target) + np.array([0., forward, -.010])
            if self._drawer_clearance_path:
                yield from self._level_bowl_clear_of_drawer(name, outward)
                # Use the moving tray as the reference. Its floor is below
                # the region center used by the official success predicate.
                destination = self.position(target) + (forward + .010) * outward - .025 * UP
            goal = self.tcp + destination - self.position(name)
            clearance = .130 if self._drawer_clearance_path else .058
            entry = goal + clearance * UP
            yield from self._move("lift_above_open_drawer", np.r_[self.tcp[:2], entry[2]], 24)
            if not self.robot_drawer_bowl or self._held(name):
                break
        else:
            return
        if self._drawer_clearance_path:
            # Align across the drawer while still outside its front wall.
            outside = entry + np.dot(self.tcp - entry, outward) * outward
            yield from self._move("align_across_open_drawer", outside, 28)
        yield from self._move("move_above_open_drawer", entry, 48 if far_bowl else 34)
        if far_bowl:
            self._drawer_placement_ready = self._held(name) and np.linalg.norm(self.tcp - entry) < .055
        opening_before_descent = self.data.qpos[address]
        closure_tolerance = .007 if opening_before_descent > -.090 else .014
        for action in self._move("place_inside_open_drawer", goal, 25):
            if (self.robot_drawer_bowl and self.data.qpos[address] > opening_before_descent + closure_tolerance
                    and self.data.qpos[address] > -.095 and self._held(name)):
                # Clear the lip before correcting the lateral position of the bowl.
                yield from self._move("clear_drawer_lip", self.tcp + .045 * UP, 22)
                site = self.model.site(target).id
                body = self.model.site_bodyid[site]
                joint = self.model.body_jntadr[body]
                outward = -self.data.xaxis[joint].copy()
                point = self.position(target) + .070 * outward + .026 * UP
                retry = self.tcp + point - self.position(name)
                yield from self._move("realign_above_drawer_lip", np.r_[retry[:2], self.tcp[2]], 22)
                yield from self._move("lower_bowl_without_shutting_drawer", retry, 19)
                break
            yield action
        yield from self._hold("release_inside_open_drawer", -1., 9)

    def _plan(self):
        goals = [tuple(goal) for goal in self.env.parsed_problem["goal_state"]]
        if self.fill_top_drawer and not self.recovery:
            if self.robot_drawer_bowl and self._preview_paths:
                self._alternate_drawer_wrist = self._preview_top_drawer_wrist()
                baseline = self._preview_expert_path(
                    alternate_wrist=self._alternate_drawer_wrist, full_drawer_rollout=True,
                )
                if baseline is not None and baseline != 0.:
                    mirrored = self._preview_expert_path(
                        alternate_wrist=self._alternate_drawer_wrist, full_drawer_rollout=True, mirror_regrasp=True,
                    )
                    if mirrored is not None and mirrored != 0.:
                        self._drawer_clearance_path = self._preview_expert_path(
                            alternate_wrist=self._alternate_drawer_wrist, full_drawer_rollout=True,
                            mirror_regrasp=True, drawer_clearance_path=True,
                        ) == 0.
                    self._drawer_mirror_regrasp = mirrored == 0. or self._drawer_clearance_path
            _, name, target = goals[0]
            if self.moved_drawer_bowl and self._preview_paths:
                self._drawer_grasp_profile = self._preview_top_drawer_grasp()
            yield from self._fill_open_top_drawer(name, target)
            if not self.env._check_success():
                self.failure = self.stage
            return
        if self._preview_carry and self._preview_paths:
            self._carry_grasp_profile = self._preview_carry_grasp()
        initial = self.env.parsed_problem["initial_state"]
        order = {"turnon": 0, "open": 1, "in": 2, "on": 2, "close": 3, "turnoff": 3}
        def priority(goal):
            if self.recovery and goal[0] in {"in", "on"} and self._held(goal[1]):
                return -1
            return order[goal[0]]

        reverse = self._carry_grasp_profile == "reverse_order"
        if self.independent_transfers and self.route[1] < 0:
            reverse = not reverse
        if reverse:
            goals.reverse()
        for _ in range(3):
            for goal in sorted(goals, key=priority):
                if self.env._eval_predicate(goal):
                    continue
                predicate, name, *args = goal
                if predicate == "close" and name == "microwave_1":
                    pending_contents = any(
                        other[0] == "in" and other[-1] == "microwave_1_heating_region"
                        and not self.env._eval_predicate(other) for other in goals
                    )
                    if pending_contents:
                        continue
                if predicate in {"open", "close", "turnon", "turnoff"}:
                    yield from self._articulate(predicate, name)
                    continue
                target = args[0]
                if self._is_plate_push(goal):
                    yield from self._push(name, target)
                    continue
                containers = [target] + [g[2] for g in initial if len(g) == 3 and tuple(g[:2]) == ("in", name)]
                for container in containers:
                    if "cabinet" in container and container.endswith(("_top_region", "_middle_region", "_bottom_region")):
                        if not self.env._eval_predicate(("open", container)):
                            yield from self._articulate("open", container)
                    if container.startswith("microwave") and not self.env._eval_predicate(("open", "microwave_1")):
                        yield from self._articulate("open", "microwave_1")
                occupied = sum(other[0] == "in" and len(other) == 3 and other[2] == target
                               and self.env._eval_predicate(other) for other in goals)
                yield from self._place(name, target, occupied)
            if self.env._check_success():
                return
        self.failure = self.stage

    def action(self):
        return next(self.plan, np.r_[np.zeros(6), self.grip].astype(np.float32))
