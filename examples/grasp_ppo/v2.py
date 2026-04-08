import argparse
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


@dataclass
class RewardWeights:
    distance: float = 0.5
    target_contact: float = 3.0
    dual_grip_force: float = 10.0
    grip_balance: float = 5.0
    arm_extend_gain: float = 1.0
    other_contact_penalty: float = 0.1
    grasp_bonus: float = 5.0
    lift_gain: float = 8.0
    success_bonus: float = 50.0
    close_bonus: float = 0.1
    progress_gain: float = 2.0
    close_gripper_gain: float = 0.1
    action_cost: float = 0.01


class StretchArmGraspEnv(gym.Env):
    metadata = {"render_modes": ["human", "none"], "render_fps": 60}

    initial_lift_ctrl: float = 1.0
    initial_arm_ctrl: float = 0.50

    def __init__(self, render_mode: str = "none", max_steps: int = 220):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.reward_weights = RewardWeights()

        scene_path = Path(__file__).resolve().parents[2] / "stretch_mujoco" / "models" / "scene.xml"
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)

        self.viewer = None
        self.step_count = 0
        self.episode_count = 0

        self.controlled_actuators = [
            "left_wheel_vel",
            "right_wheel_vel",
            "lift",
            "arm",
            "wrist_yaw",
            "gripper",
        ]
        self.actuator_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self.controlled_actuators]
        if any(i < 0 for i in self.actuator_ids):
            raise RuntimeError("Required actuators not found: left_wheel_vel, right_wheel_vel, lift, arm, wrist_yaw, gripper")

        self.action_scale = np.array([1.5, 1.5, 0.010, 0.012, 0.025, 0.012], dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)

        # qpos(6) + qvel(6) + gripper + base(3) + ee(3) + target(3) + other(3) + rel_target(3) + rel_other(3)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(31,),
            dtype=np.float32,
        )

        self.base_body_id = self._body_id("base_imu")
        self.ee_body_id = self._resolve_ee_body_id()
        self.target_body_id = self._body_id("object1")
        self.other_body_id = self._body_id("object2")
        self.initial_target_height = 0.0
        self.target_success_height = 0.03
        self.initial_lift_pos = 0.0
        self.initial_arm_pos = 0.0
        self.prev_target_dist = 0.0
        self.prev_arm_pos = 0.0
        self.prev_target_pos = np.zeros(3, dtype=np.float64)
        self.last_action_norm = 0.0

        self.gripper_body_ids = self._collect_gripper_body_ids()
        self.left_gripper_body_ids = self._collect_gripper_side_body_ids("left")
        self.right_gripper_body_ids = self._collect_gripper_side_body_ids("right")
        self.target_joint_id = int(self.model.body_jntadr[self.target_body_id])
        self.other_joint_id = int(self.model.body_jntadr[self.other_body_id])

    def _set_free_body_pose(self, joint_id: int, pos_xyz: np.ndarray) -> None:
        if joint_id < 0:
            return
        if int(self.model.jnt_type[joint_id]) != int(mujoco.mjtJoint.mjJNT_FREE):
            return
        qpos_adr = int(self.model.jnt_qposadr[joint_id])
        self.data.qpos[qpos_adr : qpos_adr + 3] = pos_xyz
        self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        qvel_adr = int(self.model.jnt_dofadr[joint_id])
        self.data.qvel[qvel_adr : qvel_adr + 6] = 0.0

    def _body_id(self, body_name: str) -> int:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            raise RuntimeError(f"Body not found: {body_name}")
        return body_id

    def _resolve_ee_body_id(self) -> int:
        candidates = ["link_grasp_center", "link_straight_gripper", "link_gripper_fingertip_left"]
        for name in candidates:
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id >= 0:
                return body_id
        raise RuntimeError("Could not find an end-effector body id")

    def _collect_gripper_body_ids(self) -> set[int]:
        ids = set()
        for i in range(self.model.nbody):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            if not name:
                continue
            if "gripper" in name or "fingertip" in name:
                ids.add(i)
        return ids

    def _collect_gripper_side_body_ids(self, side: str) -> set[int]:
        ids = set()
        for i in range(self.model.nbody):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            if not name:
                continue
            if side in name and ("gripper" in name or "finger" in name or "tip" in name):
                ids.add(i)
        return ids

    def _target_pos(self) -> np.ndarray:
        return self.data.xpos[self.target_body_id].copy()

    def _other_pos(self) -> np.ndarray:
        return self.data.xpos[self.other_body_id].copy()

    def _ee_pos(self) -> np.ndarray:
        return self.data.xpos[self.ee_body_id].copy()

    def _qpos_qvel(self) -> tuple[np.ndarray, np.ndarray]:
        qpos = np.array([self.data.actuator(aid).length[0] for aid in self.actuator_ids], dtype=np.float32)
        qvel = np.array([self.data.actuator(aid).velocity[0] for aid in self.actuator_ids], dtype=np.float32)
        return qpos, qvel

    def _base_pos(self) -> np.ndarray:
        return self.data.xpos[self.base_body_id].copy()

    def _is_contact(self, object_body_id: int) -> bool:
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            b1 = self.model.geom_bodyid[con.geom1]
            b2 = self.model.geom_bodyid[con.geom2]
            if (b1 in self.gripper_body_ids and b2 == object_body_id) or (
                b2 in self.gripper_body_ids and b1 == object_body_id
            ):
                return True
        return False

    def _contact_force_breakdown(self, object_body_id: int) -> tuple[float, float, float]:
        left_force = 0.0
        right_force = 0.0
        total_force = 0.0
        contact_force = np.zeros(6, dtype=np.float64)

        for i in range(self.data.ncon):
            con = self.data.contact[i]
            b1 = self.model.geom_bodyid[con.geom1]
            b2 = self.model.geom_bodyid[con.geom2]

            if b1 == object_body_id or b2 == object_body_id:
                other_body = b2 if b1 == object_body_id else b1
                mujoco.mj_contactForce(self.model, self.data, i, contact_force)
                force_magnitude = float(np.linalg.norm(contact_force[:3]))
                total_force += force_magnitude
                if other_body in self.left_gripper_body_ids:
                    left_force += force_magnitude
                elif other_body in self.right_gripper_body_ids:
                    right_force += force_magnitude

        return left_force, right_force, total_force

    def _get_obs(self) -> np.ndarray:
        qpos, qvel = self._qpos_qvel()
        base_pos = self._base_pos()
        ee = self._ee_pos()
        target = self._target_pos()
        other = self._other_pos()
        rel_target = target - ee
        rel_other = other - ee
        gripper_opening = self.data.actuator(self.actuator_ids[5]).length[0]

        obs = np.concatenate(
            [
                qpos,
                qvel,
                np.array([gripper_opening], dtype=np.float32),
                base_pos.astype(np.float32),
                ee.astype(np.float32),
                target.astype(np.float32),
                other.astype(np.float32),
                rel_target.astype(np.float32),
                rel_other.astype(np.float32),
            ]
        )
        return obs.astype(np.float32)

    def _apply_action(self, action: np.ndarray) -> None:
        self.last_action_norm = float(np.linalg.norm(np.clip(action, -1.0, 1.0)))
        delta = np.clip(action, -1.0, 1.0) * self.action_scale
        for i, aid in enumerate(self.actuator_ids):
            ctrl_min, ctrl_max = self.model.actuator_ctrlrange[aid]
            if i in (0, 1):
                self.data.ctrl[aid] = np.clip(delta[i], ctrl_min, ctrl_max)
            else:
                self.data.ctrl[aid] = np.clip(self.data.ctrl[aid] + delta[i], ctrl_min, ctrl_max)

    def _compute_reward_and_done(self) -> tuple[float, bool, dict]:
        ee = self._ee_pos()
        target = self._target_pos()
        target_dist = float(np.linalg.norm(target - ee))
        ee_to_target = target_dist
        target_movement = float(np.linalg.norm(target - self.prev_target_pos))

        target_contact = self._is_contact(self.target_body_id)
        other_contact = self._is_contact(self.other_body_id)
        left_force, right_force, target_contact_force = self._contact_force_breakdown(self.target_body_id)
        grip_force = min(left_force, right_force)
        grip_balance = min(left_force, right_force) / max(left_force + right_force, 1e-6)
        target_lift = float(max(0.0, target[2] - self.initial_target_height))

        gripper_opening = self.data.actuator(self.actuator_ids[5]).length[0]
        lift_pos = float(self.data.actuator(self.actuator_ids[2]).length[0])
        arm_pos = float(self.data.actuator(self.actuator_ids[3]).length[0])
        lift_delta = lift_pos - self.initial_lift_pos
        arm_delta = arm_pos - self.initial_arm_pos

        # Stage-1 proxy grasp: close to target and gripper mostly closed.
        close_to_target = target_dist < 0.08
        dual_grip = bool(grip_force > 0.0 and grip_balance > 0.25)
        stable_grasp = bool(dual_grip and ee_to_target < 0.05)
        grasp_candidate = bool(close_to_target and gripper_opening < 0.06 and dual_grip and stable_grasp)

        # Stage-2 success: contact plus object lift (not actuator lift).
        # Keep the threshold lenient so visible grasps are counted reliably.
        success = bool(target_contact and target_lift > 0.005 and self.step_count > 10)

        dist_progress = self.prev_target_dist - target_dist
        arm_progress = arm_pos - self.prev_arm_pos

        approach_vec = target - ee
        approach_dir = approach_vec / (np.linalg.norm(approach_vec) + 1e-6)
        ee_xmat = self.data.xmat[self.ee_body_id].reshape(3, 3)
        ee_forward = ee_xmat[:, 0]
        approach_alignment = float(np.dot(approach_dir, ee_forward))

        self.prev_target_dist = target_dist
        self.prev_arm_pos = arm_pos
        self.prev_target_pos = target.copy()

        r = 0.0
        r += -self.reward_weights.distance * target_dist
        r += self.reward_weights.progress_gain * dist_progress
        if target_contact:
            r += self.reward_weights.target_contact
        r += self.reward_weights.dual_grip_force * float(np.tanh(grip_force))
        r += self.reward_weights.grip_balance * grip_balance
        r += self.reward_weights.arm_extend_gain * max(0.0, arm_progress)
        if other_contact:
            r -= self.reward_weights.other_contact_penalty

        # Penalize poor approach alignment, but keep it soft to avoid freezing exploration.
        if close_to_target and not dual_grip and approach_alignment < 0.1:
            r -= 0.1

        # Contact alone should not be rewarded as a terminal strategy.
        if target_contact and not dual_grip:
            r -= 0.2

        # Penalize sliding the object unless it is already stably grasped.
        if target_movement > 0.02 and not stable_grasp:
            r -= 0.4

        if close_to_target:
            r += self.reward_weights.close_bonus
            r += self.reward_weights.close_gripper_gain * max(0.0, 0.10 - gripper_opening)
        if stable_grasp:
            r += 1.0
        if grasp_candidate:
            r += self.reward_weights.grasp_bonus
        if stable_grasp:
            r += self.reward_weights.lift_gain * max(0.0, lift_delta)
        else:
            if lift_delta > 0.01:
                r -= 1.0

        # Penalize the "pinch but slide away" failure mode.
        if dual_grip and ee_to_target > 0.08:
            r -= 0.5

        # Avoid local optimum: being close forever without lifting.
        if close_to_target and lift_delta < 0.02 and self.step_count > 60:
            r -= 2.0

        # Avoid the defensive strategy of retreating far from the target.
        if target_dist > 0.2:
            r -= 0.5

        # Small action cost encourages smoother motion.
        r -= self.reward_weights.action_cost * self.last_action_norm

        # Small time penalty encourages quicker completion.
        r -= 0.02

        if success:
            r += self.reward_weights.success_bonus

        info = {
            "target_distance": target_dist,
            "target_lift": target_lift,
            "target_movement": target_movement,
            "target_contact": target_contact,
            "target_contact_force": target_contact_force,
            "left_grip_force": left_force,
            "right_grip_force": right_force,
            "grip_force": grip_force,
            "grip_balance": grip_balance,
            "approach_alignment": approach_alignment,
            "stable_grasp": stable_grasp,
            "arm_pos": arm_pos,
            "arm_delta": arm_delta,
            "arm_progress": arm_progress,
            "other_contact": other_contact,
            "grasp_candidate": grasp_candidate,
            "close_to_target": close_to_target,
            "lift_delta": lift_delta,
            "success": success,
        }
        return float(r), success, info

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.episode_count += 1

        mujoco.mj_resetData(self.model, self.data)

        # Use home keyframe if it exists, otherwise default xml initial state.
        home_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if home_id >= 0:
            self.data.qpos[:] = self.model.key_qpos[home_id]
            self.data.qvel[:] = self.model.key_qvel[home_id]
            self.data.ctrl[:] = self.model.key_ctrl[home_id]

        # Directly set qpos for lift and arm joints to initial raised positions
        # joint_lift (typically qpos index 3) and arm tendon joints
        lift_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint_lift")
        if lift_jnt_id >= 0:
            qpos_adr = int(self.model.jnt_qposadr[lift_jnt_id])
            self.data.qpos[qpos_adr] = 0.95  # Raise lift to ~86% of range

        # For arm (tendon-based), adjust all telescope joints
        for joint_name in ["joint_arm_l0", "joint_arm_l1", "joint_arm_l2", "joint_arm_l3"]:
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            if jnt_id >= 0:
                qpos_adr = int(self.model.jnt_qposadr[jnt_id])
                self.data.qpos[qpos_adr] = 0.12  # Extend telescoping sections

        # Set control values to match the extended positions to maintain them
        self.data.ctrl[self.actuator_ids[2]] = self.initial_lift_ctrl  # lift
        self.data.ctrl[self.actuator_ids[3]] = self.initial_arm_ctrl   # arm

        mujoco.mj_forward(self.model, self.data)

        curriculum = min(1.0, self.episode_count / 2000.0)
        noise_scale = 0.01 + 0.02 * curriculum
        target_y = -0.72 - 0.14 * curriculum
        other_y = target_y + 0.06

        # Keep objects on the table: table top is z=0.48, object half-height is 0.04 -> center z=0.52.
        target_noise = self.np_random.uniform(low=-noise_scale, high=noise_scale, size=2)
        target_pos = np.array([-0.02 + target_noise[0], target_y + target_noise[1], 0.52])
        other_pos = np.array([0.08 + target_noise[0], other_y + target_noise[1], 0.52])
        self._set_free_body_pose(self.target_joint_id, target_pos)
        self._set_free_body_pose(self.other_joint_id, other_pos)

        # Stabilize physics with raised arm position, then reset ctrl to allow policy control
        for _ in range(30):
            mujoco.mj_step(self.model, self.data)

        # After stabilization, reset ctrl to zeros so policy can control from this raised position
        self.data.ctrl[:] = 0.0

        self.initial_target_height = float(self._target_pos()[2])
        self.initial_lift_pos = float(self.data.actuator(self.actuator_ids[2]).length[0])
        self.initial_arm_pos = float(self.data.actuator(self.actuator_ids[3]).length[0])
        self.prev_target_pos = self._target_pos().copy()
        self.prev_target_dist = float(np.linalg.norm(self.prev_target_pos - self._ee_pos()))
        self.prev_arm_pos = self.initial_arm_pos
        obs = self._get_obs()
        info = {}

        if self.render_mode == "human":
            self.render()

        return obs, info

    def step(self, action: np.ndarray):
        self.step_count += 1
        self._apply_action(action)

        # Multiple physics steps per RL step for smoother control.
        for _ in range(6):
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        reward, success, info = self._compute_reward_and_done()

        terminated = success
        truncated = self.step_count >= self.max_steps

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "human":
            return
        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None


def evaluate_policy(model: PPO, env: StretchArmGraspEnv, eval_steps: int) -> tuple[float, float]:
    obs = env.reset()
    total_reward = 0.0
    episode_reward = 0.0
    episode_lift = 0.0
    episode_count = 0
    success_count = 0

    for _ in range(eval_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, infos = env.step(action)
        info = infos[0]
        episode_reward += float(reward[0])
        episode_lift = max(episode_lift, float(info.get("target_lift", 0.0)))
        if done[0]:
            episode_count += 1
            total_reward += episode_reward
            success_count += int(info.get("success", False))
            print(
                f"Episode ended: success={info.get('success', False)}, "
                f"reward={episode_reward:.2f}, lift={episode_lift:.3f}"
            )
            episode_reward = 0.0
            episode_lift = 0.0
            obs = env.reset()

    mean_ep_reward = total_reward / max(1, episode_count)
    success_rate = success_count / max(1, episode_count)
    return mean_ep_reward, success_rate


def train_and_eval(
    total_timesteps: int,
    eval_steps: int,
    model_path: str,
    eval_render_mode: str,
    init_model_path: str | None,
):
    def make_env(render_mode: str):
        return lambda: Monitor(StretchArmGraspEnv(render_mode=render_mode))

    train_env = DummyVecEnv([make_env("none")])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    if init_model_path:
        print(f"Loading initial model from: {init_model_path}")
        try:
            model = PPO.load(init_model_path, env=train_env)
        except Exception as exc:
            print(f"Could not load init model, starting from scratch instead: {exc}")
            model = PPO(
                "MlpPolicy",
                train_env,
                verbose=1,
                learning_rate=3e-4,
                n_steps=1024,
                batch_size=256,
                gamma=0.99,
            )
    else:
        model = PPO(
            "MlpPolicy",
            train_env,
            verbose=1,
            learning_rate=3e-4,
            n_steps=1024,
            batch_size=256,
            gamma=0.99,
        )
    model.learn(total_timesteps=total_timesteps)
    model.save(model_path)
    stats_path = Path(f"{model_path}.vecnormalize.pkl")
    train_env.save(str(stats_path))
    train_env.close()

    eval_env = DummyVecEnv([make_env(eval_render_mode)])
    eval_env = VecNormalize.load(str(stats_path), eval_env)
    eval_env.training = False
    eval_env.norm_reward = False
    mean_ep_reward, success_rate = evaluate_policy(model, eval_env, eval_steps)
    print(f"Evaluation summary: mean_ep_reward={mean_ep_reward:.2f}, success_rate={success_rate:.3f}")

    eval_env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=60000, help="PPO training timesteps")
    parser.add_argument("--eval-steps", type=int, default=1000, help="Evaluation rollout steps")
    parser.add_argument("--model-path", type=str, default="ppo_stretch_arm_grasp")
    parser.add_argument(
        "--eval-render-mode",
        type=str,
        default="human",
        choices=["human", "none"],
        help="Set to none for non-interactive smoke tests.",
    )
    parser.add_argument(
        "--init-model-path",
        type=str,
        default=None,
        help="Optional pretrained PPO model path to continue training from.",
    )
    args = parser.parse_args()

    print("Starting PPO training for arm-only grasp task...")
    train_and_eval(
        total_timesteps=args.timesteps,
        eval_steps=args.eval_steps,
        model_path=args.model_path,
        eval_render_mode=args.eval_render_mode,
        init_model_path=args.init_model_path,
    )
    print("Done.")


if __name__ == "__main__":
    main()