import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from examples.grasp_ppo.v2 import StretchArmGraspEnv


def make_env(render_mode: str):
    return lambda: StretchArmGraspEnv(render_mode=render_mode)


def evaluate(model_path: str, episodes: int, render_mode: str) -> None:
    model_file = Path(model_path)
    if model_file.suffix != ".zip":
        model_file = model_file.with_suffix(".zip")

    stats_file = Path(str(model_file).replace(".zip", ".vecnormalize.pkl"))
    model = PPO.load(str(model_file))

    env = DummyVecEnv([make_env(render_mode)])
    if stats_file.exists():
        env = VecNormalize.load(str(stats_file), env)
        env.training = False
        env.norm_reward = False

    success_count = 0
    episode_count = 0
    total_reward = 0.0

    obs = env.reset()
    while episode_count < episodes:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, infos = env.step(action)
        total_reward += float(reward[0])

        if done[0]:
            episode_count += 1
            info = infos[0]
            success_count += int(info.get("success", False))
            print(
                f"episode={episode_count} success={info.get('success', False)} "
                f"reward={total_reward:.2f} lift={info.get('target_lift', 0.0):.3f}"
            )
            total_reward = 0.0
            obs = env.reset()

    success_rate = success_count / max(1, episode_count)
    print(f"episodes={episode_count} successes={success_count} success_rate={success_rate:.3f}")

    env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="./models/grasp_ppo_v2_actioncost_t40k")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--render-mode", type=str, default="none", choices=["none", "human"])
    args = parser.parse_args()

    evaluate(args.model_path, args.episodes, args.render_mode)


if __name__ == "__main__":
    main()
