import habitat

def main():
    # 加载Habitat默认配置
    config = habitat.get_config("/home/zongtai/Project/Codes/habitat-lab/habitat-lab/habitat/config/benchmark/nav/objectnav/objectnav_hm3d.yaml")
    env = habitat.Env(config=config)

    print("Habitat environment created.")
    print("Environment specs:", env.observation_spaces, env.action_space)

    obs = env.reset()
    print("Initial observation keys:", obs.keys())

    for step in range(5):
        action = env.action_space.sample()  # 随机动作
        obs, reward, done, info = env.step(action)
        print(f"Step {step}: reward={reward}, done={done}")
        if done:
            print("Episode finished, resetting...")
            obs = env.reset()

    env.close()
    print("Habitat test finished successfully.")

if __name__ == "__main__":
    main()
