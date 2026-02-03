import cv2
import numpy as np
import torch
import hydra
from envs.gym_carla_discrete import create_env
from utils import seed_np_torch,load_episodes,save_step,save_episodes
import agents
from sub_models.world_models import WorldModel
import hydra
from omegaconf import DictConfig

def process_visualize(img):
    img = img.astype('uint8')
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, (640, 640))
    return img


def eval_episodes(env, num_episode,save_path,
                  world_model: WorldModel, agent: agents.ActorCriticAgent):
    world_model.eval()
    agent.eval()
    num_envs = env.num_envs
    sum_reward = np.zeros(num_envs)
    current_obs = env.reset()
    current_obs = current_obs['image']
    _, h, w, c = current_obs.shape
    context_len = 16
    obs_buffer = torch.zeros((num_envs, context_len, c, h, w), device='cuda') # 假设 shape
    action_buffer = torch.zeros((num_envs, context_len, env.action_space.shape[-1]), device='cuda')
    img = (torch.Tensor(current_obs).cuda() / 255.0).permute(0, 3, 1, 2)
    for i in range(context_len):
        obs_buffer[:, i] = img
    episode = 0
    steps = np.zeros(num_envs)
    cache = load_episodes(save_path, limit=1)
    while True:
        # sample part >>>
        with torch.no_grad():
                context_latent = world_model.encode_obs(obs_buffer) # [B, 16, D]
                prior_flattened_sample, last_dist_feat = world_model.calc_last_dist_feat(
                    context_latent, action_buffer
                )
                action = agent.sample_as_env_action(
                    torch.cat([prior_flattened_sample, last_dist_feat], dim=-1),
                    greedy=False
                )
        next_obs, reward, done, info = env.step(action)
        save_step((current_obs,reward, done, info, action),cache)
        obs_buffer = torch.roll(obs_buffer, shifts=-1, dims=1)
        action_buffer = torch.roll(action_buffer, shifts=-1, dims=1)
        next_obs_tensor = (torch.Tensor(next_obs['image']).cuda() / 255.0).permute(0, 3, 1, 2)
        obs_buffer[:, -1] = next_obs_tensor
        action_buffer[:, -1] = torch.Tensor(action).cuda() # 假设 action 是 numpy
        steps += 1 
        sum_reward += reward
        current_obs = next_obs['image']
        if done.any():
            for env_id in range(num_envs):
                if done[env_id]:
                    episode += 1
                    save_episodes(save_path, {episode: cache[env_id]})
                    if episode == num_episode:
                        return
                    obs_buffer[env_id] = next_obs_tensor[env_id].unsqueeze(0).repeat(context_len, 1, 1, 1)
                    action_buffer[env_id] = 0 # 动作重置为 0
                    print(f'eps: {episode}; ep step: {steps[env_id]};  ep reward: {sum_reward[env_id]}')
                    sum_reward[env_id] = 0
                    steps[env_id] = 0
                    cache[env_id] = {}
        # <<< sample part


@hydra.main(config_path='/home/syk/workspace/dreamerv3-torch/configs', config_name='train_storm.yaml')
def main(cfg: DictConfig):
    import warnings
    warnings.filterwarnings('ignore')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # set seed
    seed_np_torch(seed=cfg.BasicSettings.Seed)

    # build and load model/agent
    import train
    env = create_env(cfg,if_dummy=True)
    if_dis = cfg.if_dis
    if if_dis:
        action_dim = env.action_space.n 
    else:
        action_dim = env.action_space.shape[-1]
    world_model = train.build_world_model(cfg, action_dim,if_dis)
    agent = train.build_agent(cfg, action_dim)
    root_path = cfg.log_path +'/' + cfg.env_name

    results = []
    
    world_model.load_state_dict(torch.load(f"{root_path}/ckpt/world_model_{cfg.model_step}.pth"))
    agent.load_state_dict(torch.load(f"{root_path}/ckpt/agent_{cfg.model_step}.pth"))
    # # eval
    eval_episodes(
        env=env,
        num_episode=500,
        save_path = f"{root_path}/eval",
        world_model=world_model,
        agent=agent
    )



if __name__ == "__main__":
    # ignore warnings
    main()