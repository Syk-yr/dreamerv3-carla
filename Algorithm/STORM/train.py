import numpy as np
import torch
import colorama
import os
import hydra
from omegaconf import DictConfig
from agent.rule_agent import RuleAgentv2
from utils import seed_np_torch, Logger
from Algorithm.STORM.replay_buffer import ReplayBuffer
import agents as agents
from sub_models.world_models import WorldModel
from envs.gym_carla_discrete import create_env
import time


@torch.no_grad()
def world_model_imagine_data(batch_data,flattened_sample,
                             world_model: WorldModel, agent: agents.ActorCriticAgent,
                             imagine_batch_size, imagine_demonstration_batch_size,
                             imagine_context_length, imagine_batch_length,
                             log_video, logger):
    '''
    Sample context from replay buffer, then imagine data with world model and agent
    '''
    world_model.eval()
    agent.eval()
    sample_obs, sample_action, _, _= batch_data
    b,l,c,h,w = sample_obs.shape
    assert b*l == imagine_batch_size * imagine_batch_length
    if flattened_sample is not None:
        flattened_sample = flattened_sample.reshape(imagine_batch_size,imagine_batch_length,-1).detach()
    sample_obs = sample_obs.reshape(imagine_batch_size,imagine_batch_length,c,h,w)
    sample_action = sample_action.reshape(imagine_batch_size,imagine_batch_length,-1)
    
    latent, action, reward_hat, termination_hat = world_model.imagine_data(
        agent, sample_obs, sample_action, flattened_sample,
        imagine_batch_size=imagine_batch_size+imagine_demonstration_batch_size,
        imagine_batch_length=imagine_batch_length,
        log_video=log_video,
        logger=logger
    )
    return latent, action, None, None, reward_hat, termination_hat

def train_model(cfg,replay_buffer,world_model,logger,agent):
    batch_size=cfg.JointTrainAgent.BatchSize
    demonstration_batch_size=cfg.JointTrainAgent.DemonstrationBatchSize if cfg.JointTrainAgent.UseDemonstration else 0
    batch_length=cfg.JointTrainAgent.BatchLength
    imagine_batch_size=cfg.JointTrainAgent.ImagineBatchSize
    imagine_demonstration_batch_size=cfg.JointTrainAgent.ImagineDemonstrationBatchSize if cfg.JointTrainAgent.UseDemonstration else 0
    imagine_context_length=cfg.JointTrainAgent.ImagineContextLength
    imagine_batch_length=cfg.JointTrainAgent.ImagineBatchLength
    batch_data = replay_buffer.sample_3(batch_size, 0, batch_length)
    obs, action, reward, termination = batch_data
    flattened_sample = world_model.update(obs, action, reward, termination, logger=logger)
    log_video = False 
    imagine_latent, agent_action, agent_logprob, agent_value, imagine_reward, imagine_termination = world_model_imagine_data(
        batch_data=batch_data,
        flattened_sample = flattened_sample,
        world_model=world_model,
        agent=agent,
        imagine_batch_size=imagine_batch_size,
        imagine_demonstration_batch_size=imagine_demonstration_batch_size,
        imagine_context_length=imagine_context_length,
        imagine_batch_length=imagine_batch_length,
        log_video=log_video,
        logger=logger
    )

    agent.update(
        latent=imagine_latent,
        action=agent_action,
        old_logprob=agent_logprob,
        old_value=agent_value,
        reward=imagine_reward,
        termination=imagine_termination,
        logger=logger
    )

def joint_train_world_model_agent(env, cfg, replay_buffer: ReplayBuffer,
                                  world_model: WorldModel, agent: agents.ActorCriticAgent, logger,rule_agent):
    # create ckpt dir
    num_envs=env.num_envs
    max_steps=cfg.JointTrainAgent.SampleMaxSteps
    train_dynamics_every_steps=cfg.JointTrainAgent.TrainDynamicsEverySteps
    save_every_steps=cfg.JointTrainAgent.SaveEverySteps
    train_agent_every_steps=cfg.JointTrainAgent.TrainAgentEverySteps
    warm_steps = cfg.JointTrainAgent.BufferWarmUp
    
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
    episodes = 0
    steps = np.zeros(num_envs)
    start = time.time()
    train_info = []
    warm_start = True
    # sample and train
    for total_steps in (range(max_steps//num_envs)):
        # sample part >>>
        if total_steps*num_envs > warm_steps:
            world_model.eval()
            agent.eval()
            with torch.no_grad():
                context_latent = world_model.encode_obs(obs_buffer) # [B, 16, D]
                prior_flattened_sample, last_dist_feat = world_model.calc_last_dist_feat(
                    context_latent, action_buffer
                )
                action = agent.sample_as_env_action(
                    torch.cat([prior_flattened_sample, last_dist_feat], dim=-1),
                    greedy=False
                )
        else:
            if total_steps*num_envs < 3000:
                # action = np.array([env.action_space.sample()])
                action, _ = rule_agent.agent()
            else:
                action = np.array([env.action_space.sample()])
                if env.num_envs > 1:
                    action = action.repeat(env.num_envs,axis=0)

        next_obs, reward, done, info = env.step(action)
        obs_buffer = torch.roll(obs_buffer, shifts=-1, dims=1)
        action_buffer = torch.roll(action_buffer, shifts=-1, dims=1)
        next_obs_tensor = (torch.Tensor(next_obs['image']).cuda() / 255.0).permute(0, 3, 1, 2)
        obs_buffer[:, -1] = next_obs_tensor
        action_buffer[:, -1] = torch.Tensor(action).cuda() # 假设 action 是 numpy
        steps += 1 
        replay_buffer.append(current_obs, action, reward, done)
        sum_reward += reward
        current_obs = next_obs['image']
        if done.any():
            for i in range(num_envs):
                if done[i]:
                    episodes += 1
                    obs_buffer[i] = next_obs_tensor[i].unsqueeze(0).repeat(context_len, 1, 1, 1)
                    action_buffer[i] = 0 # 动作重置为 0
                    logger.log(f"sample/reward", sum_reward[i])
                    logger.log(f"sample/episode_steps", info[0]['route_completion']['step'])  # framskip=4
                    logger.log("replay_buffer/length", total_steps*num_envs)
                    print(f'eps: {episodes};  all_steps: {total_steps*num_envs};  ep step: {steps[i]};  ep reward: {sum_reward[i]}; time: {(time.time()-start) / 3600}')
                    train_info.append([episodes, total_steps*num_envs ,steps[i], sum_reward[i]])
                    np.savetxt(cfg.log_path + '/train_info.csv',train_info,fmt='%.2f', delimiter=',')
                    sum_reward[i] = 0
                    steps[i] = 0


        if total_steps*num_envs> warm_steps and total_steps % (train_dynamics_every_steps//num_envs) == 0:
            if warm_start:
                for _ in range(600):
                    train_model(cfg,replay_buffer,world_model,logger,agent)
                    warm_start=False
            else:
                train_model(cfg,replay_buffer,world_model,logger,agent)
            
        # <<< train agent part
        final_step = total_steps
        # save model per episode
        if total_steps % (save_every_steps) == 0:
            print(colorama.Fore.GREEN + f"Saving model at total steps {total_steps}" + colorama.Style.RESET_ALL)
            torch.save(world_model.state_dict(), f"{cfg.log_path}/ckpt/world_model_{total_steps}.pth")
            torch.save(agent.state_dict(), f"{cfg.log_path}/ckpt/agent_{total_steps}.pth")
    print(colorama.Fore.GREEN + f"Saving model at total steps {final_step}" + colorama.Style.RESET_ALL)
    torch.save(world_model.state_dict(), f"{cfg.log_path}/ckpt/world_model_{final_step}.pth")
    torch.save(agent.state_dict(), f"{cfg.log_path}/ckpt/agent_{final_step}.pth")


def build_world_model(cfg, action_dim, if_dis=True):
    return WorldModel(
        in_channels=cfg.Models.WorldModel.InChannels,
        action_dim=action_dim,
        transformer_max_length=cfg.Models.WorldModel.TransformerMaxLength,
        transformer_hidden_dim=cfg.Models.WorldModel.TransformerHiddenDim,
        transformer_num_layers=cfg.Models.WorldModel.TransformerNumLayers,
        transformer_num_heads=cfg.Models.WorldModel.TransformerNumHeads,
        if_dis = if_dis
    ).cuda()


def build_agent(cfg, action_dim):
    return agents.ActorCriticAgent(
        feat_dim=32*32+cfg.Models.WorldModel.TransformerHiddenDim,
        num_layers=cfg.Models.Agent.NumLayers,
        hidden_dim=cfg.Models.Agent.HiddenDim,
        action_dim=action_dim,
        gamma=cfg.Models.Agent.Gamma,
        lambd=cfg.Models.Agent.Lambda,
        entropy_coef=cfg.Models.Agent.EntropyCoef,
    ).cuda()

@hydra.main(config_path='/home/syk/workspace/dreamerv3-torch/configs', config_name='train_storm.yaml')
def train(cfg: DictConfig):
    import warnings
    warnings.filterwarnings('ignore')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg.log_path = cfg.log_path +'/' + cfg.env_name
    os.makedirs(cfg.log_path+"/ckpt", exist_ok=True)
    # set seed
    seed_np_torch(seed=cfg.seed)
    # tensorboard writer
    logger = Logger(path=cfg.log_path)
    # copy config file
    # shutil.copy(cfg, f"runs/{cfg.env_name}/config.yaml")


    # getting action_dim with dummy env
    env = create_env(cfg,if_dummy=True)
    rule_agent = RuleAgentv2(env, discrete=False)    
    if_dis = cfg.if_dis
    if if_dis:
        action_dim = env.action_space.n 
    else:
        action_dim = env.action_space.shape[-1]

    # build world model and agent
    world_model = build_world_model(cfg, action_dim, if_dis)
    agent = build_agent(cfg, action_dim)

    # build replay buffer
    replay_buffer = ReplayBuffer(
        obs_shape=(cfg.BasicSettings.ImageSize, cfg.BasicSettings.ImageSize, 3),
        action_shape = action_dim,
        num_envs=env.num_envs,
        max_length=cfg.JointTrainAgent.BufferMaxLength,
        warmup_length=cfg.JointTrainAgent.BufferWarmUp,
        store_on_gpu=cfg.BasicSettings.ReplayBufferOnGPU,
        device='cpu'
    )


    # judge whether to load demonstration trajectory
    if cfg.JointTrainAgent.UseDemonstration:
        print(colorama.Fore.MAGENTA + f"loading demonstration trajectory from {cfg.trajectory_path}" + colorama.Style.RESET_ALL)
        replay_buffer.load_trajectory(path=cfg.trajectory_path)

    # train
    joint_train_world_model_agent(
        env=env,
        cfg=cfg,
        replay_buffer=replay_buffer,
        world_model=world_model,
        agent=agent,
        logger=logger,
        rule_agent=rule_agent
    )

if __name__ == "__main__":
    train()
