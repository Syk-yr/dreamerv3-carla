import numpy as np
from einops import rearrange
import torch
from collections import deque
from tqdm import tqdm
import colorama
import os
import hydra
from omegaconf import DictConfig
from agent.rule_agent import RuleAgentv2
from utils import seed_np_torch, Logger
from replay_buffer import ReplayBuffer
import agents
from sub_models.world_models import WorldModel
from envs.gym_carla_discrete import create_env
import time

# def build_single_env(env_name, image_size, seed):
#     env = gymnasium.make(env_name, full_action_space=False, render_mode="rgb_array", frameskip=1)
#     env = env_wrapper.SeedEnvWrapper(env, seed=seed)
#     env = env_wrapper.MaxLast2FrameSkipWrapper(env, skip=4)
#     env = gymnasium.wrappers.ResizeObservation(env, shape=image_size)
#     env = env_wrapper.LifeLossInfo(env)
#     return env


# def build_vec_env(env_name, image_size, num_envs, seed):
#     # lambda pitfall refs to: https://python.plainenglish.io/python-pitfalls-with-variable-capture-dcfc113f39b7
#     def lambda_generator(env_name, image_size):
#         return lambda: build_single_env(env_name, image_size, seed)
#     env_fns = []
#     env_fns = [lambda_generator(env_name, image_size) for i in range(num_envs)]
#     vec_env = gymnasium.vector.AsyncVectorEnv(env_fns=env_fns)
#     return vec_env


# def train_world_model_step(batch_data, world_model: WorldModel, logger):
#     obs, action, reward, termination = batch_data
#     flattened_sample = world_model.update(obs, action, reward, termination, logger=logger)
#     return flattened_sample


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
        flattened_sample = flattened_sample.reshape(imagine_batch_size,imagine_batch_length,-1)
    sample_obs = sample_obs.reshape(imagine_batch_size,imagine_batch_length,c,h,w)
    sample_action = sample_action.reshape(imagine_batch_size,imagine_batch_length)
    
    latent, action, reward_hat, termination_hat = world_model.imagine_data(
        agent, sample_obs, sample_action, flattened_sample,
        imagine_batch_size=imagine_batch_size+imagine_demonstration_batch_size,
        imagine_batch_length=imagine_batch_length,
        log_video=log_video,
        logger=logger
    )
    return latent, action, None, None, reward_hat, termination_hat


def joint_train_world_model_agent(env, cfg, replay_buffer: ReplayBuffer,
                                  world_model: WorldModel, agent: agents.ActorCriticAgent, logger):
    # create ckpt dir
    num_envs=cfg.JointTrainAgent.NumEnvs
    max_steps=cfg.JointTrainAgent.SampleMaxSteps
    train_dynamics_every_steps=cfg.JointTrainAgent.TrainDynamicsEverySteps
    train_agent_every_steps=cfg.JointTrainAgent.TrainAgentEverySteps
    batch_size=cfg.JointTrainAgent.BatchSize
    demonstration_batch_size=cfg.JointTrainAgent.DemonstrationBatchSize if cfg.JointTrainAgent.UseDemonstration else 0
    batch_length=cfg.JointTrainAgent.BatchLength
    imagine_batch_size=cfg.JointTrainAgent.ImagineBatchSize
    imagine_demonstration_batch_size=cfg.JointTrainAgent.ImagineDemonstrationBatchSize if cfg.JointTrainAgent.UseDemonstration else 0
    imagine_context_length=cfg.JointTrainAgent.ImagineContextLength
    imagine_batch_length=cfg.JointTrainAgent.ImagineBatchLength
    save_every_steps=cfg.JointTrainAgent.SaveEverySteps

    # build vec env, not useful in the Atari100k setting
    # but when the max_steps is large, you can use parallel envs to speed up
    # vec_env = build_vec_env(env_name, image_size, num_envs=num_envs, seed=seed)
    # print("Current env: " + colorama.Fore.YELLOW + f"{env_name}" + colorama.Style.RESET_ALL)

    # reset envs and variables
    sum_reward = np.zeros(num_envs)
    current_obs = env.reset()
    current_obs = current_obs['image']
    context_obs = deque(maxlen=16)
    context_action = deque(maxlen=16)
    episodes = 0
    step = 0
    rule_agent = RuleAgentv2(env.envs[0],discrete=True)
    start = time.time()
    # sample and train
    for total_steps in (range(max_steps//num_envs)):
        # sample part >>>
        if replay_buffer.ready():
            world_model.eval()
            agent.eval()
            with torch.no_grad():
                if len(context_action) == 0:
                    action = np.array([env.action_space.sample()])
                else:
                    context_latent = world_model.encode_obs(torch.cat(list(context_obs), dim=1))
                    model_context_action = np.stack(list(context_action), axis=1)
                    model_context_action = torch.Tensor(model_context_action).cuda()
                    prior_flattened_sample, last_dist_feat = world_model.calc_last_dist_feat(context_latent, model_context_action)
                    action = agent.sample_as_env_action(
                        torch.cat([prior_flattened_sample, last_dist_feat], dim=-1),
                        greedy=False
                    )

            context_obs.append(rearrange(torch.Tensor(current_obs).cuda(), "B H W C -> B 1 C H W")/255)
            context_action.append(action)
        else:
            # action = np.array([env.action_space.sample()])
            action, _ = rule_agent.agent()

        obs, reward, done, info = env.step(action)
        step += 1
        replay_buffer.append(current_obs, action, reward, done)

        if done.any():
            for i in range(num_envs):
                episodes += 1
                if done[i]:
                    logger.log(f"sample/reward", sum_reward[i])
                    logger.log(f"sample/episode_steps", info[0]['route_completion']['step'])  # framskip=4
                    logger.log("replay_buffer/length", len(replay_buffer))
                    print(f'eps: {episodes};  all_steps: {len(replay_buffer)};  ep step: {step};  ep reward: {sum_reward[i]}; time: {(time.time()-start) / 3600}')
                    sum_reward[i] = 0
                    step = 0

        # update current_obs, current_info and sum_reward
        sum_reward += reward
        current_obs = obs['image'] if isinstance(obs,dict) else obs
        # <<< sample part

        # train world model part >>>
        # train agent part >>>
        if replay_buffer.ready() and total_steps % (train_dynamics_every_steps//num_envs) == 0:
            batch_data = replay_buffer.sample(batch_size, demonstration_batch_size, batch_length)
            obs, action, reward, termination = batch_data
            flattened_sample = world_model.update(obs, action, reward, termination, logger=logger)
            # flattened_sample = None
        # if replay_buffer.ready() and total_steps % (train_agent_every_steps//num_envs) == 0 and total_steps*num_envs >= 0:
            # if total_steps % (save_every_steps//num_envs) == 0:
            #     log_video = True
            # else:
            #     log_video = False
            log_video = False 
            
            # sample_obs, sample_action, sample_reward, sample_termination = replay_buffer.sample(
            #     imagine_batch_size, imagine_demonstration_batch_size, imagine_context_length)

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
        # <<< train agent part

        # save model per episode
        if total_steps % (save_every_steps//num_envs) == 0:
            print(colorama.Fore.GREEN + f"Saving model at total steps {total_steps}" + colorama.Style.RESET_ALL)
            torch.save(world_model.state_dict(), f"logs/{cfg.env_name}/ckpt/world_model_{total_steps}.pth")
            torch.save(agent.state_dict(), f"logs/{cfg.env_name}/ckpt/agent_{total_steps}.pth")


def build_world_model(cfg, action_dim):
    return WorldModel(
        in_channels=cfg.Models.WorldModel.InChannels,
        action_dim=action_dim,
        transformer_max_length=cfg.Models.WorldModel.TransformerMaxLength,
        transformer_hidden_dim=cfg.Models.WorldModel.TransformerHiddenDim,
        transformer_num_layers=cfg.Models.WorldModel.TransformerNumLayers,
        transformer_num_heads=cfg.Models.WorldModel.TransformerNumHeads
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

    # # parse arguments
    # parser = argparse.ArgumentParser()
    # parser.add_argument("-n", type=str, default='carla_roundabout')
    # parser.add_argument("-config_path", type=str, default='/home/syk/workspace/dreamerv3-torch/configs/train_storm.yaml')
    # parser.add_argument("-env_name", type=str, default='carla')
    # args = parser.parse_args()
    # cfg = load_config(args.config_path)
    # print(colorama.Fore.RED + str(args) + colorama.Style.RESET_ALL)
    os.makedirs(f"logs/{cfg.env_name}/ckpt", exist_ok=True)
    # set seed
    seed_np_torch(seed=cfg.seed)
    # tensorboard writer
    logger = Logger(path=f"logs/{cfg.env_name}")
    # copy config file
    # shutil.copy(cfg, f"runs/{cfg.env_name}/config.yaml")


    # getting action_dim with dummy env
    dummy_env = create_env(cfg,if_dummy=True)
    action_dim = dummy_env.action_space.n

    # build world model and agent
    world_model = build_world_model(cfg, action_dim)
    agent = build_agent(cfg, action_dim)

    # build replay buffer
    replay_buffer = ReplayBuffer(
        obs_shape=(cfg.BasicSettings.ImageSize, cfg.BasicSettings.ImageSize, 3),
        num_envs=cfg.JointTrainAgent.NumEnvs,
        max_length=cfg.JointTrainAgent.BufferMaxLength,
        warmup_length=cfg.JointTrainAgent.BufferWarmUp,
        store_on_gpu=cfg.BasicSettings.ReplayBufferOnGPU
    )

    # judge whether to load demonstration trajectory
    if cfg.JointTrainAgent.UseDemonstration:
        print(colorama.Fore.MAGENTA + f"loading demonstration trajectory from {cfg.trajectory_path}" + colorama.Style.RESET_ALL)
        replay_buffer.load_trajectory(path=cfg.trajectory_path)

    # train
    joint_train_world_model_agent(
        env=dummy_env,
        cfg=cfg,
        replay_buffer=replay_buffer,
        world_model=world_model,
        agent=agent,
        logger=logger
    )

if __name__ == "__main__":
    train()
