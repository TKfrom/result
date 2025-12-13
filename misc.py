import sys
sys.path.append("game/")
from logger import TrainingLogger
import signal
import wrapped_flappy_bird as game
from BrainDQN import *
import shutil
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable

import PIL.Image as Image

IMAGE_SIZE = (72, 128)

training_interrupted = False
current_logger = None

def signal_handler(sig, frame):
    """处理Ctrl+C信号"""
    global training_interrupted
    print('\n[INFO] 检测到中断信号，正在保存数据...')
    training_interrupted = True

# 注册信号处理器
signal.signal(signal.SIGINT, signal_handler)

def preprocess(frame):
    """Do preprocessing: resize and binarize.

       Downsampling to 128x72 size and convert to grayscale
       frame -- input frame, rgb image with 512x288 size
    """
    im = Image.fromarray(frame).resize(IMAGE_SIZE).convert(mode='L')
    out = np.asarray(im).astype(np.float32)
    out[out <= 1.] = 0.0
    out[out > 1.] = 1.0
    return out

def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    """Save checkpoint model to disk

        state -- checkpoint state: model weight and other info
                 binding by user
        is_best -- if the checkpoint is the best. If it is, then
                   save as a best model
    """
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, 'model_best.pth.tar')

def load_checkpoint(filename, model):
    """Load previous checkpoint model

       filename -- model file name
       model -- DQN model
    """
    try:
        checkpoint = torch.load(filename, weights_only=False)
    except:
        # load weight saved on gpu device to cpu device
        # see https://discuss.pytorch.org/t/on-a-cpu-device-how-to-load-checkpoint-saved-on-gpu-device/349/3
        checkpoint = torch.load(filename, map_location=lambda storage, loc:storage, weights_only=False)
    episode = checkpoint['episode']
    epsilon = checkpoint['epsilon']
    print('pretrained episode = {}'.format(episode))
    print('pretrained epsilon = {}'.format(epsilon))
    model.load_state_dict(checkpoint['state_dict'])
    time_step = checkpoint.get('best_time_step', None)
    if time_step is None:
        time_step = checkpoint.get('time_step')  # 这里也有个小bug，应该用 get 而不是调用
    print('pretrained time step = {}'.format(time_step))
    return episode, epsilon, time_step


def train_dqn(model, options, resume):
    """Train DQN with logging support"""
    global training_interrupted, current_logger

    # 初始化日志记录器
    experiment_name = f'dqn_flappy_lr{options.lr}_gamma{options.gamma}_batch{options.batch_size}'
    logger = TrainingLogger(log_dir='logs', experiment_name=experiment_name)
    current_logger = logger

    print(f'[INFO] 训练日志将保存到: {logger.get_log_path()}')
    print('[INFO] 按 Ctrl+C 可以随时中断训练并保存数据\n')

    best_time_step = 0.
    start_episode = 0

    if resume:
        if options.weight is None:
            print('when resume, you should give weight file name.')
            return
        print('load previous model weight: {}'.format(options.weight))
        start_episode, _, best_time_step = load_checkpoint(options.weight, model)

    flappyBird = game.GameState()
    optimizer = optim.RMSprop(model.parameters(), lr=options.lr)
    ceriterion = nn.MSELoss()

    action = [1, 0]
    o, r, terminal = flappyBird.frame_step(action)
    o = preprocess(o)
    model.set_initial_state()

    if options.cuda:
        model = model.cuda()

    # 初始观察阶段
    print(f'[INFO] 开始初始观察阶段 ({options.observation} steps)...')
    for i in range(options.observation):
        action = model.get_action_randomly()
        o, r, terminal = flappyBird.frame_step(action)
        o = preprocess(o)
        model.store_transition(o, action, r, terminal)

    print('[INFO] 开始训练...\n')

    # 训练循环
    try:
        for episode in range(start_episode, options.max_episode):
            if training_interrupted:
                print('[INFO] 训练被用户中断')
                break

            model.time_step = 0
            model.set_train()
            total_reward = 0.
            episode_losses = []
            episode_q_values = []

            # begin an episode!
            while True:
                optimizer.zero_grad()
                action = model.get_action()
                o_next, r, terminal = flappyBird.frame_step(action)
                total_reward += options.gamma ** model.time_step * r
                o_next = preprocess(o_next)
                model.store_transition(o_next, action, r, terminal)
                model.increase_time_step()

                minibatch = random.sample(model.replay_memory, options.batch_size)
                state_batch = np.array([data[0] for data in minibatch])
                action_batch = np.array([data[1] for data in minibatch])
                reward_batch = np.array([data[2] for data in minibatch])
                next_state_batch = np.array([data[3] for data in minibatch])

                state_batch_var = torch.from_numpy(state_batch)
                action_batch_var = torch.from_numpy(action_batch)

                if options.cuda:
                    state_batch_var = state_batch_var.cuda()
                    action_batch_var = action_batch_var.cuda()

                with torch.no_grad():
                    next_state_batch_var = torch.from_numpy(next_state_batch)
                    if options.cuda:
                        next_state_batch_var = next_state_batch_var.cuda()
                    q_value_next = model.forward(next_state_batch_var)
                    max_q, _ = torch.max(q_value_next, dim=1)

                q_value = model.forward(state_batch_var)

                # 记录Q值
                episode_q_values.append(q_value.mean().item())

                y = reward_batch.astype(np.float32)
                for i in range(options.batch_size):
                    if not minibatch[i][4]:
                        y[i] += options.gamma * max_q[i].item()

                y = torch.from_numpy(y)
                if options.cuda:
                    y = y.cuda()

                q_value = torch.sum(torch.mul(action_batch_var, q_value), dim=1)
                loss = ceriterion(q_value, y)

                # 记录loss
                episode_losses.append(loss.item())

                loss.backward()
                optimizer.step()

                if terminal:
                    break

            # Episode结束，记录日志
            avg_loss = np.mean(episode_losses) if episode_losses else 0
            avg_q = np.mean(episode_q_values) if episode_q_values else 0

            # 记录到logger
            for loss_val in episode_losses:
                logger.log_step(loss=loss_val)
            for q_val in episode_q_values:
                logger.log_step(q_value=q_val)

            # 测试性能
            test_avg_time = None
            if episode % 100 == 0:
                test_avg_time = test_dqn(model, episode)
                logger.log_episode(episode, model.epsilon, model.time_step,
                                   total_reward, test_avg_time)
            else:
                logger.log_episode(episode, model.epsilon, model.time_step,
                                   total_reward)

            print(f'Episode: {episode:5d} | Epsilon: {model.epsilon:.4f} | '
                  f'Time Step: {model.time_step:4d} | Reward: {total_reward:7.2f} | '
                  f'Loss: {avg_loss:.4f} | Avg Q: {avg_q:.4f}', end='')

            if test_avg_time is not None:
                print(f' | Test Avg: {test_avg_time:.2f}')
            else:
                print()

            if model.epsilon > options.final_e:
                delta = (options.init_e - options.final_e) / options.exploration
                model.epsilon -= delta

            # 保存checkpoint
            if test_avg_time is not None and test_avg_time > best_time_step:
                best_time_step = test_avg_time
                save_checkpoint({
                    'episode': episode,
                    'epsilon': model.epsilon,
                    'state_dict': model.state_dict(),
                    'best_time_step': best_time_step,
                }, True, 'checkpoint-episode-%d.pth.tar' % episode)
                print(f'[BEST] 保存最佳模型! Episode={episode}, Avg Time={best_time_step:.2f}')
            elif episode % options.save_checkpoint_freq == 0 and episode > 0:
                save_checkpoint({
                    'episode': episode,
                    'epsilon': model.epsilon,
                    'state_dict': model.state_dict(),
                    'time_step': test_avg_time if test_avg_time else model.time_step,
                }, False, 'checkpoint-episode-%d.pth.tar' % episode)
                print(f'[CHECKPOINT] 保存检查点! Episode={episode}')

    except KeyboardInterrupt:
        print('\n[INFO] 训练被键盘中断')

    finally:
        # 保存训练总结
        logger.save_summary(best_time_step, episode)
        print(f'\n[INFO] 训练日志已保存: {logger.get_log_path()}')
        print('[INFO] 可以使用以下命令生成可视化:')
        print(f'       python visualizer.py {logger.get_log_path()}')


def test_dqn(model, episode):
    """Test the behavor of dqn when training

       model -- dqn model
       episode -- current training episode
    """
    model.set_eval()
    ave_time = 0.
    for test_case in range(5):
        model.time_step = 0
        flappyBird = game.GameState()
        o, r, terminal = flappyBird.frame_step([1, 0])
        o = preprocess(o)
        model.set_initial_state()
        while True:
            action = model.get_optim_action()
            o, r, terminal = flappyBird.frame_step(action)
            if terminal:
                break
            o = preprocess(o)
            model.current_state = np.append(model.current_state[1:,:,:], o.reshape((1,)+o.shape), axis=0)
            model.increase_time_step()
        ave_time += model.time_step
    ave_time /= 5
    print ('testing: episode: {}, average time: {}'.format(episode, ave_time))
    return ave_time


def play_game(model_file_name, cuda=False, best=True):
    """Play flappy bird with pretrained dqn model

       weight -- model file name containing weight of dqn
       best -- if the model is best or not
    """
    print ('load pretrained model file: ' + model_file_name)
    model = BrainDQN(epsilon=0., mem_size=0, cuda=cuda)
    load_checkpoint(model_file_name, model)

    model.set_eval()
    bird_game = game.GameState()
    model.set_initial_state()
    if cuda:
        model = model.cuda()
    while True:
        action = model.get_optim_action()
        o, r, terminal = bird_game.frame_step(action)
        if terminal:
            break
        o = preprocess(o)

        model.current_state = np.append(model.current_state[1:,:,:], o.reshape((1,)+o.shape), axis=0)

        model.increase_time_step()
    print ('total time step is {}'.format(model.time_step))
