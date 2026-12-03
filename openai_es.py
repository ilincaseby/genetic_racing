import torch
import torch.nn as nn
from functools import reduce
from car_env import CarEnv
from models import CarMLP, CarCNN, CarLSTM
from helpers import create_new_generation, convert_genom_to_model, append_fitness_scores, do_action, convert_to_genom, apply_mutations_open_ai, statistics

def train_with_openai_es_mlp(iterations, samples_each_iter, input_dim, output_dim, device, difficulty, lr=0.03, seed=42, std=0.05, render_mode='human'):
    model = CarMLP(input_dim, output_dim).to(device)
    env = CarEnv(n_cars=samples_each_iter, difficulty=difficulty, seed=seed, render_mode=render_mode)
    best_fitness, avg_fitness, worst_fitness = [], [], []
    cap_fitness = 5.0
    for i in range(iterations):
        best_fitness_current = 0.0
        obs = env.reset()
        genom_model, sizes = convert_to_genom(model)
        children_genoms, mutations = apply_mutations_open_ai(genom_model, samples_each_iter, std, device)
        children_models = [convert_genom_to_model(genom, sizes, CarMLP(input_dim, output_dim).to(device)) for genom in children_genoms]
        while env.all_done is not True and best_fitness_current < cap_fitness:
            senzor_data = torch.cat([torch.tensor(obs['rays']).to(torch.float32), torch.tensor(obs['speed']).unsqueeze(1).to(torch.float32)], dim=1).to(device)
            best_fitness_current, obs, rewards, done, info = do_action(senzor_data, children_models, env, samples_each_iter)
        if best_fitness_current > cap_fitness:
            break
        fitness = env.fitness.tolist()
        append_fitness_scores(fitness, best_fitness, avg_fitness, worst_fitness)
        std_fitness = statistics.stdev(fitness)
        mean_fitness = sum(fitness) / len(fitness)
        a_fitness = [(f - mean_fitness) / std_fitness for f in fitness]
        acc = torch.zeros(genom_model.shape).to(device)
        genom_model = genom_model + ((reduce(lambda acc, i: acc + (mutations[i] * a_fitness[i]), range(samples_each_iter), acc)) / (samples_each_iter * std) * lr)
        model = convert_genom_to_model(genom_model, sizes, CarMLP(input_dim, output_dim).to(device))
    return best_fitness, avg_fitness, worst_fitness

def train_with_openai_es_cnn(iterations, samples_each_iter, w_h, c, c_1, c_2, output_dim, device, difficulty, lr=0.03, seed=42, std=0.05, render_mode='human'):
    model = CarCNN(w_h, c, c_1, c_2, output_dim).to(device)
    env = CarEnv(n_cars=samples_each_iter, difficulty=difficulty, seed=seed, render_mode=render_mode)
    best_fitness, avg_fitness, worst_fitness = [], [], []
    cap_fitness = 5.0
    for i in range(iterations):
        best_fitness_current = 0.0
        obs = env.reset()
        genom_model, sizes = convert_to_genom(model)
        children_genoms, mutations = apply_mutations_open_ai(genom_model, samples_each_iter, std, device)
        children_models = [convert_genom_to_model(genom, sizes, CarCNN(w_h, c, c_1, c_2, output_dim).to(device)) for genom in children_genoms]
        while env.all_done is not True and best_fitness_current < cap_fitness:
            image_data = torch.tensor(obs['image']).to(torch.float32).to(device).permute(0, 3, 1, 2) / 255.0
            best_fitness_current, obs, rewards, done, info = do_action(image_data, children_models, env, samples_each_iter)
        if best_fitness_current > cap_fitness:
            break
        fitness = env.fitness.tolist()
        append_fitness_scores(fitness, best_fitness, avg_fitness, worst_fitness)
        std_fitness = statistics.stdev(fitness)
        mean_fitness = sum(fitness) / len(fitness)
        a_fitness = [(f - mean_fitness) / std_fitness for f in fitness]
        acc = torch.zeros(genom_model.shape).to(device)
        genom_model = genom_model + ((reduce(lambda acc, i: acc + (mutations[i] * a_fitness[i]), range(samples_each_iter), acc)) / (samples_each_iter * std) * lr)
        model = convert_genom_to_model(genom_model, sizes, CarCNN(w_h, c, c_1, c_2, output_dim).to(device))
    return best_fitness, avg_fitness, worst_fitness

def train_with_openai_es_lstm(iterations, samples_each_iter, w_h, c, c_1, c_2, hidden_size, seq_length, output_dim, device, difficulty, lr=0.03, seed=42, std=0.05, render_mode='human'):
    model = CarLSTM(w_h, c, c_1, c_2, output_dim, hidden_size).to(device)
    env = CarEnv(n_cars=samples_each_iter, difficulty=difficulty, seed=seed, render_mode=render_mode)
    best_fitness, avg_fitness, worst_fitness = [], [], []
    cap_fitness = 5.0
    for i in range(iterations):
        best_fitness_current = 0.0
        obs = env.reset()
        genom_model, sizes = convert_to_genom(model)
        children_genoms, mutations = apply_mutations_open_ai(genom_model, samples_each_iter, std, device)
        children_models = [convert_genom_to_model(genom, sizes, CarLSTM(w_h, c, c_1, c_2, output_dim, hidden_size).to(device)) for genom in children_genoms]
        seq_image_data = torch.zeros(samples_each_iter, 1, seq_length, c, w_h, w_h).to(device)
        while env.all_done is not True and best_fitness_current < cap_fitness:
            image_data = torch.tensor(obs['image']).to(torch.float32).to(device).permute(0, 3, 1, 2) / 255.0
            seq_image_data = torch.cat([seq_image_data, image_data.unsqueeze(1).unsqueeze(1)], dim=2)[:, :, -seq_length:, :, :, :]
            best_fitness_current, obs, rewards, done, info = do_action(seq_image_data, children_models, env, samples_each_iter)
        if best_fitness_current > cap_fitness:
            break
        fitness = env.fitness.tolist()
        append_fitness_scores(fitness, best_fitness, avg_fitness, worst_fitness)
        std_fitness = statistics.stdev(fitness)
        mean_fitness = sum(fitness) / len(fitness)
        a_fitness = [(f - mean_fitness) / std_fitness for f in fitness]
        acc = torch.zeros(genom_model.shape).to(device)
        genom_model = genom_model + ((reduce(lambda acc, i: acc + (mutations[i] * a_fitness[i]), range(samples_each_iter), acc)) / (samples_each_iter * std) * lr)
        model = convert_genom_to_model(genom_model, sizes, CarLSTM(w_h, c, c_1, c_2, output_dim, hidden_size).to(device))
    return best_fitness, avg_fitness, worst_fitness