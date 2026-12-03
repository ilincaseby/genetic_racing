import torch
import torch.nn as nn
from car_env import CarEnv
from models import CarMLP, CarCNN, CarLSTM
from helpers import create_new_generation, convert_genom_to_model, append_fitness_scores, do_action

def simple_ga_algorithm_mlp(samples_per_generation, top, iterations, input_dim, output_dim, difficulty, device, seed=42, render_mode='human'):
    models = [CarMLP(input_dim, output_dim).to(device) for _ in range(samples_per_generation)]
    env = CarEnv(n_cars=samples_per_generation, difficulty=difficulty, seed=seed, render_mode=render_mode)
    best_fitness, avg_fitness, worst_fitness = [], [], []
    cap_fitness = 5.0
    best_fitness_current = 0.0
    for i in range(iterations):
        obs = env.reset()
        while env.all_done is not True and cap_fitness > best_fitness_current:
            senzor_data = torch.cat([torch.tensor(obs['rays']).to(torch.float32), torch.tensor(obs['speed']).unsqueeze(1).to(torch.float32)], dim=1).to(device)
            best_fitness_current, obs, rewards, done, info = do_action(senzor_data, models, env, samples_per_generation)
        if best_fitness_current > cap_fitness:
            break
        best_fitness_current = 0.0
        fitness = env.fitness.tolist()
        append_fitness_scores(fitness, best_fitness, avg_fitness, worst_fitness)
        children, top_genoms, genom_size = create_new_generation(models, fitness, top, samples_per_generation, device)
        top_models = [convert_genom_to_model(top_genom, genom_size, CarMLP(input_dim, output_dim)).to(device) for top_genom in top_genoms]
        children_models = [convert_genom_to_model(child, genom_size, CarMLP(input_dim, output_dim)).to(device) for child in children]
        models = top_models + children_models
    return best_fitness, avg_fitness, worst_fitness

def simple_ga_algorithm_cnn(samples_per_generation, top, iterations, w_h, c, c_1, c_2, output_dim, difficulty, device, seed=42, render_mode='human'):
    models = [CarCNN(w_h, c, c_1, c_2, output_dim).to(device) for _ in range(samples_per_generation)]
    env = CarEnv(n_cars=samples_per_generation, difficulty=difficulty, seed=seed, render_mode=render_mode)
    best_fitness, avg_fitness, worst_fitness = [], [], []
    cap_fitness = 5.0
    best_fitness_current = 0.0
    for i in range(iterations):
        obs = env.reset()
        while env.all_done is not True and cap_fitness > best_fitness_current:
            image_data = torch.tensor(obs['image']).to(torch.float32).to(device).permute(0, 3, 1, 2) / 255.0
            best_fitness_current, obs, rewards, done, info = do_action(image_data, models, env, samples_per_generation)
        if best_fitness_current > cap_fitness:
            break
        fitness = env.fitness.tolist()
        append_fitness_scores(fitness, best_fitness, avg_fitness, worst_fitness)
        children, top_genoms, genom_size = create_new_generation(models, fitness, top, samples_per_generation, device)
        top_models = [convert_genom_to_model(top_genom, genom_size, CarCNN(w_h, c, c_1, c_2, output_dim)).to(device) for top_genom in top_genoms]
        children_models = [convert_genom_to_model(child, genom_size, CarCNN(w_h, c, c_1, c_2, output_dim)).to(device) for child in children]
        models = top_models + children_models
    return best_fitness, avg_fitness, worst_fitness

def simple_ga_algorithm_lstm(samples_per_generation, top, iterations, w_h, c, c_1, c_2, output_dim, hidden_size, difficulty, device, seq_length, seed=42, render_mode='human'):
    models = [CarLSTM(w_h, c, c_1, c_2, output_dim, hidden_size).to(device) for _ in range(samples_per_generation)]
    env = CarEnv(n_cars=samples_per_generation, difficulty=difficulty, seed=seed, render_mode=render_mode)
    best_fitness, avg_fitness, worst_fitness = [], [], []
    cap_fitness = 5.0
    best_fitness_current = 0.0
    for i in range(iterations):
        obs = env.reset()
        seq_image_data = torch.zeros(samples_per_generation, 1, seq_length, c, w_h, w_h).to(device)
        while env.all_done is not True and cap_fitness > best_fitness_current:
            image_data = torch.tensor(obs['image']).to(torch.float32).to(device).permute(0, 3, 1, 2) / 255.0
            seq_image_data = torch.cat([seq_image_data, image_data.unsqueeze(1).unsqueeze(1)], dim=2)[:, :, -seq_length:, :, :, :]
            best_fitness_current, obs, rewards, done, info = do_action(seq_image_data, models, env, samples_per_generation)
        if best_fitness_current > cap_fitness:
            break
        best_fitness_current = 0.0
        fitness = env.fitness.tolist()
        append_fitness_scores(fitness, best_fitness, avg_fitness, worst_fitness)
        children, top_genoms, genom_size = create_new_generation(models, fitness, top, samples_per_generation, device)
        top_models = [convert_genom_to_model(top_genom, genom_size, CarLSTM(w_h, c, c_1, c_2, output_dim, hidden_size)).to(device) for top_genom in top_genoms]
        children_models = [convert_genom_to_model(child, genom_size, CarLSTM(w_h, c, c_1, c_2, output_dim, hidden_size)).to(device) for child in children]
        models = top_models + children_models
    return best_fitness, avg_fitness, worst_fitness