import torch
import torch.nn as nn
from car_env import CarEnv
from models import CarMLP, CarCNN, CarLSTM
from helpers import (
    convert_genom_to_model,
    append_fitness_scores,
    do_action,
    convert_to_genom,
    apply_mutations_open_ai,
)


def _rank_shaping(fitness):
    """Centered rank transformation in [-0.5, 0.5] (Salimans et al., OpenAI ES)."""
    n = len(fitness)
    order = sorted(range(n), key=lambda idx: fitness[idx])
    ranks = [0.0] * n
    for rank, idx in enumerate(order):
        ranks[idx] = (rank / (n - 1)) - 0.5 if n > 1 else 0.0
    return ranks


def _es_update(genom_model, mutations, fitness, lr, std):
    """Standard OpenAI ES update with centered rank shaping and zero-variance guard."""
    if max(fitness) - min(fitness) < 1e-12:
        return genom_model
    shaped = _rank_shaping(fitness)
    n = len(mutations)
    grad = torch.zeros_like(genom_model)
    for m, a in zip(mutations, shaped):
        grad.add_(m, alpha=a)
    return genom_model + (lr / (n * std)) * grad


def train_with_openai_es_mlp(
    iterations,
    samples_each_iter,
    input_dim,
    output_dim,
    device,
    difficulty,
    lr=0.03,
    seed=42,
    std=0.05,
    render_mode='human',
):
    model = CarMLP(input_dim, output_dim).to(device)
    env = CarEnv(
        n_cars=samples_each_iter,
        difficulty=difficulty,
        seed=seed,
        render_mode=render_mode,
        compute_images=False,
    )
    best_fitness, avg_fitness, worst_fitness = [], [], []
    cap_fitness = 5.0
    children_models = [CarMLP(input_dim, output_dim).to(device) for _ in range(samples_each_iter)]
    for _ in range(iterations):
        best_fitness_current = 0.0
        obs = env.reset()
        genom_model, sizes = convert_to_genom(model)
        children_genoms, mutations = apply_mutations_open_ai(genom_model, samples_each_iter, std, device)
        for idx, genom in enumerate(children_genoms):
            convert_genom_to_model(genom, sizes, children_models[idx])
        while env.all_done is not True and best_fitness_current < cap_fitness:
            senzor_data = torch.cat(
                [
                    torch.tensor(obs['rays'], dtype=torch.float32),
                    torch.tensor(obs['speed'], dtype=torch.float32).unsqueeze(1),
                ],
                dim=1,
            ).to(device)
            best_fitness_current, obs, rewards, done, info = do_action(
                senzor_data, children_models, env, samples_each_iter
            )
        fitness = env.fitness.tolist()
        append_fitness_scores(fitness, best_fitness, avg_fitness, worst_fitness)
        if best_fitness_current >= cap_fitness:
            break
        genom_model = _es_update(genom_model, mutations, fitness, lr=lr, std=std)
        convert_genom_to_model(genom_model, sizes, model)
    env.close()
    return best_fitness, avg_fitness, worst_fitness


def train_with_openai_es_cnn(
    iterations,
    samples_each_iter,
    w_h,
    c,
    c_1,
    c_2,
    output_dim,
    device,
    difficulty,
    lr=0.03,
    seed=42,
    std=0.05,
    render_mode='human',
):
    model = CarCNN(w_h, c, c_1, c_2, output_dim).to(device)
    env = CarEnv(n_cars=samples_each_iter, difficulty=difficulty, seed=seed, render_mode=render_mode)
    best_fitness, avg_fitness, worst_fitness = [], [], []
    cap_fitness = 5.0
    children_models = [CarCNN(w_h, c, c_1, c_2, output_dim).to(device) for _ in range(samples_each_iter)]
    for _ in range(iterations):
        best_fitness_current = 0.0
        obs = env.reset()
        genom_model, sizes = convert_to_genom(model)
        children_genoms, mutations = apply_mutations_open_ai(genom_model, samples_each_iter, std, device)
        for idx, genom in enumerate(children_genoms):
            convert_genom_to_model(genom, sizes, children_models[idx])
        while env.all_done is not True and best_fitness_current < cap_fitness:
            image_data = torch.tensor(obs['image'], dtype=torch.float32, device=device).permute(0, 3, 1, 2) / 255.0
            best_fitness_current, obs, rewards, done, info = do_action(
                image_data, children_models, env, samples_each_iter
            )
        fitness = env.fitness.tolist()
        append_fitness_scores(fitness, best_fitness, avg_fitness, worst_fitness)
        if best_fitness_current >= cap_fitness:
            break
        genom_model = _es_update(genom_model, mutations, fitness, lr=lr, std=std)
        convert_genom_to_model(genom_model, sizes, model)
    env.close()
    return best_fitness, avg_fitness, worst_fitness


def train_with_openai_es_lstm(
    iterations,
    samples_each_iter,
    w_h,
    c,
    c_1,
    c_2,
    hidden_size,
    seq_length,
    output_dim,
    device,
    difficulty,
    lr=0.03,
    seed=42,
    std=0.05,
    render_mode='human',
):
    model = CarLSTM(w_h, c, c_1, c_2, output_dim, hidden_size).to(device)
    env = CarEnv(n_cars=samples_each_iter, difficulty=difficulty, seed=seed, render_mode=render_mode)
    best_fitness, avg_fitness, worst_fitness = [], [], []
    cap_fitness = 5.0
    children_models = [
        CarLSTM(w_h, c, c_1, c_2, output_dim, hidden_size).to(device) for _ in range(samples_each_iter)
    ]
    for _ in range(iterations):
        best_fitness_current = 0.0
        obs = env.reset()
        genom_model, sizes = convert_to_genom(model)
        children_genoms, mutations = apply_mutations_open_ai(genom_model, samples_each_iter, std, device)
        for idx, genom in enumerate(children_genoms):
            convert_genom_to_model(genom, sizes, children_models[idx])
        seq_image_data = torch.zeros(samples_each_iter, 1, seq_length, c, w_h, w_h, device=device)
        while env.all_done is not True and best_fitness_current < cap_fitness:
            image_data = torch.tensor(obs['image'], dtype=torch.float32, device=device).permute(0, 3, 1, 2) / 255.0
            seq_image_data = torch.cat(
                [seq_image_data, image_data.unsqueeze(1).unsqueeze(1)], dim=2
            )[:, :, -seq_length:, :, :, :]
            best_fitness_current, obs, rewards, done, info = do_action(
                seq_image_data, children_models, env, samples_each_iter
            )
        fitness = env.fitness.tolist()
        append_fitness_scores(fitness, best_fitness, avg_fitness, worst_fitness)
        if best_fitness_current >= cap_fitness:
            break
        genom_model = _es_update(genom_model, mutations, fitness, lr=lr, std=std)
        convert_genom_to_model(genom_model, sizes, model)
    env.close()
    return best_fitness, avg_fitness, worst_fitness
