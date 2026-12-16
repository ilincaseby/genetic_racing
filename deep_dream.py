import torch
import torch.nn as nn
from car_env import CarEnv
from models import CarMLP, CarCNN, CarLSTM
from helpers import (
    convert_genom_to_model,
    append_fitness_scores,
    do_action,
    convert_to_genom,
    create_new_generation_deep_dream,
)
from decoder import LatentToGenomDecoderMLP, LatentToGenomDecoderCNN, LatentToGenomDecoderLSTM


def deep_dream_algorithm_mlp(
    samples_per_generation,
    top,
    iterations,
    latent_dim,
    input_dim,
    output_dim,
    difficulty,
    device,
    seed=42,
    render_mode='human',
):
    genom_size, sizes = convert_to_genom(CarMLP(input_dim, output_dim))
    decoder = LatentToGenomDecoderMLP(latent_dim, list(genom_size.shape)[0]).to(device)
    latent_genoms = [torch.randn(latent_dim, dtype=torch.float32, device=device) for _ in range(samples_per_generation)]
    genoms = [decoder(latent_genoms[i].unsqueeze(0)) for i in range(samples_per_generation)]
    models = [convert_genom_to_model(genoms[i], sizes, CarMLP(input_dim, output_dim).to(device)) for i in range(samples_per_generation)]
    env = CarEnv(
        n_cars=samples_per_generation,
        difficulty=difficulty,
        seed=seed,
        render_mode=render_mode,
        compute_images=False,
    )
    best_fitness, avg_fitness, worst_fitness = [], [], []
    cap_fitness = 5.0
    for _ in range(iterations):
        best_fitness_current = 0.0
        obs = env.reset()
        while env.all_done is not True and best_fitness_current < cap_fitness:
            senzor_data = torch.cat(
                [
                    torch.tensor(obs['rays'], dtype=torch.float32),
                    torch.tensor(obs['speed'], dtype=torch.float32).unsqueeze(1),
                ],
                dim=1,
            ).to(device)
            best_fitness_current, obs, rewards, done, info = do_action(senzor_data, models, env, samples_per_generation)
        fitness = env.fitness.tolist()
        append_fitness_scores(fitness, best_fitness, avg_fitness, worst_fitness)
        if best_fitness_current >= cap_fitness:
            break
        children_genoms, top_genoms = create_new_generation_deep_dream(latent_genoms, fitness, top, samples_per_generation, device)
        top_decoded_genoms = [decoder(top_genom.unsqueeze(0)) for top_genom in top_genoms]
        children_decoded_genoms = [decoder(child_genom.unsqueeze(0)) for child_genom in children_genoms]
        for idx, top_genom in enumerate(top_decoded_genoms):
            convert_genom_to_model(top_genom, sizes, models[idx])
        for idx, child in enumerate(children_decoded_genoms):
            convert_genom_to_model(child, sizes, models[top + idx])
        latent_genoms = top_genoms + children_genoms
    env.close()
    return best_fitness, avg_fitness, worst_fitness


def deep_dream_algorithm_cnn(
    samples_per_generation,
    top,
    iterations,
    latent_dim,
    w_h,
    c,
    c_1,
    c_2,
    output_dim,
    difficulty,
    device,
    seed=42,
    render_mode='human',
):
    genom_size, sizes = convert_to_genom(CarCNN(w_h, c, c_1, c_2, output_dim))
    decoder = LatentToGenomDecoderCNN(latent_dim, list(genom_size.shape)[0]).to(device)
    latent_genoms = [torch.randn(latent_dim, dtype=torch.float32, device=device) for _ in range(samples_per_generation)]
    genoms = [decoder(latent_genoms[i].unsqueeze(0)) for i in range(samples_per_generation)]
    models = [convert_genom_to_model(genoms[i], sizes, CarCNN(w_h, c, c_1, c_2, output_dim).to(device)) for i in range(samples_per_generation)]
    env = CarEnv(n_cars=samples_per_generation, difficulty=difficulty, seed=seed, render_mode=render_mode)
    best_fitness, avg_fitness, worst_fitness = [], [], []
    cap_fitness = 5.0
    for _ in range(iterations):
        best_fitness_current = 0.0
        obs = env.reset()
        while env.all_done is not True and best_fitness_current < cap_fitness:
            image_data = torch.tensor(obs['image'], dtype=torch.float32, device=device).permute(0, 3, 1, 2) / 255.0
            best_fitness_current, obs, rewards, done, info = do_action(image_data, models, env, samples_per_generation)
        fitness = env.fitness.tolist()
        append_fitness_scores(fitness, best_fitness, avg_fitness, worst_fitness)
        if best_fitness_current >= cap_fitness:
            break
        children_genoms, top_genoms = create_new_generation_deep_dream(latent_genoms, fitness, top, samples_per_generation, device)
        top_decoded_genoms = [decoder(top_genom.unsqueeze(0)) for top_genom in top_genoms]
        children_decoded_genoms = [decoder(child_genom.unsqueeze(0)) for child_genom in children_genoms]
        for idx, top_genom in enumerate(top_decoded_genoms):
            convert_genom_to_model(top_genom, sizes, models[idx])
        for idx, child in enumerate(children_decoded_genoms):
            convert_genom_to_model(child, sizes, models[top + idx])
        latent_genoms = top_genoms + children_genoms
    env.close()
    return best_fitness, avg_fitness, worst_fitness


def deep_dream_algorithm_lstm(
    samples_per_generation,
    top,
    iterations,
    latent_dim,
    w_h,
    c,
    c_1,
    c_2,
    output_dim,
    hidden_size,
    difficulty,
    device,
    seq_length,
    seed=42,
    render_mode='human',
):
    genom_size, sizes = convert_to_genom(CarLSTM(w_h, c, c_1, c_2, output_dim, hidden_size))
    decoder = LatentToGenomDecoderLSTM(latent_dim, list(genom_size.shape)[0]).to(device)
    latent_genoms = [torch.randn(latent_dim, dtype=torch.float32, device=device) for _ in range(samples_per_generation)]
    genoms = [decoder(latent_genoms[i].unsqueeze(0)) for i in range(samples_per_generation)]
    models = [
        convert_genom_to_model(genoms[i], sizes, CarLSTM(w_h, c, c_1, c_2, output_dim, hidden_size).to(device))
        for i in range(samples_per_generation)
    ]
    env = CarEnv(n_cars=samples_per_generation, difficulty=difficulty, seed=seed, render_mode=render_mode)
    best_fitness, avg_fitness, worst_fitness = [], [], []
    cap_fitness = 5.0
    for _ in range(iterations):
        best_fitness_current = 0.0
        obs = env.reset()
        seq_image_data = torch.zeros(samples_per_generation, 1, seq_length, c, w_h, w_h, device=device)
        while env.all_done is not True and best_fitness_current < cap_fitness:
            image_data = torch.tensor(obs['image'], dtype=torch.float32, device=device).permute(0, 3, 1, 2) / 255.0
            seq_image_data = torch.cat(
                [seq_image_data, image_data.unsqueeze(1).unsqueeze(1)], dim=2
            )[:, :, -seq_length:, :, :, :]
            best_fitness_current, obs, rewards, done, info = do_action(seq_image_data, models, env, samples_per_generation)
        fitness = env.fitness.tolist()
        append_fitness_scores(fitness, best_fitness, avg_fitness, worst_fitness)
        if best_fitness_current >= cap_fitness:
            break
        children_genoms, top_genoms = create_new_generation_deep_dream(latent_genoms, fitness, top, samples_per_generation, device)
        top_decoded_genoms = [decoder(top_genom.unsqueeze(0)) for top_genom in top_genoms]
        children_decoded_genoms = [decoder(child_genom.unsqueeze(0)) for child_genom in children_genoms]
        for idx, top_genom in enumerate(top_decoded_genoms):
            convert_genom_to_model(top_genom, sizes, models[idx])
        for idx, child in enumerate(children_decoded_genoms):
            convert_genom_to_model(child, sizes, models[top + idx])
        latent_genoms = top_genoms + children_genoms
    env.close()
    return best_fitness, avg_fitness, worst_fitness
