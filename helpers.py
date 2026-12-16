import torch
import torch.nn as nn
from car_env import CarEnv
import random
import statistics
import matplotlib.pyplot as plt
from functools import reduce

def convert_to_genom(model: nn.Module):
    return torch.cat([param.detach().clone().view(-1) for param in model.parameters()], dim=0), [param.size() for param in model.parameters()]

def convert_genom_to_model(genom, sizes, model):
    idx = 0
    param_tensors = []
    for size in sizes:
        if len(size) == 1:
            param_tensors.append(genom[idx: idx + size[0]])
            idx += size[0]
        else:
            total_size = reduce(lambda x, y: x * y, list(size))
            next_idx = idx + total_size
            param_tensors.append(genom[idx: next_idx].view(list(size)))
            idx = next_idx
    for params, param_tensors in zip(model.parameters(), param_tensors):
        params.copy_(param_tensors)
    return model

def get_top_models(models, fitness_scores, top=5):
    models_and_scores = list(zip(models, fitness_scores))
    models_and_scores.sort(key=lambda x: (x[1]))
    models_and_scores.reverse()
    return models_and_scores[0:min(top, len(models_and_scores))]

def choose_parents(models, fitness_scores, top=5, len_pairs=50):
    elites_and_fit = get_top_models(models, fitness_scores, top=top)
    def not_in_elites(x):
        for elite_model, fitness_score in elites_and_fit:
            if torch.equal(elite_model, x[0]):
                return False
        return True
    list_models_and_fitness = list(zip(models, fitness_scores))
    poorer_models_and_fit = [a for a in list_models_and_fitness if not_in_elites(a) is True]
    pairs = []
    while len(pairs) < len_pairs:
        poorer_models = [p[0] for p in poorer_models_and_fit]
        poorer_models_chances = [p[1] + 0.01 for p in poorer_models_and_fit]
        other_parent = random.choices(poorer_models, weights=poorer_models_chances, k=1)[0]
        for elite_model, fitness_score in elites_and_fit:
            pairs.append((elite_model, other_parent))
        poorer_models_and_fit = [p for p in poorer_models_and_fit if torch.equal(other_parent, p[0]) is False]
    return pairs[0: len_pairs]

def apply_crossover(pairs, device):
    return [torch.where(torch.randint(0, 2, size=parentA.shape).to(device) < 0.5, parentA, parentB) for parentA, parentB in pairs]

def apply_mutations(children, device):
    return [child + torch.clamp(torch.randn(child.shape) * 0.3, min=-0.75, max=0.75).to(device) for child in children]

def apply_mutations_deep_dream(children, device):
    return [child + torch.clamp(torch.randn(child.shape) * .3, min=-0.75, max=0.75).to(device) for child in children]

def apply_mutations_open_ai(genom_model, n, std, device):
    """Antithetic (mirrored) sampling: eps ~ N(0, I), children = theta +/- std * eps."""
    half = n // 2
    eps_half = [torch.randn(genom_model.shape, device=device) for _ in range(half)]
    mutations = []
    for e in eps_half:
        mutations.append(e)
        mutations.append(-e)
    if n % 2 == 1:
        mutations.append(torch.randn(genom_model.shape, device=device))
    children = [genom_model + std * e for e in mutations]
    return children, mutations

def append_fitness_scores(fitness, best, avg, worst):
    best.append(max(fitness))
    worst.append(min(fitness))
    avg.append((sum(fitness) / len(fitness)))

def do_action(data, models, env, samples_per_generation):
    actions = torch.zeros((samples_per_generation, 2), dtype=torch.float32)
    alive = env.alive
    for i in range(samples_per_generation):
        if alive[i]:
            actions[i] = models[i](data[i]).detach().cpu()
    obs, rewards, done, info = env.step(actions)
    best_fitness_current = max(env.fitness.tolist())
    return best_fitness_current, obs, rewards, done, info

def create_new_generation(models, fitness, top, samples_per_generation, device):
    genoms_and_sizes = [convert_to_genom(model) for model in models]
    genoms = [genom_and_size[0] for genom_and_size in genoms_and_sizes]
    top_genoms = [a[0] for a in get_top_models(genoms, fitness, top=top)]
    pairs = choose_parents(genoms, fitness, top=top, len_pairs=samples_per_generation-top)
    children = apply_crossover(pairs, device)
    children = apply_mutations(children, device)
    return children, top_genoms, genoms_and_sizes[0][1]

def create_new_generation_deep_dream(genoms, fitness, top, samples_per_generation, device):
    top_genoms = [a[0] for a in get_top_models(genoms, fitness, top=top)]
    pairs = choose_parents(genoms, fitness, top=top, len_pairs=samples_per_generation-top)
    children = apply_crossover(pairs, device)
    children = apply_mutations_deep_dream(children, device)
    return children, top_genoms

def plot_list(values, title, x_axis_name, y_axis_name, path):
    fig, ax = plt.subplots()
    try:
        ax.plot(values)
        ax.set_title(title)
        ax.set_xlabel(x_axis_name)
        ax.set_ylabel(y_axis_name)
        fig.tight_layout()
        fig.savefig(path)
    finally:
        plt.close(fig)

def get_device():
    device = torch.device('cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    return device

def set_seed(seed = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
