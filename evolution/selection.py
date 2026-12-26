"""Rank-based selection, elitism, culling, crossover, and Gaussian mutation."""

from __future__ import annotations

import random
from typing import List, Optional, Sequence, Tuple

import torch

from engine.model import ChessEvalNet


def rank_population(
    scores: Sequence[float],
    tie_breakers: Optional[Sequence[float]] = None,
    rng: Optional[random.Random] = None,
) -> List[int]:
    """Return population indices sorted from highest fitness to lowest.

    Uses optional secondary `tie_breakers` (e.g., Buchholz score) and random
    tertiary tie-breaking so equal-scoring agents don't suffer index bias.
    """
    n = len(scores)
    if rng is None:
        rng = random.Random()
    tb = tie_breakers if tie_breakers is not None else [0.0] * n
    noise = [rng.random() for _ in range(n)]
    indices = list(range(n))
    indices.sort(key=lambda i: (scores[i], tb[i], noise[i]), reverse=True)
    return indices


@torch.no_grad()
def crossover_models(
    parent_a: ChessEvalNet,
    parent_b: ChessEvalNet,
    generator: Optional[torch.Generator] = None,
) -> ChessEvalNet:
    """Create a child via element-wise uniform crossover between two parents."""
    child = parent_a.clone()
    for p_child, p_b in zip(child.parameters(), parent_b.parameters()):
        mask = torch.rand(p_child.shape, device=p_child.device, generator=generator) < 0.5
        p_child.data.copy_(torch.where(mask, p_b.data, p_child.data))
    child.eval()
    return child


@torch.no_grad()
def mutate_model(
    model: ChessEvalNet,
    mutation_rate: float = 0.15,
    mutation_std: float = 0.05,
    generator: Optional[torch.Generator] = None,
) -> ChessEvalNet:
    """Apply element-wise Gaussian mutation in-place and return `model`."""
    if mutation_rate <= 0.0 or mutation_std <= 0.0:
        return model

    for param in model.parameters():
        mask = (
            torch.rand(param.shape, device=param.device, generator=generator)
            < mutation_rate
        )
        noise = (
            torch.randn(param.shape, device=param.device, generator=generator)
            * mutation_std
        )
        param.data.add_(noise * mask.to(param.dtype))
    model.eval()
    return model


def evolve_population(
    population: Sequence[ChessEvalNet],
    scores: Sequence[float],
    elite_ratio: float = 0.25,
    survival_ratio: float = 0.5,
    mutation_rate: float = 0.15,
    mutation_std: float = 0.05,
    crossover_rate: float = 0.3,
    tie_breakers: Optional[Sequence[float]] = None,
    rng: Optional[random.Random] = None,
    torch_generator: Optional[torch.Generator] = None,
) -> Tuple[List[ChessEvalNet], List[int]]:
    """Select elites, cull bottom performers, and repopulate via mutation/crossover.

    Returns:
        `(next_population, ranked_indices)` where `next_population[0]` is an exact
        clone of the #1 ranked individual from the completed generation.
    """
    pop_size = len(population)
    if pop_size == 0:
        raise ValueError("Population cannot be empty.")

    if rng is None:
        rng = random.Random()

    ranked = rank_population(scores, tie_breakers=tie_breakers, rng=rng)

    elite_count = max(1, min(pop_size, int(round(pop_size * elite_ratio))))
    survivor_count = max(
        elite_count, min(pop_size, int(round(pop_size * survival_ratio)))
    )

    survivors = [population[idx] for idx in ranked[:survivor_count]]

    # 1. Preserve top K% elites untouched
    next_pop: List[ChessEvalNet] = [
        population[idx].clone() for idx in ranked[:elite_count]
    ]

    # 2. Cull bottom individuals and fill remaining slots from surviving parents
    while len(next_pop) < pop_size:
        if len(survivors) >= 2 and rng.random() < crossover_rate:
            pa, pb = rng.sample(survivors, 2)
            child = crossover_models(pa, pb, generator=torch_generator)
        else:
            parent = rng.choice(survivors)
            child = parent.clone()

        mutate_model(
            child,
            mutation_rate=mutation_rate,
            mutation_std=mutation_std,
            generator=torch_generator,
        )
        next_pop.append(child)

    return next_pop, ranked
