"""Recompute percentile intervals from the bundled paired frequency counts."""
import numpy as np


def crossed_interval(bins, draws, rng_seed):
    counts = np.array([count for count, _ in bins])
    vectors = np.array([vector for _, vector in bins])
    users = int(counts.sum())
    seeds = vectors.shape[1]
    rng = np.random.default_rng(rng_seed)
    user_prob = counts / users
    seed_prob = np.full(seeds, 1 / seeds)
    resampled = np.empty(draws)
    for start in range(0, draws, 256):
        chunk = resampled[start:start + 256]
        user_sample = rng.multinomial(users, user_prob, size=len(chunk))
        seed_sample = rng.multinomial(seeds, seed_prob, size=len(chunk))
        chunk[:] = ((user_sample @ vectors) * seed_sample).sum(axis=1) / (users * seeds)
    return np.quantile(resampled, [0.025, 0.975]).tolist()
