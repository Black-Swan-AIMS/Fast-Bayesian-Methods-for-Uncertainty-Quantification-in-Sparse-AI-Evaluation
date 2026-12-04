"""Portable sufficient-statistic Bayesian predictors; Python standard library."""
from functools import lru_cache
import json
import math
from pathlib import Path


def observations(input, labeled):
    subject, item = input
    result = []
    for old, label in labeled or []:
        if old[0] == subject and old[1].get('benchmark_id', '') == item.get('benchmark_id', ''):
            if label not in (0, 1): raise ValueError('Matching observations must be binary.')
            result.append((old, int(label)))
    return result


def groups(input):
    item = input[1]
    length = len(item.get('item_content', ''))
    return ('all', str(sum(length >= b for b in (256, 1024, 4096))),
            str((bool(item.get('item_features', '')), bool(item.get('interactors', '')))))


@lru_cache(maxsize=128)
def grouped_state(signature):
    states = []
    for grouping in range(3):
        for mean in (.25, .5, .75):
            for strength in (2., 8.):
                a, b = mean*strength, (1-mean)*strength
                counts = {}; logw = 0.
                for gs, label in signature:
                    group = gs[grouping]; s, f = counts.get(group, (0, 0))
                    p = (a+s)/(a+b+s+f)
                    logw += math.log(p if label else 1-p)
                    counts[group] = s+label, f+1-label
                states.append((grouping, a, b, counts, logw))
    top = max(x[-1] for x in states); total = math.fsum(math.exp(x[-1]-top) for x in states)
    return [(g, a, b, c, math.exp(lw-top)/total) for g, a, b, c, lw in states]


def original18(input, labeled=None):
    obs = observations(input, labeled); target = groups(input)
    signature = tuple((groups(x), y) for x, y in obs)
    values = []
    for group, a, b, counts, weight in grouped_state(signature):
        s, f = counts.get(target[group], (0, 0)); values.append(weight*(a+s)/(a+b+s+f))
    return float(math.fsum(values))


def beta1(input, labeled=None):
    obs = observations(input, labeled)
    return float((1+sum(y for x, y in obs))/(2+len(obs)))


class ModelPrior:
    def __init__(self, root):
        self.prior = json.loads((Path(root)/'assets'/'model_priors.json').read_text())

    def predict(self, input, labeled=None):
        name = str(input[0].get('normalized_name', '')).strip().casefold()
        mean = self.prior['model_means'].get(name, self.prior['global_mean'])
        obs = observations(input, labeled); successes = sum(y for x, y in obs)
        return float((2*mean+successes)/(2+len(obs)))
