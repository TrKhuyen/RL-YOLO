"""Balanced preference sampling with bounded expected image exposure."""
from collections import Counter, defaultdict
import numpy as np
import torch

def sampling_probabilities(records, class_mix=.5, max_image_repeat=5.):
    """Balance sign, positive type, class and target, then cap image probability.

    The cap is an expected-exposure bound, not a hard maximum count. All pairs
    concerning a given GT live in its image and inherit the image-level bound.
    Scarce groups are never forced at the cost of violating this cap.
    """
    if not records or not 0 <= class_mix <= 1 or max_image_repeat < 1:
        raise ValueError('Invalid sampler configuration')
    strata = defaultdict(list)
    for i, r in enumerate(records):
        strata[(bool(r['chosen_keep']), r['group'])].append(i)
    signs = {key[0] for key in strata}
    weight = np.zeros(len(records), dtype=np.float64)
    for (sign, group), indices in strata.items():
        group_count = sum(s == sign for s, _ in strata)
        class_units = defaultdict(lambda: defaultdict(list))
        for i in indices:
            r = records[i]
            unit = (r['image_id'], r['target_gt'] if r['target_gt'] is not None else f"slot{r['slot']}")
            class_units[r['class_id']][unit].append(i)
        for units in class_units.values():
            for members in units.values():
                for i in members:
                    balanced = 1 / (len(class_units) * len(units) * len(members))
                    weight[i] = ((1 - class_mix) / len(indices) + class_mix * balanced) / (len(signs) * group_count)
    images = sorted({r['image_id'] for r in records})
    position = {image: i for i, image in enumerate(images)}
    mapping = np.array([position[r['image_id']] for r in records])
    image_weight = np.bincount(mapping, weights=weight, minlength=len(images))
    cap = min(1., max_image_repeat / len(images))
    # Water-fill image mass; preserve within-image pair weights.
    result = np.zeros(len(images))
    remaining = np.ones(len(images), dtype=bool)
    mass = 1.
    while remaining.any():
        proposal = image_weight[remaining] / image_weight[remaining].sum() * mass
        hits = proposal > cap + 1e-14
        locations = np.flatnonzero(remaining)
        if not hits.any():
            result[locations] = proposal
            break
        capped = locations[hits]
        result[capped] = cap
        remaining[capped] = False
        mass -= cap * len(capped)
    weight *= result[mapping] / image_weight[mapping]
    if not np.isclose(weight.sum(), 1.) or result.max() > cap + 1e-10:
        raise ValueError('Sampler failed image exposure bound')
    group_mass, class_mass = Counter(), Counter()
    for r, w in zip(records, weight):
        group_mass[r['group']] += float(w)
        class_mass[str(r['class_id'])] += float(w)
    return torch.tensor(weight, dtype=torch.double), {
        'type': 'sign_group_class_target_mixture_then_image_cap', 'class_mix': class_mix,
        'max_image_repeat_factor': max_image_repeat, 'eligible_images': len(images),
        'max_image_probability': float(result.max()), 'image_probability_cap': cap,
        'expected_keep_fraction': sum(float(w) for r, w in zip(records, weight) if r['chosen_keep']),
        'expected_group_probability': dict(group_mass), 'expected_class_probability': dict(class_mass),
        'bound_scope': 'expected image exposure; not hard per-run count or equal class gradient'}
