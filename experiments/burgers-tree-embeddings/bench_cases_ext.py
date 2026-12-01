"""Appended training-only cohort for benchmark v1 (does not change bench_cases.py or any v1 reference).

Same three localized families and parameter ranges as the v1 training cohort, a separate seed.
Used only to train data-hungry baselines. Never scored, never mixed with development or test cases.
"""
import numpy as np
import bench_cases as B

SEED = 2026113005
COUNT = 96


COHORTS = dict(trainext=(SEED, COUNT), trainext2=(2026113007, 384))


def cohort(name='trainext'):
    seed, count = COHORTS[name]; rows = []
    for i in range(count):
        B.SEEDS[name] = seed
        d, f = B.random_definition(name, i)
        rows.append(dict(case=f'{name}{i:03d}', family=f, definition=d))
    B.SEEDS.pop(name)
    return rows
