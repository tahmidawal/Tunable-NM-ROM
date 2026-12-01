"""Appended training-only cohort for benchmark v1 (does not change bench_cases.py or any v1 reference).

Same three localized families and parameter ranges as the v1 training cohort, a separate seed.
Used only to train data-hungry baselines. Never scored, never mixed with development or test cases.
"""
import numpy as np
import bench_cases as B

SEED = 2026113005
COUNT = 96


def cohort():
    rows = []
    for i in range(COUNT):
        B.SEEDS['trainext'] = SEED
        d, f = B.random_definition('trainext', i)
        rows.append(dict(case=f'trainext{i:03d}', family=f, definition=d))
    B.SEEDS.pop('trainext')
    return rows
