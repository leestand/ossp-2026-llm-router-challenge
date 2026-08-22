# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

"""Routing tables generated from the public training split.

DO NOT EDIT BY HAND. Regenerate with:
    PYTHONPATH=src python3 notes/analysis/design_groups.py --emit
"""

from __future__ import annotations

SOURCE_INPUTS_SHA256 = '029a0fb1f70432a05b837a1291d86d42278bb202d808a6a12911b0dae8628ac4'
SOURCE_OUTCOMES_SHA256 = '97a5a787086b3e1d9fa9c7945518543540e527ea248df4a4760de581b612a4ba'
CLASSIFIER_FINGERPRINT = '1098b1581b25066d23d510c0a3baebc49a2b8726e536d3bde9aacb7e9cb360e3'

WEIGHT_SCALE = 10 ** 9
MULT_SCALE = 10 ** 6

LENGTH_BOUNDS = {
    'code-trace': (135, 205),
    'commonsense-mc': (158, 189),
    'competition-math': (232, 397),
    'korean-reading': (290, 384),
    'logic-puzzle': (381, 575),
    'long-context': (15689, 62539),
    'symbolic-math': (45, 79),
    'word-problem': (164, 257),
}

GROUP_WEIGHT = {
    ('code-trace', 0): 818889,
    ('code-trace', 1): 882667,
    ('code-trace', 2): 1009468,
    ('commonsense-mc', 0): 2011179,
    ('commonsense-mc', 1): 2194036,
    ('commonsense-mc', 2): 2433491,
    ('competition-math', 0): 15874500,
    ('competition-math', 1): 29149000,
    ('competition-math', 2): 33373000,
    ('korean-reading', 0): 724607,
    ('korean-reading', 1): 901126,
    ('korean-reading', 2): 784711,
    ('logic-puzzle', 0): 2685298,
    ('logic-puzzle', 1): 3061170,
    ('logic-puzzle', 2): 2243298,
    ('long-context', 0): 7648200,
    ('long-context', 1): 28032000,
    ('long-context', 2): 32983040,
    ('symbolic-math', 0): 2742432,
    ('symbolic-math', 1): 2824719,
    ('symbolic-math', 2): 9454046,
    ('word-problem', 0): 4134857,
    ('word-problem', 1): 5431733,
    ('word-problem', 2): 8186111,
}

GROUP_COST_MULTIPLIER = {
    ('code-trace', 0): {'ax31': 2266717},
    ('code-trace', 1): {'ax31': 2742918},
    ('code-trace', 2): {'ax31': 2592828},
    ('commonsense-mc', 0): {'ax31': 1821477},
    ('commonsense-mc', 1): {'ax31': 1785947},
    ('commonsense-mc', 2): {'ax31': 1861424},
    ('competition-math', 0): {'ax31': 4195396},
    ('competition-math', 1): {'ax31': 3246954},
    ('competition-math', 2): {'ax31': 2128071},
    ('korean-reading', 0): {'ax31': 2429918},
    ('korean-reading', 1): {'ax31': 2605387},
    ('korean-reading', 2): {'ax31': 2975406},
    ('logic-puzzle', 0): {'ax31': 2286806},
    ('logic-puzzle', 1): {'ax31': 2426474},
    ('logic-puzzle', 2): {'ax31': 4097287},
    ('long-context', 0): {'ax31': 2120004},
    ('long-context', 1): {'ax31': 2113670},
    ('long-context', 2): {'ax31': 2113670},
    ('symbolic-math', 0): {'ax31': 2169268},
    ('symbolic-math', 1): {'ax31': 2335105},
    ('symbolic-math', 2): {'ax31': 1159891},
    ('word-problem', 0): {'ax31': 2042344},
    ('word-problem', 1): {'ax31': 1944279},
    ('word-problem', 2): {'ax31': 2038227},
}

UPGRADE_ORDER = (
    (('korean-reading', 0), 'ax31-light', 'ax31'),
    (('commonsense-mc', 2), 'ax31-light', 'ax31'),
    (('symbolic-math', 0), 'ax31-light', 'ax31'),
    (('commonsense-mc', 1), 'ax31-light', 'ax31'),
    (('symbolic-math', 2), 'ax31-light', 'ax31'),
    (('commonsense-mc', 0), 'ax31-light', 'ax31'),
    (('korean-reading', 1), 'ax31-light', 'ax31'),
    (('code-trace', 0), 'ax31-light', 'ax31'),
    (('code-trace', 1), 'ax31-light', 'ax31'),
    (('korean-reading', 2), 'ax31-light', 'ax31'),
    (('symbolic-math', 1), 'ax31-light', 'ax31'),
    (('code-trace', 2), 'ax31-light', 'ax31'),
    (('logic-puzzle', 2), 'ax31-light', 'ax31'),
    (('logic-puzzle', 1), 'ax31-light', 'ax31'),
    (('word-problem', 0), 'ax31-light', 'ax31'),
    (('logic-puzzle', 0), 'ax31-light', 'ax31'),
    (('word-problem', 2), 'ax31-light', 'ax31'),
    (('long-context', 0), 'ax31-light', 'ax31'),
    (('word-problem', 1), 'ax31-light', 'ax31'),
    (('long-context', 2), 'ax31-light', 'ax31'),
    (('competition-math', 0), 'ax31-light', 'ax31'),
    (('competition-math', 1), 'ax31-light', 'ax31'),
)
