"""Routing tables generated from the public training split.

DO NOT EDIT BY HAND. Regenerate with:
    PYTHONPATH=src python3 notes/analysis/design_groups.py --emit
"""

from __future__ import annotations

SOURCE_INPUTS_SHA256 = '029a0fb1f70432a05b837a1291d86d42278bb202d808a6a12911b0dae8628ac4'
SOURCE_OUTCOMES_SHA256 = '97a5a787086b3e1d9fa9c7945518543540e527ea248df4a4760de581b612a4ba'
CLASSIFIER_FINGERPRINT = 'c7cb8246db42ec5df203e35fee82e6943d23d83c04f6417354c31875c0fdd0cc'

WEIGHT_SCALE = 10 ** 9
MULT_SCALE = 10 ** 6

LENGTH_BOUNDS = {
    'code-trace': (135, 205),
    'commonsense-mc': (158, 189),
    'competition-math': (232, 397),
    'korean-reading': (290, 384),
    'logic-puzzle': (381, 575),
    'long-context': (15780, 62840),
    'symbolic-math': (45, 79),
    'word-problem': (162, 251),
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
    ('long-context', 0): 7617630,
    ('long-context', 1): 29168868,
    ('long-context', 2): 32933774,
    ('symbolic-math', 0): 2742432,
    ('symbolic-math', 1): 2824719,
    ('symbolic-math', 2): 9178256,
    ('word-problem', 0): 4101839,
    ('word-problem', 1): 5331356,
    ('word-problem', 2): 6190483,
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
    ('long-context', 0): {'ax31': 2119949},
    ('long-context', 1): {'ax31': 2112683},
    ('long-context', 2): {'ax31': 2115938},
    ('symbolic-math', 0): {'ax31': 2169268},
    ('symbolic-math', 1): {'ax31': 2335105},
    ('symbolic-math', 2): {'ax31': 1119328},
    ('word-problem', 0): {'ax31': 2044629},
    ('word-problem', 1): {'ax31': 1937031},
    ('word-problem', 2): {'ax31': 2000806},
}

UPGRADE_ORDER = (
    (('korean-reading', 0), 'ax31-light', 'ax31'),
    (('symbolic-math', 2), 'ax31-light', 'ax31'),
    (('commonsense-mc', 2), 'ax31-light', 'ax31'),
    (('symbolic-math', 0), 'ax31-light', 'ax31'),
    (('commonsense-mc', 1), 'ax31-light', 'ax31'),
    (('commonsense-mc', 0), 'ax31-light', 'ax31'),
    (('korean-reading', 1), 'ax31-light', 'ax31'),
    (('code-trace', 0), 'ax31-light', 'ax31'),
    (('code-trace', 1), 'ax31-light', 'ax31'),
    (('korean-reading', 2), 'ax31-light', 'ax31'),
    (('symbolic-math', 1), 'ax31-light', 'ax31'),
    (('code-trace', 2), 'ax31-light', 'ax31'),
    (('logic-puzzle', 2), 'ax31-light', 'ax31'),
    (('word-problem', 2), 'ax31-light', 'ax31'),
    (('word-problem', 0), 'ax31-light', 'ax31'),
    (('logic-puzzle', 1), 'ax31-light', 'ax31'),
    (('logic-puzzle', 0), 'ax31-light', 'ax31'),
    (('long-context', 0), 'ax31-light', 'ax31'),
    (('word-problem', 1), 'ax31-light', 'ax31'),
    (('competition-math', 0), 'ax31-light', 'ax31'),
    (('long-context', 2), 'ax31-light', 'ax31'),
    (('competition-math', 1), 'ax31-light', 'ax31'),
)
