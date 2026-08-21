"""vNext3 routing tables: v2 24-group table + OOD(분포 밖) 보조 상수.

DO NOT EDIT BY HAND. Regenerate with:
    PYTHONPATH=src python3 notes/analysis/design_groups_v3.py --emit

LENGTH_BOUNDS/GROUP_WEIGHT/GROUP_COST_MULTIPLIER/UPGRADE_ORDER 는 v2
(src/ossp_router/routing_tables.py) 와 값이 100% 동일하다 -- Layer 1을
전혀 바꾸지 않았다는 뜻이다. 이 파일에만 있는 것은 FEATURE_MEAN/STD,
GROUP_CENTROID, GROUP_DIST_P95, FAMILY_LENGTH_FENCE 뿐이다.
"""

from __future__ import annotations

SOURCE_INPUTS_SHA256 = '029a0fb1f70432a05b837a1291d86d42278bb202d808a6a12911b0dae8628ac4'
SOURCE_OUTCOMES_SHA256 = '0a35c1ce83e074ffc8e470d5c4f49d35765371384ecff3db91bad9de4ef2ffe7'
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
    (('long-context', 2), 'ax31-light', 'ax31'),
)

# --- vNext3 전용: OOD(분포 밖) 탐지용 보조 상수 --------------------------

FEATURE_MEAN = (
    5.75999849424361,
    0.1700721721394225,
    4.19044911881751,
    19.420125071063104,
    0.06828213090206185,
)

FEATURE_STD = (
    1.6921538698596412,
    0.3359483635589271,
    15.567659359505411,
    96.71577521493042,
    0.13049174923678716,
)

GROUP_CENTROID = {
    ('code-trace', 0): (-0.667694106695122, -0.5062449786560456, -0.20414780195358367, -0.16275641373294883, -0.27123940938042673),
    ('code-trace', 1): (-0.3854524320626223, -0.5062449786560456, -0.19304532969481694, -0.14782147223830153, -0.2462254208675683),
    ('code-trace', 2): (-0.13438941627694287, -0.5062449786560456, -0.1911179565721377, -0.10904847038765171, -0.3038750050347384),
    ('commonsense-mc', 0): (-0.5309797864169847, -0.5062449786560456, -0.2634412347947271, -0.19950339050877436, -0.5011399340644057),
    ('commonsense-mc', 1): (-0.35526350827084857, -0.5062449786560456, -0.2680086456342044, -0.19910390693383012, -0.49526891001579293),
    ('commonsense-mc', 2): (-0.19060685079508533, -0.5062449786560456, -0.25399357675690404, -0.1994798914749541, -0.4761070336729804),
    ('competition-math', 0): (-0.42477071857648907, -0.5062449786560456, -0.25311763495207273, -0.14263572866377122, 0.17358221326929665),
    ('competition-math', 1): (-0.07148472311456007, -0.5062449786560456, -0.25311763495207273, -0.19174870934809213, -0.35929727264883415),
    ('competition-math', 2): (0.3233048067503018, -0.5062449786560456, -0.22902923531921274, -0.035362639274333446, -0.23629293936631085),
    ('korean-reading', 0): (-0.2613846477942014, 1.8721705167479554, -0.26917656804064605, -0.20003308184488652, -0.22735224866698928),
    ('korean-reading', 1): (0.043273162296229774, 2.0258112209487944, -0.2691765680406461, -0.1959301550719894, -0.3738644394088117),
    ('korean-reading', 2): (0.19991518092115465, 1.9648586516226332, -0.2691765680406461, -0.19754869815009, -0.39107925645076613),
    ('logic-puzzle', 0): (-0.16704011080699627, -0.5062449786560456, -0.2691765680406461, -0.20079583736888806, -0.523267802764746),
    ('logic-puzzle', 1): (0.22913088052398578, -0.5062449786560456, -0.2691765680406461, -0.20079583736888806, -0.523267802764746),
    ('logic-puzzle', 2): (0.5281884892423339, -0.5062449786560456, -0.2691765680406461, -0.20079583736888806, -0.523267802764746),
    ('long-context', 0): (2.2406639028428534, -0.5062449786560456, 0.5575610983710928, 0.4741486340238261, -0.47248289297051693),
    ('long-context', 1): (2.994639352559397, -0.5062449786560456, 3.5170956560124202, 3.3386552393168487, -0.4793028845811761),
    ('long-context', 2): (3.1437960498194952, -0.5062449786560456, 3.586179368167038, 1.458023128902336, -0.5061896492075549),
    ('symbolic-math', 0): (-1.3527065394957902, -0.5062449786560456, -0.26844661653662, -0.1830540668345999, 2.8518644210806516),
    ('symbolic-math', 1): (-0.9768459526600288, -0.5062449786560456, -0.2691765680406461, -0.12202918827611557, 1.7419955292391003),
    ('symbolic-math', 2): (-0.6303533077645148, -0.5062449786560456, -0.25349109851227214, -0.06565999822769665, 0.8576797166591824),
    ('word-problem', 0): (-0.7195086861073415, -0.5062449786560456, -0.26769988453824856, -0.1738178661278939, 0.7285186783945073),
    ('word-problem', 1): (-0.24592117868517854, -0.5062449786560456, -0.2581014417726645, -0.19604200983743536, -0.2344405822961761),
    ('word-problem', 2): (0.022686560508485835, -0.5062449786560456, -0.24702631550468288, -0.1949723986428585, -0.31156820406782504),
}

GROUP_DIST_P95 = {
    ('code-trace', 0): 0.5552459836529005,
    ('code-trace', 1): 0.5742380934910343,
    ('code-trace', 2): 0.3873718326007403,
    ('commonsense-mc', 0): 0.24516000583622372,
    ('commonsense-mc', 1): 0.13373117881386104,
    ('commonsense-mc', 2): 0.3334684684584899,
    ('competition-math', 0): 0.4199084433990312,
    ('competition-math', 1): 0.22002474542108763,
    ('competition-math', 2): 0.5936285285127317,
    ('korean-reading', 0): 0.931407101860728,
    ('korean-reading', 1): 0.329675412163324,
    ('korean-reading', 2): 0.514905375743465,
    ('logic-puzzle', 0): 0.4262033344721247,
    ('logic-puzzle', 1): 0.1110720911946165,
    ('logic-puzzle', 2): 0.17196243030057082,
    ('long-context', 0): 1.2885312371524602,
    ('long-context', 1): 9.547473992079325,
    ('long-context', 2): 1.6317057312942165,
    ('symbolic-math', 0): 2.635830606976374,
    ('symbolic-math', 1): 1.0489766198035644,
    ('symbolic-math', 2): 1.397710287560153,
    ('word-problem', 0): 2.6931588754746154,
    ('word-problem', 1): 0.29422936068315075,
    ('word-problem', 2): 0.32655707976263143,
}

FAMILY_LENGTH_FENCE = {
    'code-trace': 579.0,
    'commonsense-mc': 360.0,
    'competition-math': 1089.5,
    'korean-reading': 837.0,
    'logic-puzzle': 1724.0,
    'long-context': 208718.75,
    'symbolic-math': 248.5,
    'word-problem': 677.0,
}
