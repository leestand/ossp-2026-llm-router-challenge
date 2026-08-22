# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

"""heuristic.py에 넣을 그룹 배낭 상수를 train에서 생성해 Python 리터럴로 출력한다.

부동소수점은 플랫폼별 최하위 비트 차이로 승격 판정을 뒤집을 수 있으므로
모든 값을 정수로 스케일한다 (가중치 x1e9, 비용배수 x1e6).

사용법:
    PYTHONPATH=src python3 notes/analysis/emit_constants.py
"""

from __future__ import annotations

from decimal import Decimal, localcontext

from design_groups import (
    THINK,
    bucket_bounds,
    calibrate,
    candidates,
    load,
)

WEIGHT_SCALE = Decimal(10) ** 9
MULT_SCALE = Decimal(10) ** 6
THINK_TYPES = {"commonsense-mc"}


def main() -> int:
    rows, _policy = load("train")
    bounds = bucket_bounds(rows)
    # think 배수는 p75(보수적), ax31 배수는 평균.
    table = calibrate(rows, bounds, conservative=(THINK,))
    order = candidates(table, think_types=THINK_TYPES)

    with localcontext() as context:
        context.prec = 80
        print("_LENGTH_BOUNDS = {")
        for main_type in sorted(bounds):
            low, high = bounds[main_type]
            print(f"    {main_type!r}: ({low}, {high}),")
        print("}")
        print()

        print("_GROUP_WEIGHT = {")
        for key in sorted(table):
            weight = int((table[key]["light_cost"] * WEIGHT_SCALE).to_integral_value())
            print(f"    ({key[0]!r}, {key[1]}): {weight},")
        print("}")
        print()

        print("_GROUP_COST_MULTIPLIER = {")
        for key in sorted(table):
            entry = table[key]
            parts = [
                f"{'ax31'!r}: "
                f"{int((entry['mult']['ax31'] * MULT_SCALE).to_integral_value())}"
            ]
            if key[0] in THINK_TYPES:
                parts.append(
                    f"{THINK!r}: "
                    f"{int((entry['mult'][THINK] * MULT_SCALE).to_integral_value())}"
                )
            print(f"    ({key[0]!r}, {key[1]}): {{{', '.join(parts)}}},")
        print("}")
        print()

        print("_UPGRADE_ORDER = (")
        for _efficiency, key, model_id in order:
            print(f"    (({key[0]!r}, {key[1]}), {model_id!r}),")
        print(")")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
