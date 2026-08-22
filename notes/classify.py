# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

import re

REL_VERBS = r'(?:likes|sees|eats|chases|visits|needs)'
ATTR_ADJ = r'(?:big|cold|round|red|blue|green|kind|nice|quiet|smart|rough|white|furry|young)'

def hangul_ratio(p):
    h = sum(1 for c in p if '가' <= c <= '힣')
    return h / max(1, len(p))

BAB_PATS = [r'Is \w+ in the \w+\?', r'Where is (?:the )?\w+\?', r'What is \w+ carrying\?',
    r'How many objects is \w+ carrying\?', r'Where was (?:the )?\w+ before (?:the )?\w+\?',
    r'Who gave the \w+(?: to \w+)?\?', r'What did \w+ give to \w+\?',
    r'What is (?:north|south|east|west) of the \w+\?', r'Who received the \w+\?',
    r'Who did \w+ give the \w+ to\?', r'Where is \w+ now\?']

def is_babilong_q(tail):
    return any(re.search(x, tail) for x in BAB_PATS)

SYMBOLIC = [r'\*\*', r'\bwrt\b', r'\bSimplify\b', r'^Calculate\b', r'^Round\b', r'^Sort\b', r'\bin base\b',
    r'derivative', r'^Which is', r'^Let [a-z]\(', r'^Solve\b', r'\bprob of\b', r'\bprob of picking\b',
    r'common (?:factor|multiple|denominator)', r'^Suppose -?\d*[a-z]', r'^Let [a-z] (?:be|=)', r'^Put ',
    r'^Is -?\d', r'^Does \d', r'^List the', r'^Convert', r'^Work out', r'^Add ', r'^Multiply ', r'^Divide ',
    r'^Subtract ', r'^Total of', r'^Sum of', r'^Product of', r'^Evaluate', r'^Express', r'^Rearrange',
    r'^Collect', r'^Factoriz', r'^What comes next', r'^Expand\b', r'rounded to', r'^In base',
    r'(?:picked|chosen) without replacement', r'nearest to', r'^-?\d+(?:\.\d+)?\s*[-+*/]', r'^\(+-?\d',
    r'^What is (?:the )?(?:-?\d|prob|value of)', r'\b(?:units|tens|hundreds|thousands|millions|ten thousands|hundred thousands|ten millions|hundred millions|billions) digit\b',
    r'\bproduct of -?\d', r'\bdifference between -?\d', r'\bprime factors\b', r"k'th term", r'-?\d+(?:\.\d+)? times -?\d',
    r'\bsmallest value\b', r'\bbiggest value\b', r'\blargest value\b', r'divided by -?\d+\s*$', r'^\S+ divided by \S+$']

def classify_main(p):
    t = p.strip()
    tail = t[-300:]
    if 'def f(' in t and 'assert' in t:
        return '코드 실행 예측'
    if hangul_ratio(t) > 0.15:
        return '한글 지문 독해'
    if len(t) > 3000 and is_babilong_q(tail):
        return '긴 문맥 위치추적'
    if t.startswith('Question:') and '\nA.' in t and '\nB.' in t:
        return '상식 객관식(A/B)'
    if re.search(r'\nQuestion: ', t) and (re.search(rf'\b(?:is|are) (?:not )?{ATTR_ADJ}\b', t) or re.search(rf'\b{REL_VERBS}\b', t)):
        return '속성 논리퍼즐'
    for x in SYMBOLIC:
        if re.search(x, t):
            return '산술·대수 연산'
    return '응용 수학 문장제'

# ---------- sub types ----------
def sub_arith(t):
    if re.search(r'derivative', t): return '미분'
    if re.search(r'^Round\b|rounded to', t): return '반올림'
    if re.search(r'\b(?:units|tens|hundreds|thousands|millions|ten thousands|hundred thousands|ten millions|hundred millions|billions) digit\b', t): return '자릿수 찾기'
    if re.search(r'\bin base\b|^In base|\bto base\b', t): return '진법변환'
    if re.search(r'prob of|without replacement', t): return '확률(문자뽑기)'
    if re.search(r'common (?:factor|multiple)', t): return '최대공약수/최소공배수'
    if re.search(r'\bprime factors\b|^Factoriz|factor of', t): return '인수분해/소인수'
    if re.search(r'^Sort\b|smallest value|biggest value|largest value|^Which is (?:smaller|bigger|greater)|closer to', t): return '정렬/대소비교'
    if re.search(r'^Solve\b', t): return '방정식 풀이'
    if re.search(r'^Simplify|^Expand|^Collect|^Rearrange|^Express', t): return '식 간단히/전개'
    if re.search(r'divisor|divided by|remainder|multiple of|prime number|composite', t): return '나눗셈/나머지/배수/소수판별'
    if re.search(r"k'th term|comes next", t): return '수열'
    if re.search(r'minutes (?:before|after)|hours (?:before|after)', t): return '시간 계산'
    if re.search(r'\b(?:millimeters|centimeters|meters|kilometers|grams|kilograms|milligrams|litres|millilitres|tonnes|ounces|pounds|seconds|minutes|hours|days|weeks|months|years)\b.*\bin\b|^Convert', t): return '단위 변환'
    return '순수 사칙연산/함수대입'

def sub_code(t):
    body = t
    if re.search(r'\.(?:lower|upper|strip|replace|split|join|startswith|endswith|title|capitalize|swapcase|find|index|count|isalpha|isdigit|isnumeric)\(|char|string|text', body): s = '문자열 처리'
    else: s = None
    if re.search(r'\.(?:append|pop|insert|remove|extend|sort|reverse)\(|\[\]|list\(|array', body): s = s or '리스트/배열 조작'
    if re.search(r'\{\}|dict\(|\.keys\(|\.values\(|\.items\(|\.get\(', body): s = s or '딕셔너리 조작'
    return s or '기타 로직'

def sub_bab(tail):
    if re.search(r'Is \w+ in the \w+\?', tail): return '방 안에 있는지 여부(Yes/No)'
    if re.search(r'Where is (?:the )\w+\?', tail): return '물건의 현재 위치'
    if re.search(r'Where is \w+\?', tail): return '인물의 현재 위치'
    if re.search(r'Where was', tail): return '물건의 이전 위치'
    if re.search(r'How many objects', tail): return '들고 있는 물건 개수'
    if re.search(r'carrying\?', tail): return '들고 있는 물건'
    if re.search(r'Who gave|What did \w+ give|Who received|give the', tail): return '물건 수수(授受) 관계'
    if re.search(r'north|south|east|west', tail): return '(공간관계)'
    return '(기타)'

def sub_attr(t):
    return '속성+관계 혼합형' if re.search(rf'\b{REL_VERBS}\b', t) else '순수 속성형'

def sub_gsm(t):
    if re.search(r'\$|dollar|cent|price|cost|pay|paid|buy|bought|sell|sold|earn|money|spent|spend|profit|discount', t, re.I): return '금전/쇼핑'
    if re.search(r'minutes|hours|days|weeks|months|years|o\'clock|a\.m\.|p\.m\.|am\b|pm\b', t, re.I): return '시간/기간'
    if re.search(r'miles|km|kilometers|mph|speed|travel|distance', t, re.I): return '속도/거리/이동'
    if re.search(r'twice|three times|ratio|percent|%|half of|third of|quarter of', t, re.I): return '비율/배수'
    if re.search(r'years old|age', t, re.I): return '나이'
    if re.search(r'inches|feet|pounds|ounces|liters|gallons|kg|grams|meters|cm\b', t, re.I): return '길이/무게/부피'
    return '수량 세기(일반)'

def sub_korean(t):
    pairs = [('지리', r'국가|도시|지역|산맥|강|섬|대륙|수도|인구|영토|반도'),
        ('전쟁/군사사', r'전쟁|군대|전투|군사|병력|장군|함대|폭격|점령'),
        ('IT/기술', r'컴퓨터|소프트웨어|인터넷|기술|디지털|데이터|스마트|전자|기계|엔진|장치'),
        ('동식물/자연', r'동물|식물|조류|곤충|서식|멸종|생태|자연|기후|화산|지진'),
        ('역사/문명', r'세기|왕조|제국|문명|고대|중세|역사|유적'),
        ('음식/문화', r'음식|요리|축제|문화|전통|의상'),
        ('건강/의학', r'질병|증상|치료|의사|병원|건강|약물|바이러스'),
        ('경제/산업', r'경제|산업|무역|시장|기업|생산|수출')]
    for name, pat in pairs:
        if re.search(pat, t): return name
    return '기타 일반상식'

def sub_ab(t):
    pairs = [('지리/국가', r'country|city|Korea|America|China|Japan|France|capital|population'),
        ('건강/의학 속설', r'health|doctor|disease|body|brain|vitamin|cold|cancer|medic|surgery|heart'),
        ('미신/초자연', r'luck|ghost|spirit|curse|astrolog|supersti|magic|fortune'),
        ('역사', r'history|war|ancient|century|king|emperor'),
        ('언어/어원', r'word|language|meaning|origin of the word|etymolog'),
        ('법률', r'legal|illegal|law|court|police')]
    for name, pat in pairs:
        if re.search(pat, t, re.I): return name
    return '기타 상식/통념'

def classify(p):
    mt = classify_main(p)
    t = p.strip()
    if mt == '산술·대수 연산': return mt, sub_arith(t)
    if mt == '코드 실행 예측': return mt, sub_code(t)
    if mt == '긴 문맥 위치추적': return mt, sub_bab(t[-300:])
    if mt == '속성 논리퍼즐': return mt, sub_attr(t)
    if mt == '응용 수학 문장제': return mt, sub_gsm(t)
    if mt == '한글 지문 독해': return mt, sub_korean(t)
    if mt == '상식 객관식(A/B)': return mt, sub_ab(t)
    return mt, ''