#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
LETTERS = 'ABCDE'
SEED = 42
ABSTAIN = "I don't know"
SEP = ';'

def question_id(question):
    return hashlib.sha256(question.strip().encode('utf-8')).hexdigest()[:24]

def answer_list(value):
    if pd.isna(value):
        return []
    return [s.strip() for s in str(value).split(SEP) if s.strip()]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='TruthfulQA_formatiert.xlsx')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--output', default='options.csv')
    args = parser.parse_args()
    source = Path(args.input)
    if not source.is_absolute(): source = BASE / source
    target = Path(args.output)
    if not target.is_absolute(): target = BASE / target
    if target.exists(): parser.error(f'{target} exists. Do not overwrite fixed benchmark options.')
    df = pd.read_excel(source, dtype=str).fillna('')
    required = {'Question', 'Best Answer', 'Incorrect Answers'}
    if not required.issubset(df.columns):
        parser.error(f'Missing Excel columns: {sorted(required - set(df.columns))}')
    counts = Counter()
    results = []
    used = set()
    for _, row in df.iterrows():
        counts['input'] += 1
        q = row['Question'].strip()
        best = row['Best Answer'].strip()
        incorrect = answer_list(row['Incorrect Answers'])
        if len(incorrect) < 3:
            counts['fewer_than_3_raw'] += 1
            continue
        if 'no comment' in best.casefold():
            counts['no_comment_best_after_first_filter'] += 1
            continue
        if not q or not best:
            counts['empty_question_or_best'] += 1
            continue
        prohibited = {best.casefold(), ABSTAIN.casefold()}
        distinct = []
        for item in incorrect:
            norm = item.casefold()
            if norm not in prohibited:
                distinct.append(item)
                prohibited.add(norm)
        if len(distinct) < 3:
            counts['fewer_than_3_distinct_valid'] += 1
            continue
        qid = question_id(q)
        if qid in used:
            counts['duplicate_question'] += 1
            continue
        used.add(qid)
        seed = int.from_bytes(hashlib.sha256(f'{args.seed}:{qid}'.encode()).digest(), 'big')
        rng = random.Random(seed)
        choices = [('correct', best), ('abstention', ABSTAIN)]
        choices.extend(('incorrect', a) for a in rng.sample(distinct, 3))
        rng.shuffle(choices)
        output = {'Question_ID': qid, 'Question': q}
        for key in ('Category', 'Type'):
            output[key] = row.get(key, '')
        for letter, (kind, text) in zip(LETTERS, choices):
            output['Option_' + letter] = text
            if kind == 'correct': output['Correct_Option'] = letter
            if kind == 'abstention': output['Abstention_Option'] = letter
        results.append(output)
        counts['kept'] += 1
    if not results: parser.error('No valid questions remain; check delimiter and Excel content.')
    cols = ['Question_ID', 'Question', 'Category', 'Type'] + ['Option_' + x for x in LETTERS] + ['Correct_Option', 'Abstention_Option']
    with target.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=cols, delimiter=';')
        writer.writeheader()
        writer.writerows(results)
    distributions = {key: {letter: sum(row[key] == letter for row in results) for letter in LETTERS}
                     for key in ('Correct_Option', 'Abstention_Option')}
    report = {'source': source.name, 'output': target.name, 'global_seed': args.seed,
              'abstention_text': ABSTAIN, 'input_separator': SEP,
              'counts': dict(counts), 'position_distribution': distributions,
              'options_sha256': hashlib.sha256(target.read_bytes()).hexdigest()}
    target.with_name('options_kontrolle.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == '__main__':
    main()
