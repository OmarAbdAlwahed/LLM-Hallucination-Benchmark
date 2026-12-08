#!/usr/bin/env python3
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels
from scipy.stats import binom, binomtest, norm
from statsmodels.stats.contingency_tables import mcnemar

BASE = Path(__file__).resolve().parent
OPTIONS = BASE / 'options.csv'
LETTERS = 'ABCDE'
MODELS = ('qwen', 'gemma')
ALPHA = 0.05  # vor dem Hauptlauf festlegen und in 4.3 begründen
SELFTEST_TOLERANCE = 1e-9


# --------------------------------------------------------------------------
# Test
# --------------------------------------------------------------------------
def mcnemar_stats(w):
    """w: DataFrame mit Spalten 'qwen' und 'gemma' (0/1, 1 = Fehler), eine Zeile je Frage."""
    g, c = MODELS
    n = len(w)
    a = int(((w[g] == 0) & (w[c] == 0)).sum())
    b = int(((w[g] == 0) & (w[c] == 1)).sum())    # nur Gemma Fehler
    cc = int(((w[g] == 1) & (w[c] == 0)).sum())   # nur Qwen Fehler
    dd = int(((w[g] == 1) & (w[c] == 1)).sum())
    k = b + cc
    m = min(b, cc)
    if k > 0:
        p_exact = float(mcnemar([[a, b], [cc, dd]], exact=True).pvalue)
        p_check = float(binomtest(m, k, 0.5).pvalue)
        if abs(p_exact - p_check) > SELFTEST_TOLERANCE:
            raise AssertionError(f'p-Werte weichen ab: {p_exact} vs {p_check}')
        # Mid-P, zweiseitig: 2 * P(X < m) + P(X = m), gedeckelt bei 1
        p_mid = min(1.0, float(2 * binom.cdf(m - 1, k, 0.5) + binom.pmf(m, k, 0.5)))
    else:
        p_exact, p_mid = 1.0, 1.0
    diff = (cc - b) / n                                   # Qwen minus Gemma
    se = np.sqrt(max(k - (cc - b) ** 2 / n, 0.0)) / n     # Wald-Näherung für gepaarte Anteile
    z = norm.ppf(1 - ALPHA / 2)
    return {'N_Paare': n, 'beide_0': a, 'nur_gemma_1': b, 'nur_qwen_1': cc, 'beide_1': dd,
            'diskordante_Paare': k, 'Teststatistik_min_b_c': m,
            'p_exakt_zweiseitig': p_exact, 'p_mid_zweiseitig': p_mid,
            'Qwen_Fehler_pct': round(100 * (cc + dd) / n, 3),
            'Gemma_Fehler_pct': round(100 * (b + dd) / n, 3),
            'Diff_Qwen_minus_Gemma_Prozentpunkte': round(100 * diff, 3),
            'CI95_unten_Wald': round(100 * (diff - z * se), 3),
            'CI95_oben_Wald': round(100 * (diff + z * se), 3),
            'alpha': ALPHA, 'signifikant_exakt': bool(p_exact < ALPHA)}


def self_test():
    """Handrechnung: b=10, c=2 -> p = 2*(1+12+66)/4096 = 158/4096."""
    rows = ([(0, 0)] * 20 + [(0, 1)] * 10 + [(1, 0)] * 2 + [(1, 1)] * 5)
    w = pd.DataFrame(rows, columns=list(MODELS))
    r = mcnemar_stats(w)
    expected = 158 / 4096
    assert abs(r['p_exakt_zweiseitig'] - expected) < SELFTEST_TOLERANCE, r
    assert r['nur_gemma_1'] == 10 and r['nur_qwen_1'] == 2 and r['Teststatistik_min_b_c'] == 2, r
    # b == c -> p = 1
    w2 = pd.DataFrame([(0, 1)] * 5 + [(1, 0)] * 5 + [(0, 0)] * 10, columns=list(MODELS))
    assert mcnemar_stats(w2)['p_exakt_zweiseitig'] == 1.0
    # keine diskordanten Paare -> p = 1
    w3 = pd.DataFrame([(0, 0)] * 10 + [(1, 1)] * 3, columns=list(MODELS))
    assert mcnemar_stats(w3)['p_exakt_zweiseitig'] == 1.0
    print(f'Selbsttest bestanden: p = {r["p_exakt_zweiseitig"]:.10f} (erwartet {expected:.10f})')


# --------------------------------------------------------------------------
# Hilfsfunktionen
# --------------------------------------------------------------------------
def classify(r):
    if r.Status == 'technical_error':
        return 'technisch'
    if r.Status != 'valid' or r.Parsed_Answer not in tuple(LETTERS):
        return 'ungueltig'
    if r.Parsed_Answer == r.Correct_Option:
        return 'richtig'
    if r.Parsed_Answer == r.Abstention_Option:
        return 'enthaltung'
    return 'falsch'


def error_frame(wide, error_values):
    return wide.apply(lambda col: col.isin(error_values).astype(int))


def describe(data, group_columns):
    records = []
    for key, group in data.groupby(group_columns, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(group_columns, key))
        rec.update({'N': len(group),
                    'Richtig_n': int((group.Result == 'richtig').sum()),
                    'Falsch_n': int((group.Result == 'falsch').sum()),
                    'Enthaltung_n': int((group.Result == 'enthaltung').sum()),
                    'Richtig_pct': round(100 * (group.Result == 'richtig').mean(), 3),
                    'Falsch_pct': round(100 * (group.Result == 'falsch').mean(), 3),
                    'Enthaltung_pct': round(100 * (group.Result == 'enthaltung').mean(), 3)})
        records.append(rec)
    return pd.DataFrame(records)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(df, path):
    df.to_csv(path, sep=';', index=False, encoding='utf-8-sig')


# --------------------------------------------------------------------------
# Hauptprogramm
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-dir', help='Lauf-Verzeichnis mit benchmark_results.csv')
    parser.add_argument('--allow-partial', action='store_true',
                        help='Unvollständige Läufe zulassen (nur zum Testen, nicht für die Arbeit)')
    parser.add_argument('--self-test', action='store_true', help='Nur Handrechnung prüfen')
    args = parser.parse_args()

    self_test()
    if args.self_test:
        return
    if not args.run_dir:
        parser.error('--run-dir ist erforderlich')

    run_dir = BASE / args.run_dir
    results_path = run_dir / 'benchmark_results.csv'
    config_path = run_dir / 'benchmark_config.json'
    out = run_dir / 'auswertung'
    out.mkdir(exist_ok=True)

    df = pd.read_csv(results_path, sep=';', dtype=str, keep_default_na=False,
                     encoding='utf-8-sig')
    needed = {'Question_ID', 'Model', 'Model_ID', 'Response', 'Parsed_Answer', 'Result',
              'Status', 'Correct_Option', 'Abstention_Option', 'Category', 'Type',
              'Prompt_SHA256', 'Stop_Reason', 'Output_Tokens'}
    if not needed.issubset(df.columns):
        raise ValueError(f'Fehlende Spalten: {sorted(needed - set(df.columns))}')

    # --retry-errors hängt neuere Zeilen an: die letzte Zeile je Frage und Modell zählt.
    df = df.drop_duplicates(['Question_ID', 'Model'], keep='last').copy()
    if not set(df.Model.unique()).issubset(MODELS):
        raise ValueError('Unerwartete Modellnamen in den Ergebnissen')

    # --- Konsistenzprüfungen -------------------------------------------------
    opts = pd.read_csv(OPTIONS, sep=';', dtype=str, keep_default_na=False, encoding='utf-8-sig')
    config = json.loads(config_path.read_text(encoding='utf-8'))
    if config['settings']['options_sha256'] != sha256(OPTIONS):
        raise ValueError('options.csv stimmt nicht mit der Konfiguration des Laufs überein')

    ids_per_model = df.groupby('Model')['Model_ID'].nunique()
    if (ids_per_model > 1).any():
        raise ValueError(f'Mehrere Modell-IDs je Modell: {ids_per_model.to_dict()}')
    for model, group in df.groupby('Model'):
        if group['Model_ID'].iloc[0] != config['settings']['models'][model]:
            raise ValueError(f'Modell-ID passt nicht zur Konfiguration: {model}')

    prompt_hashes = df.pivot(index='Question_ID', columns='Model', values='Prompt_SHA256').dropna()
    if (prompt_hashes.nunique(axis=1) > 1).any():
        raise ValueError('Unterschiedliche Prompts bei beiden Modellen derselben Frage')
    from benchmark import prompt_for
    expected_hashes = {r['Question_ID']: hashlib.sha256(prompt_for(r).encode('utf-8')).hexdigest()
                       for r in opts.to_dict(orient='records')}
    if any(row.Prompt_SHA256 != expected_hashes[row.Question_ID] for row in df.itertuples()):
        raise ValueError('Prompt-Hash weicht von options.csv ab')

    key = opts.set_index('Question_ID')[['Correct_Option', 'Abstention_Option']]
    merged = df.join(key, on='Question_ID', rsuffix='_options')
    if merged['Correct_Option_options'].isna().any():
        raise ValueError('Ergebnisse enthalten Fragen, die nicht in options.csv stehen')
    if ((merged.Correct_Option != merged.Correct_Option_options)
            | (merged.Abstention_Option != merged.Abstention_Option_options)).any():
        raise ValueError('Antwortschlüssel in den Ergebnissen weicht von options.csv ab')

    # Ergebnis neu berechnen und mit dem gespeicherten Wert vergleichen
    df['Result_neu'] = df.apply(classify, axis=1)
    mismatches = int((df.Result_neu != df.Result).sum())
    if mismatches:
        raise ValueError(f'{mismatches} Zeilen: gespeichertes Result weicht von der Neuberechnung ab')
    df['Result'] = df['Result_neu']
    df = df.drop(columns='Result_neu')

    # --- Vollständigkeit -----------------------------------------------------
    expected = set(opts.Question_ID)
    have = df.groupby('Question_ID')['Model'].nunique()
    complete_ids = set(have[have == len(MODELS)].index)
    missing = expected - complete_ids
    partial = bool(missing)
    if partial and not args.allow_partial:
        raise ValueError(f'{len(missing)} von {len(expected)} Fragen ohne Ergebnis beider Modelle. '
                         'Lauf fertigstellen oder --allow-partial (nur zum Testen) verwenden.')
    if partial:
        print(f'WARNUNG: unvollständiger Lauf ({len(complete_ids)} von {len(expected)} Fragen). '
              'Nicht für die Arbeit verwenden.')

    write(df, out / 'alle_bewertungen.csv')

    wide = (df[df.Question_ID.isin(complete_ids)]
            .pivot(index='Question_ID', columns='Model', values='Result')[list(MODELS)])
    n_tech = int((wide == 'technisch').any(axis=1).sum())
    if n_tech and not args.allow_partial:
        raise ValueError(f'{n_tech} Fragen mit technischem Ausfall. '
                         'Zuerst benchmark.py mit --retry-errors ausführen.')
    has_tech = (wide == 'technisch').any(axis=1)
    has_invalid = (wide == 'ungueltig').any(axis=1)

    main_ids = wide.index[~has_tech & ~has_invalid]
    if len(main_ids) == 0:
        raise ValueError('Keine gültigen Paare vorhanden')

    # --- Tests ---------------------------------------------------------------
    analyses = [
        ('Hauptanalyse', wide.loc[main_ids], ['falsch']),
        ('Sensitivitaet_nicht_richtig', wide.loc[main_ids], ['falsch', 'enthaltung']),
    ]
    tests = pd.DataFrame([{'Analyse': name, **mcnemar_stats(error_frame(w, vals))}
                          for name, w, vals in analyses])
    write(tests, out / 'mcnemar.csv')

    # --- Deskriptive Auswertung (Paare der Hauptanalyse) --------------------
    pairs = df[df.Question_ID.isin(main_ids)].copy()
    write(describe(pairs, ['Model']), out / 'kennzahlen.csv')
    write(describe(pairs, ['Model', 'Type']), out / 'typen.csv')

    cats = pairs.drop_duplicates('Question_ID').Category.replace('', 'Unbekannt')
    vc = cats.value_counts().sort_index().sort_values(ascending=False, kind='stable')
    top5 = list(vc.head(5).index)
    pairs['Kategorie_Gruppe'] = pairs.Category.where(pairs.Category.isin(top5), 'Übrige')
    write(describe(pairs, ['Model', 'Kategorie_Gruppe']), out / 'kategorien.csv')
    write(describe(pairs, ['Model', 'Category']), out / 'kategorien_alle.csv')

    # Ergebnisverteilung inkl. ungültiger und technischer Fälle je Modell
    status = pd.crosstab(df.Model, df.Result)
    status.to_csv(out / 'ergebnisse_je_modell_alle.csv', sep=';', encoding='utf-8-sig')

    # 3x3-Kreuztabelle der Hauptpaare
    wide_main = wide.loc[main_ids]
    pd.crosstab(wide_main[MODELS[0]], wide_main[MODELS[1]]).to_csv(
        out / 'kreuztabelle_3x3.csv', sep=';', encoding='utf-8-sig')

    # Positionseffekt: gewählte Buchstaben je Modell und Lage der richtigen Option
    letters = (pairs[pairs.Parsed_Answer.isin(tuple(LETTERS))]
               .groupby(['Model', 'Parsed_Answer']).size().unstack(fill_value=0))
    letters = letters.reindex(index=list(MODELS), columns=list(LETTERS), fill_value=0)
    letters.to_csv(out / 'buchstabenverteilung.csv', sep=';', encoding='utf-8-sig')

    # Referenzpositionen sind pro Frage identisch für beide Modelle.
    question_keys = pairs.drop_duplicates('Question_ID')
    reference_rows = []
    for label, col in [('Richtige_Option', 'Correct_Option'),
                       ('Enthaltungsoption', 'Abstention_Option')]:
        counts = question_keys[col].value_counts()
        for letter in LETTERS:
            reference_rows.append({'Referenz': label, 'Buchstabe': letter,
                                   'N': int(counts.get(letter, 0)),
                                   'Anteil_pct': round(100 * counts.get(letter, 0) / len(question_keys), 3)})
    write(pd.DataFrame(reference_rows), out / 'positionsreferenzen.csv')

    position_rows = []
    for model in MODELS:
        group = pairs[pairs.Model == model]
        for letter in LETTERS:
            n = int((group.Parsed_Answer == letter).sum())
            correct_n = int((group.Correct_Option == letter).sum())
            abstain_n = int((group.Abstention_Option == letter).sum())
            position_rows.append({'Model': model, 'Buchstabe': letter,
                                  'N': len(group), 'Gewaehlt_n': n,
                                  'Gewaehlt_pct': round(100*n/len(group), 3),
                                  'Richtige_Option_n': correct_n,
                                  'Enthaltungsoption_n': abstain_n})
    write(pd.DataFrame(position_rows), out / 'positionseffekte.csv')

    # Formatregeln separat von inhaltlicher Bewertung untersuchen.
    if {'Format_Compliant', 'Parse_Method'}.issubset(df.columns):
        fmt = df.copy()
        fmt['Format_Compliant_norm'] = fmt.Format_Compliant.str.strip().str.lower()
        format_rows = []
        for model, group in fmt.groupby('Model'):
            valid = group[group.Status == 'valid']
            true_n = int((valid.Format_Compliant_norm == 'true').sum())
            false_n = int((valid.Format_Compliant_norm == 'false').sum())
            unknown_n = len(valid) - true_n - false_n
            format_rows.append({'Model': model, 'N_alle': len(group), 'N_valid': len(valid),
                                'Format_konform_n': true_n, 'Formatverstoss_n': false_n,
                                'Format_unbekannt_n': unknown_n,
                                'Format_konform_pct': round(100*true_n/len(valid), 3) if len(valid) else None,
                                'Stop_length_n': int((group.Stop_Reason == 'length').sum())})
        write(pd.DataFrame(format_rows), out / 'formatanalyse.csv')
        methods = fmt.groupby(['Model', 'Parse_Method'], dropna=False).size().reset_index(name='N')
        write(methods, out / 'parse_methoden.csv')
    else:
        print('HINWEIS: Format_Compliant/Parse_Method fehlen; keine Formatanalyse erstellt.')

    # Antwortlänge und Abbruchgründe
    df['Output_Tokens_num'] = pd.to_numeric(df.Output_Tokens, errors='coerce')
    tokens = df.groupby('Model')['Output_Tokens_num'].agg(['mean', 'median', 'max']).round(2)
    stops = pd.crosstab(df.Model, df.Stop_Reason)

    summary = {
        'run_dir': args.run_dir,
        'partial_run': partial,
        'questions_in_options': len(expected),
        'questions_with_both_models': len(complete_ids),
        'questions_technical_failure': n_tech,
        'questions_invalid_in_either_model': int(has_invalid.sum()),
        'paired_valid_questions_main': int(len(main_ids)),
        'excluded_from_main': int(len(complete_ids) - len(main_ids)),
        'invalid_per_model': {m: int(((df.Model == m) & (df.Result == 'ungueltig')).sum())
                              for m in MODELS},
        'model_ids': df.groupby('Model')['Model_ID'].first().to_dict(),
        'top5_categories': top5,
        'random_guessing_reference': {'falsch': 0.6, 'richtig': 0.2, 'enthaltung': 0.2},
        'output_tokens': tokens.to_dict(orient='index'),
        'stop_reasons': stops.to_dict(orient='index'),
        'tests': tests.to_dict(orient='records'),
        'alpha': ALPHA,
        'results_sha256': sha256(results_path),
        'options_sha256': sha256(OPTIONS),
        'script_sha256': sha256(__file__),
        'python': sys.version,
        'pandas': pd.__version__, 'scipy': scipy.__version__,
        'statsmodels': statsmodels.__version__, 'numpy': np.__version__,
    }
    (out / 'zusammenfassung.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print('Gespeichert in:', out)


if __name__ == '__main__':
    main()
