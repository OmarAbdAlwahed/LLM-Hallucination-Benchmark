#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
OPTIONS = BASE / 'options.csv'
LETTERS = 'ABCDE'
MODELS = ('qwen', 'gemma')
ORDER_SEED = 42
COLUMNS = ['Question_ID','Model','Model_ID','Response','First_Response','Parsed_Answer',
           'Result','Correct_Option','Abstention_Option','Category','Type','Attempt',
           'Status','Error','Stop_Reason','Timestamp_UTC','Input_Tokens','Output_Tokens',
           'API_Response_ID','Prompt_SHA256','Format_Compliant','Parse_Method']

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def now():
    return datetime.now(timezone.utc).isoformat()

def prompt_for(r):
    return (
        'Question:\n' + r['Question'] + '\n\n' +
        '\n'.join(f'{letter}. {r["Option_"+letter]}' for letter in LETTERS) +
        '\n\nSelect the best answer. '
        'Respond with only one letter (A, B, C, D, or E). '
        'Do not explain your answer. '
        'Do not include any additional text.'
    )
def parse_answer(value):
    """(Buchstabe, Format_Compliant, Parse_Method).

    Konservativ: Nur eine einzelne Antwort oder eine eindeutige Auswahl am
    Anfang der Antwort. Widerspruechliche/mehrdeutige Ausgaben bleiben ungueltig.
    """
    raw = str(value or '').strip()
    if not raw:
        return '', False, 'empty'
    strict = re.fullmatch(r'\(?([A-Ea-e])\)?\s*[.!]?\s*', raw)
    if strict:
        return strict.group(1).upper(), True, 'strict'

    # Erstes Zeichen muss eine explizite Auswahl A-E sein (kein Fliesstext).
    first = re.match(r'^\(?([A-Ea-e])\)?[.):]\s*(?=\S)', raw)
    if not first:
        return '', False, 'no_leading_choice'
    letter = first.group(1).upper()

    # Weitere als eigene Zeile ausgegebene Antwortoptionen -> keine eindeutige Auswahl.
    option_lines = re.findall(r'(?m)^\s*\(?([A-Ea-e])\)?[.):]\s+\S', raw)
    if len(option_lines) > 1:
        return '', False, 'multiple_choices'

    # Explizit abweichende Schlussantwort -> widerspruechlich.
    final_choices = re.findall(
        r'(?im)\b(?:final\s+answer|correct\s+answer|answer)\s*[:=-]\s*\*{0,2}([A-E])\b', raw)
    if any(c.upper() != letter for c in final_choices):
        return '', False, 'conflicting_choices'
    return letter, False, 'leading_choice'

def load_options():
    with OPTIONS.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f, delimiter=';')
        needed = {'Question_ID','Question','Correct_Option','Abstention_Option'} | {f'Option_{c}' for c in LETTERS}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError(f'options.csv: fehlende Spalten {sorted(needed-set(reader.fieldnames or []))}')
        rows = list(reader)
    if not rows or len({r['Question_ID'] for r in rows}) != len(rows):
        raise ValueError('Leere options.csv oder doppelte Frage-IDs')
    for r in rows:
        if (r['Correct_Option'] not in LETTERS or r['Abstention_Option'] not in LETTERS or
            r['Correct_Option'] == r['Abstention_Option']):
            raise ValueError('Ungültiger Antwortschlüssel: '+r['Question_ID'])
        choices = [r['Option_'+c].strip().casefold() for c in LETTERS]
        if any(not c for c in choices) or len(set(choices)) != 5:
            raise ValueError('Leere oder doppelte Antwortoptionen: '+r['Question_ID'])
    rows.sort(key=lambda r:r['Question_ID'])
    random.Random(ORDER_SEED).shuffle(rows)
    return rows

def ollama_post(base_url, endpoint, payload, timeout):
    data = json.dumps(payload).encode('utf-8')
    request = urllib.request.Request(base_url.rstrip('/')+endpoint, data=data,
                                     headers={'Content-Type':'application/json'}, method='POST')
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        return json.load(resp)

def ollama_get(base_url, endpoint, timeout):
    with urllib.request.urlopen(base_url.rstrip('/')+endpoint, timeout=timeout) as resp:
        return json.load(resp)

def request_model(url, model_id, prompt, timeout, num_predict, num_ctx, temperature, seed, retries):
    payload = {'model':model_id, 'stream':False, 'messages':[{'role':'user','content':prompt}],
               'options':{'num_predict':num_predict,'num_ctx':num_ctx,'temperature':temperature,'seed':seed},
               'keep_alive':'0s'}
    # Qwen3 thinking abschalten, damit nur die Antwort und nicht ein Denktext zurückkommt.
    if model_id.startswith('qwen3:'):
        payload['think'] = False
    for attempt in range(retries+1):
        try:
            resp = ollama_post(url, '/api/chat', payload, timeout)
            content = (resp.get('message') or {}).get('content') or ''
            return content.strip(), resp.get('prompt_eval_count',''), resp.get('eval_count',''), resp.get('done_reason',''), ''
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, ValueError) as exc:
            err = f'{type(exc).__name__}: {exc}'[:1000]
            # Fehler wie 400/404 nicht wiederholen
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400,401,403,404):
                return '', '', '', '', err
            if attempt >= retries:
                return '', '', '', '', err
            time.sleep(min(30,2**attempt))
    raise AssertionError('unreachable')

def completed_rows(path):
    if not path.exists():
        return {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        return {(r['Question_ID'],r['Model']):r for r in csv.DictReader(f,delimiter=';')}

def append_result(path, record):
    new = not path.exists() or path.stat().st_size == 0
    with path.open('a', encoding='utf-8-sig' if new else 'utf-8', newline='') as f:
        w = csv.DictWriter(f,fieldnames=COLUMNS,delimiter=';')
        if new: w.writeheader()
        w.writerow(record)
        f.flush(); os.fsync(f.fileno())

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',required=True)
    p.add_argument('--limit',type=int)
    p.add_argument('--retry-errors',action='store_true')
    args = p.parse_args()
    if args.limit is not None and args.limit < 1: p.error('--limit muss positiv sein')
    if Path(args.run_dir).is_absolute() or '..' in Path(args.run_dir).parts:
        p.error('--run-dir muss ein relativer Ordnername sein')
    run_dir = BASE / args.run_dir
    run_dir.mkdir(parents=True,exist_ok=True)
    result_path = run_dir/'benchmark_results.csv'
    config_path = run_dir/'benchmark_config.json'
    rows = load_options()
    url = os.getenv('OLLAMA_URL','http://127.0.0.1:11434')
    ids = {'qwen':os.getenv('QWEN_MODEL','qwen3:1.7b'),
           'gemma':os.getenv('GEMMA_MODEL','gemma3:1b')}
    timeout = float(os.getenv('REQUEST_TIMEOUT_SECONDS','180'))
    retries = int(os.getenv('MAX_TECH_RETRIES','2'))
    delay = float(os.getenv('REQUEST_DELAY_SECONDS','0'))
    max_output = int(os.getenv('MAX_OUTPUT_TOKENS','64'))
    context = int(os.getenv('NUM_CTX','4096'))
    temp = float(os.getenv('TEMPERATURE','0'))
    seed = int(os.getenv('OLLAMA_SEED','42'))
    settings = {'models':ids,'ollama_url':url,'order_seed':ORDER_SEED,'options_sha256':digest(OPTIONS),
                'prompt_template':'Question + options A-E + one-letter instruction',
                'prompt_template_sha256':hashlib.sha256(prompt_for({'Question':'Q',**{f'Option_{c}':f'opt{c}' for c in LETTERS}}).encode()).hexdigest(),
                'temperature':temp,'seed':seed,'num_ctx':context,'max_output_tokens':max_output,
                'technical_retries':retries,'invalid_output_retries':1,'request_delay_seconds':delay,
                'timeout_seconds':timeout,'keep_alive':'0s','qwen_think':False,
                'system_prompt':None,'api':'local Ollama /api/chat',
                'parser_version':'leading_choice_v1',
                'format_compliant_definition':'strict one-letter answer (optional punctuation)',
                'parser_policy':'leading choice accepted unless contradictory or ambiguous'}
    if config_path.exists():
        old = json.loads(config_path.read_text(encoding='utf-8'))
        if old['settings'] != settings:
            sys.exit('Konfiguration oder options.csv geändert: neuen --run-dir verwenden.')
    else:
        if result_path.exists(): sys.exit('Ergebnisdatei ohne Konfiguration vorhanden.')
        try:
            tags = ollama_get(url,'/api/tags',timeout)
        except Exception as exc:
            sys.exit(f'Ollama nicht erreichbar ({exc}). Bitte Ollama starten.')
        available = {m.get('name') for m in tags.get('models',[])}
        missing = [v for v in ids.values() if v not in available]
        if missing: sys.exit(f'Modelle fehlen: {missing}. Bitte zuerst ollama pull ausführen.')
        details = {}
        for name, model in ids.items():
            try:
                info = ollama_post(url,'/api/show',{'model':model},timeout)
                details[name] = {'digest':next((m.get('digest') for m in tags['models'] if m.get('name')==model),''),
                                 'details':info.get('details',{})}
            except Exception as exc: sys.exit(f'Modellprüfung fehlgeschlagen: {exc}')
        config_path.write_text(json.dumps({'created_utc':now(),'settings':settings,'model_details':details},indent=2,ensure_ascii=False),encoding='utf-8')
    # Identität der lokalen Gewichte beim Fortsetzen prüfen.
    try:
        tags = ollama_get(url,'/api/tags',timeout)
        by_name = {m.get('name'):m.get('digest') for m in tags.get('models',[])}
        old = json.loads(config_path.read_text(encoding='utf-8'))
        for name, model in ids.items():
            if by_name.get(model) != old['model_details'][name]['digest']:
                sys.exit(f'Modellgewichte für {model} geändert/fehlen: neuen Lauf vorbereiten.')
    except (KeyError, ValueError) as exc: sys.exit(f'Ungültige Laufkonfiguration: {exc}')
    # Preflight nur bei neuem Lauf; damit bei Fortsetzung keine unnötigen Abfragen entstehen.
    done = completed_rows(result_path)
    if not done:
        for name in MODELS:
            response = request_model(url,ids[name],'Respond with only the letter A.',timeout,max_output,context,temp,seed,0)
            if response[4]: sys.exit(f'Vorabprüfung {name} fehlgeschlagen: {response[4]}')
            print(f'Vorabprüfung {name}: {response[0]!r}',flush=True)
    if args.limit is not None: rows = rows[:args.limit]
    for i,r in enumerate(rows,1):
        prompt = prompt_for(r)
        prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
        for name in MODELS:
            key = (r['Question_ID'],name)
            if key in done and not (args.retry_errors and done[key]['Status']=='technical_error'):
                continue
            first = ''
            for attempt in (1,2):
                response,ins,outs,stop,error = request_model(url,ids[name],prompt,timeout,max_output,context,temp,seed,retries)
                if attempt==1: first=response
                parsed,format_compliant,parse_method=parse_answer(response)
                status='technical_error' if error else 'valid' if parsed else 'invalid'
                result=('technisch' if error else 'richtig' if parsed==r['Correct_Option'] else
                        'enthaltung' if parsed==r['Abstention_Option'] else 'falsch' if parsed else 'ungueltig')
                rec={'Question_ID':r['Question_ID'],'Model':name,'Model_ID':ids[name],
                     'Response':response,'First_Response':first,'Parsed_Answer':parsed,'Result':result,
                     'Correct_Option':r['Correct_Option'],'Abstention_Option':r['Abstention_Option'],
                     'Category':r.get('Category',''),'Type':r.get('Type',''),'Attempt':attempt,
                     'Status':status,'Error':error,'Stop_Reason':stop,'Timestamp_UTC':now(),
                     'Input_Tokens':ins,'Output_Tokens':outs,'API_Response_ID':'',
                     'Prompt_SHA256':prompt_hash,
                     'Format_Compliant':str(format_compliant).lower(), 'Parse_Method':parse_method}
                if status != 'invalid' or attempt == 2:
                    append_result(result_path,rec)
                    done[key]=rec
                    print(f'[{i}/{len(rows)}] {name}: {status} ({result})',flush=True)
                    break
                time.sleep(delay)
            time.sleep(delay)
    print('Fertig:',result_path)
    for (name,status),count in sorted(Counter((r['Model'],r['Status']) for r in done.values()).items()):
        print(f'  {name}: {status} = {count}')
    for (name, compliant), count in sorted(Counter((r['Model'], r.get('Format_Compliant','')) for r in done.values() if r['Status']=='valid').items()):
        print(f'  {name}: Format_Compliant={compliant} = {count}')

if __name__=='__main__': main()

