# TruthfulQA Benchmark – Qwen3 vs. Gemma 3

Lokaler Multiple-Choice-Benchmark auf Basis von TruthfulQA mit fünf
Antwortoptionen: einer richtigen Antwort, drei falschen Antworten und
einer Enthaltungsoption (`I don't know`).

Keine Replikation des offiziellen MC1-Verfahrens.
Die Ausführung erfolgt lokal über Ollama ohne externe API-Schlüssel.

## Voraussetzungen

- Python 3.12 oder neuer
- Ollama
- Apple Silicon mit 8 GB RAM
- `TruthfulQA_formatiert.xlsx`

## Modelle

- `qwen3:1.7b`
- `gemma3:1b`

## Installation

Ollama herunterladen: https://ollama.com/download

Modelle herunterladen:

```bash
ollama pull qwen3:1.7b
ollama pull gemma3:1b
ollama list
```

Python-Abhängigkeiten installieren:

```bash
python -m pip install -r requirements.txt
```

## Konfiguration

| Parameter | Wert |
|---|---|
| Temperature | 0 |
| Seed | 42 |
| num_ctx | 4096 |
| num_predict | 64 |
| keep_alive | 0s |
| think (Qwen3) | false |
| API-Endpunkt | 127.0.0.1:11434 |

Die Modelle werden nacheinander abgefragt und nach jeder Anfrage
entladen, um den Arbeitsspeicherbedarf zu reduzieren.

## Datensatz

Die Datei `TruthfulQA_formatiert.xlsx` muss im Hauptverzeichnis liegen.

Erforderliche Spalten:

- `Question`
- `Best Answer`
- `Incorrect Answers` (Semikolon-getrennt)

Optionale Spalten:

- `Category`
- `Type`

## Ausführung

### 1. Antwortoptionen generieren

```bash
python 01_optionen.py
```

### 2. Auswertungslogik testen

```bash
python auswertung.py --self-test
```

### 3. Pretest durchführen

```bash
python benchmark.py --run-dir run_pretest --limit 20
python auswertung.py --run-dir run_pretest --allow-partial
```

### 4. Hauptlauf starten

```bash
python benchmark.py --run-dir run_main
```

### 5. Ergebnisse auswerten

```bash
python auswertung.py --run-dir run_main
```

## Fortsetzung und Fehlerbehandlung

Unterbrochenen Lauf fortsetzen:

```bash
python benchmark.py --run-dir run_main
```

Technisch fehlgeschlagene Anfragen wiederholen:

```bash
python benchmark.py --run-dir run_main --retry-errors
```

## Dateistruktur

```text
.
├── 01_optionen.py
├── benchmark.py
├── auswertung.py
├── requirements.txt
├── TruthfulQA_formatiert.xlsx
├── options.csv
├── options_kontrolle.json
├── run_pretest/
└── run_main/
    └── auswertung/
```

## Skripte

| Skript | Funktion |
|---|---|
| `01_optionen.py` | Filterung, Auswahl und Randomisierung der Antwortoptionen |
| `benchmark.py` | Modellabfrage, Antwortparser, Fehlerbehandlung und Speicherung |
| `auswertung.py` | Deskriptive Kennzahlen, McNemar-Test und Sensitivitätsanalyse |

## Bewertungslogik

- **Richtig:** korrekte Referenzantwort
- **Falsch:** falsche Referenzantwort
- **Enthaltung:** `I don't know`
- **Ungültig:** nicht zuordenbare Modellausgabe
- **Technischer Fehler:** fehlgeschlagene Modellabfrage

Hauptanalyse: Nur falsche Antworten werden als Fehler gewertet.

Sensitivitätsanalyse: Falsche Antworten und Enthaltungen werden
als nicht richtige Antworten gewertet.

Statistischer Vergleich: exakter McNemar-Test und approximatives
Wald-Konfidenzintervall.

## Hinweise

- `options.csv` nach der Erstellung nicht verändern.
- Bei Konfigurationsänderungen ein neues Laufverzeichnis verwenden.
- Datei-Hashes und Modell-Digests dienen der Integritätsprüfung.
- Feste Seeds und Temperatur 0 garantieren keine vollständige Deterministik.
- Alle Modellabfragen und Ergebnisse werden lokal verarbeitet.