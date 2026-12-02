# vibration-trend

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/fadlawi69/vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/fadlawi69/vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A log-space, rule-based classifier for vibration trend series: it separates active readings from inactive floor blocks, removes isolated glitches, estimates a robust rolling baseline, and labels the series sustained_rise, step_stable, spike_recovery, no_change or insufficient_data — with an onset estimate for real changes, applying the brief's confirmation thresholds and its insufficient-data rules A/B/C in exact precedence. V2 adds a quartile-chord onset refinement for gradual rises, a timestamp-keyed path for 2–3-reading spikes at coarse sampling, and sampling-aware guards that keep duty cycles and noise excursions from being misread as spikes. Pure Python 3 standard library; passes all 8 public dev examples and a 51-case synthetic edge suite; ~0.3 s on a 30,000-point series (cap 1.2 s).

## Run it

Reads one JSON line per case from `MAKEFUN_INPUT_DIR` (default `/input`) and writes the matching answer line to `MAKEFUN_OUTPUT_DIR` (default `/output`):

```sh
python3 main.py
```

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
