#!/usr/bin/env python3
"""Summarize final_benchmark/ or final_benchmark.zip without modifying raw results.
Usage: python3 analyze_final_benchmark.py INPUT --output OUTPUT
Requires matplotlib for figures; all other dependencies are in the standard library.
"""
import argparse
import ast
import csv
import io
import re
import statistics as st
import zipfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCENARIOS = ['sequential', 'split_rf', 'split_lr', 'integrated']
BATCH_LABELS = ['Sequential\ndistributed', 'Concurrent\nlocal RF', 'Concurrent\nlocal LR', 'Concurrent\ndistributed']
MODEL_KEYS = [('sequential', 'distributed'), ('split', 'master'), ('split', 'worker1'), ('split', 'worker2'), ('integrated', 'distributed')]
MODEL_LABELS = ['Sequential\ndistributed', 'Local\nmaster', 'Local\nworker 1', 'Local\nworker 2', 'Concurrent\ndistributed']
MODELS = ['Random Forest', 'Logistic Regression']
NODES = ['master', 'worker1', 'worker2']
MODEL_FIELDS = ['accuracy', 'precision', 'f1', 'training_time', 'evaluation_time', 'total_time']
BATCH_FIELDS = ['wall_seconds', 'mean_cpu_pct', 'mean_memory_gib', 'peak_memory_gib', 'overlap_seconds', 'overlap_pct_shortest']

def check(condition, message):
    if not condition:
        raise ValueError(message)

def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def summary(rows, keys, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for group, values in groups.items():
        check(len(values) == 3, f'Expected three repetitions: {group}')
        item = dict(zip(keys, group), n=len(values))
        for field in fields:
            data = [v[field] for v in values]
            item[field + '_mean'] = st.mean(data)
            item[field + '_sd'] = st.stdev(data)
        result.append(item)
    return result

def analyze(read):
    manifest = list(csv.DictReader(io.StringIO(read('manifest.csv'))))
    check(len(manifest) == 12 and {(r['scenario'], int(r['rep'])) for r in manifest} == {(s, i) for s in SCENARIOS for i in range(1,4)}, 'Incomplete or duplicated manifest')
    models, batches, samples = [], [], []
    for row in manifest:
        scenario, run_id, rep = row['scenario'], row['run_id'], int(row['rep'])
        check(row['status'] == 'OK', f'Failed batch: {run_id}')
        start, end = int(row['start_ns']), int(row['end_ns'])
        wall = (end - start) / 1e9
        check(abs(wall - float(row['wall_seconds'])) < .001, f'Wall time mismatch: {run_id}')
        suffixes = NODES if scenario.startswith('split_') else ['rf', 'lr'] if scenario == 'integrated' else ['sequential']
        batch_models = []
        for suffix in suffixes:
            log = f'logs/{run_id}_{suffix}.txt'
            text = read(log)
            check(not re.search(r'\bERROR\b|Traceback \(most recent call last\)', text), f'Error in {log}')
            check('Total experiment duration:' in text, f'Missing completion: {log}')
            local = scenario.startswith('split_')
            expected_rows = {'master':154901, 'worker1':154950, 'worker2':154801}[suffix] if local else 464652
            check(f'Training rows: {expected_rows}' in text and 'Testing rows: 116360' in text, f'Data count mismatch: {log}')
            if local:
                check('Spark execution mode: local[1]' in text and f'Starting executor ID driver on host spark-{suffix}' in text, f'Wrong execution host: {log}')
            else:
                check('Spark execution mode: spark://spark-master:7077' in text, f'Wrong Spark mode: {log}')
                grants = re.findall(r'Granted executor ID \S+ on hostPort (\S+) with (\d+) core\(s\), ([\d.]+) GiB RAM', text)
                check(len(grants) == 2 and len({g[0].rsplit(':',1)[0] for g in grants}) == 2 and all(int(g[1]) == (2 if scenario == 'sequential' else 1) and float(g[2]) == 2 for g in grants), f'Wrong executor allocation: {log}')
            expected = MODELS if scenario == 'sequential' else [MODELS[0] if scenario == 'split_rf' or suffix == 'rf' else MODELS[1]]
            for model in expected:
                records = re.findall(r'^' + model + r' (\{.*\})$', text, re.M)
                begins = re.findall(r'^TRAIN_START ' + model + r': ([\d.]+)$', text, re.M)
                finishes = re.findall(r'^TRAIN_END ' + model + r': ([\d.]+)$', text, re.M)
                check(len(records) == len(begins) == len(finishes) == 1, f'Missing/duplicate model records: {log}, {model}')
                record = ast.literal_eval(records[0]); a, b = float(begins[0]), float(finishes[0])
                check(record['training_rows'] == expected_rows and record['model'] == model, f'Model data mismatch: {log}')
                check(start/1e9 <= a < b <= end/1e9 and abs((b-a)-record['training_time']) < .1, f'Invalid training interval: {log}')
                item = dict(run_id=run_id, scenario=scenario, rep=rep, node=suffix if local else 'distributed', model=model, training_rows=expected_rows, testing_rows=116360, train_start=a, train_end=b, **{k:record[k] for k in MODEL_FIELDS})
                models.append(item); batch_models.append(item)
        overlap = max(0, min(m['train_end'] for m in batch_models) - max(m['train_start'] for m in batch_models))
        shortest = min(m['train_end']-m['train_start'] for m in batch_models)
        check((overlap == 0) if scenario == 'sequential' else (overlap > 0), f'Unexpected training overlap: {run_id}')
        # One sample is one timestamp followed by three container measurements.
        text = read(f'stats/{run_id}_stats.txt')
        blocks = re.split(r'(?m)^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\s*\n', text)
        batch_samples = []
        for timestamp, block in zip(blocks[1::2], blocks[2::2]):
            measurements = re.findall(r'^spark-(\S+)\s+([\d.]+)%\s+([\d.]+)([KMG]iB|B)\s*/', block, re.M)
            check(len(measurements) == 3 and {m[0] for m in measurements} == set(NODES), f'Incomplete resource sample: {run_id} {timestamp}')
            item = dict(run_id=run_id, scenario=scenario, rep=rep, sample_index=len(batch_samples)+1, timestamp=timestamp)
            for node, cpu, memory, unit in measurements:
                item[node+'_cpu_pct'] = float(cpu)
                item[node+'_memory_gib'] = float(memory)*{'B':1/1024**3, 'KiB':1/1024**2, 'MiB':1/1024, 'GiB':1}[unit]
            item['aggregate_cpu_pct'] = sum(item[n+'_cpu_pct'] for n in NODES)
            item['aggregate_memory_gib'] = sum(item[n+'_memory_gib'] for n in NODES)
            batch_samples.append(item); samples.append(item)
        check(bool(batch_samples), f'No resource data: {run_id}')
        batches.append(dict(run_id=run_id, scenario=scenario, rep=rep, wall_seconds=float(row['wall_seconds']), sample_count=len(batch_samples), mean_cpu_pct=st.mean(s['aggregate_cpu_pct'] for s in batch_samples), mean_memory_gib=st.mean(s['aggregate_memory_gib'] for s in batch_samples), peak_memory_gib=max(s['aggregate_memory_gib'] for s in batch_samples), overlap_seconds=overlap, overlap_pct_shortest=100*overlap/shortest))
    check(len(models) == 30, 'Expected 30 model records')
    return models, batches, samples

def figures(output, model_summary, batch_summary):
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False, 'axes.axisbelow':True, 'figure.dpi':150, 'svg.fonttype':'none'})
    figdir = output/'figures'; figdir.mkdir(exist_ok=True)
    B = {r['scenario']:r for r in batch_summary}
    M = {(r['scenario'],r['node'],r['model']):r for r in model_summary}
    def save(fig, name):
        fig.tight_layout()
        for ext in ['svg','png']:
            fig.savefig(figdir/f'{name}.{ext}', dpi=300, bbox_inches='tight')
        plt.close(fig)
    def batch_plot(field, label, name):
        fig, ax = plt.subplots(figsize=(7.4,3.8))
        vals = [B[s][field+'_mean'] for s in SCENARIOS]
        errs = [B[s][field+'_sd'] for s in SCENARIOS]
        bars = ax.bar(BATCH_LABELS, vals, yerr=errs, capsize=4)
        ax.bar_label(bars, fmt='%.2f', padding=4)
        ax.set_ylabel(label); ax.set_ylim(0, max(v+e for v,e in zip(vals,errs))*1.22); ax.grid(axis='y', alpha=.2)
        save(fig,name)
    batch_plot('wall_seconds','Batch wall time (s)','batch_wall_time')
    batch_plot('mean_cpu_pct','Aggregate CPU utilization (%)','cpu_utilization')
    fig,ax=plt.subplots(figsize=(7.4,3.8)); x=list(range(4)); w=.34
    for i,(field,label) in enumerate([('mean_memory_gib','Mean sampled memory'),('peak_memory_gib','Sampled peak memory')]):
        ax.bar([k+(i-.5)*w for k in x],[B[s][field+'_mean'] for s in SCENARIOS],w,yerr=[B[s][field+'_sd'] for s in SCENARIOS],capsize=3,label=label)
    ax.set_xticks(x,BATCH_LABELS); ax.set_ylabel('Aggregate container memory (GiB)'); ax.legend(frameon=False, loc='upper left'); ax.set_ylim(0,9); ax.grid(axis='y',alpha=.2); save(fig,'memory_usage')
    fig,ax=plt.subplots(figsize=(8,4)); x=list(range(5))
    for i,model in enumerate(MODELS):
        records=[M[(('split_rf' if i==0 else 'split_lr') if s=='split' else s,node,model)] for s,node in MODEL_KEYS]
        ax.bar([k+(i-.5)*w for k in x],[r['training_time_mean'] for r in records],w,yerr=[r['training_time_sd'] for r in records],capsize=3,label=model)
    ax.set_xticks(x,MODEL_LABELS); ax.set_ylabel('Model fitting time (s)'); ax.set_ylim(0,130); ax.legend(frameon=False,loc='upper left'); ax.grid(axis='y',alpha=.2); save(fig,'model_training_time')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('input',type=Path); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    if a.input.is_dir():
        models,batches,samples=analyze(lambda name:(a.input/name).read_text())
    else:
        with zipfile.ZipFile(a.input) as z:
            manifests=[n for n in z.namelist() if n.endswith('/manifest.csv') or n=='manifest.csv']
            check(len(manifests)==1,'Expected one manifest in ZIP'); prefix=manifests[0].removesuffix('manifest.csv')
            models,batches,samples=analyze(lambda name:z.read(prefix+name).decode())
    ms=summary(models,['scenario','node','model'],MODEL_FIELDS); bs=summary(batches,['scenario'],BATCH_FIELDS)
    a.output.mkdir(parents=True,exist_ok=True)
    for name,rows in [('model_runs',models),('batch_runs',batches),('resource_samples',samples),('model_summary',ms),('batch_summary',bs)]:
        write_csv(a.output/f'{name}.csv',rows)
    figures(a.output,ms,bs)
    print(f'Validated {len(batches)} batches, {len(models)} model trainings, {len(samples)} resource samples.')
    print('Minimum concurrent overlap (% of shortest fit):', min(b['overlap_pct_shortest'] for b in batches if b['scenario']!='sequential'))
    print('Results written to',a.output)

if __name__=='__main__':
    main()
