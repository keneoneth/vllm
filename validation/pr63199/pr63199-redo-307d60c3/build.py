"""Stdlib-only attachment builder/verifier; no GPU, network or service action.

Build: --inputs /outside/bundle/source-index.json --output NEW_DIRECTORY
Verify downloaded attachments: --verify DIRECTORY
Regenerate matrices from the attached CSVs: --derive NEW_DIRECTORY
The private source index is never copied into the public bundle.
"""
import argparse
import ast
from collections import Counter, defaultdict
import copy
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics

NATIVE = '891ad67085e0f448d48230cf13bdb946df936fa2fc69b3d0fda00188499ae17f'
SOURCE = '307d60c33adfd2626e2dc7f5aa02061e0b352d74'
COPY = {'full_csv': 'provider-r2-385-bounded.csv', 'tuned_csv': 'provider-r2-tuned40.csv',
        'full_json': 'full-aggregates.json', 'tuned_json': 'tuned40-full-aggregates.json',
        'full_tidy': 'full-aggregates.csv', 'class_csv': 'launch-class-attribution.csv',
        'full_summary': 'provider-r2-385-bounded.summary.json', 'tuned_summary': 'provider-r2-tuned40.summary.json',
        'benchmark': 'benchmark_w8a8_blockscale_skinny.py', 'timer_adapter': 'wall_timer_adapter.py'}
TIMERS = {'full_timer': 'timer-provenance/full.json', 'timer_g0': 'timer-provenance/tuned-group0.json',
          'timer_g1': 'timer-provenance/tuned-group1.json', 'timer_g2': 'timer-provenance/tuned-group2.json'}


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def encode(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode())))


def close(a, b):
    need(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-10), 'Numeric aggregate differs')


def distribution(values):
    ordered = sorted(values)
    def percentile(q):
        index = q * (len(ordered) - 1)
        lo = int(index)
        return ordered[lo] + (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo]) * (index - lo)
    return dict(count=len(values), minimum=min(values), p05=percentile(.05), median=statistics.median(values),
                p95=percentile(.95), maximum=max(values), arithmetic_mean=statistics.mean(values),
                geometric_mean=math.exp(statistics.mean(math.log(x) for x in values)))


def stats(rows):
    baseline = [float(row['baseline_us']) for row in rows]
    candidate = [float(row['candidate_us']) for row in rows]
    ratios = [a / b for a, b in zip(baseline, candidate)]
    return dict(rows=len(rows), speedup=distribution(ratios), baseline_us=distribution(baseline), candidate_us=distribution(candidate),
                saved_us=distribution([a - b for a, b in zip(baseline, candidate)]),
                win_tie_loss_1pct=dict(wins=sum(x > 1.01 for x in ratios), ties=sum(.99 <= x <= 1.01 for x in ratios), losses=sum(x < .99 for x in ratios)))


def compare_tree(actual, expected):
    if isinstance(expected, dict):
        need(actual.keys() == expected.keys(), 'Aggregate fields differ')
        for key in expected:
            compare_tree(actual[key], expected[key])
    elif isinstance(expected, (int, float)):
        close(actual, expected)
    else:
        need(actual == expected, 'Aggregate value differs')


def check_catalogue(rows, count, rounds, calls):
    keys = {(int(row['m']), int(row['n']), int(row['k'])) for row in rows}
    need(len(rows) == len(keys) == count, 'Missing/duplicate measured rows')
    for row in rows:
        need(not row['skip_reason'] and row['mode'] == 'isolated' and not row['stressor_us'] and not row['stressor_repeat'], 'Skipped or non-isolated catalogue row')
        need(int(row['rounds']) == rounds and int(row['captured_calls']) == calls, 'Catalogue protocol differs')
        baseline, candidate, ratio = map(float, (row['baseline_us'], row['candidate_us'], row['speedup']))
        need(baseline > 0 and candidate > 0, 'Non-positive latency')
        # All three CSV fields were independently rounded to four decimals.
        need((baseline - .00005) / (candidate + .00005) - .000051 <= ratio <=
             (baseline + .00005) / (candidate - .00005) + .000051, 'Recorded ratio is inconsistent with latency rounding')
        for field in ('baseline', 'candidate'):
            samples = json.loads(row[field + '_samples_us'])
            need(len(samples) == rounds, 'Missing timing rounds')
            need(abs(statistics.mean(samples) - float(row[field + '_us'])) <= .000101, 'Timing-sample mean differs')
    return keys


def check_data(data):
    full, tuned = csv_rows(data['full_csv']), csv_rows(data['tuned_csv'])
    keys = check_catalogue(full, 385, 1, 16)
    tuned_keys = check_catalogue(tuned, 40, 3, 64)
    need({int(row['m']) for row in full} == set(range(1, 6)), 'M domain differs')
    need(keys == {(m, n, k) for m in range(1, 6) for n in sorted({x[1] for x in keys}) for k in sorted({x[2] for x in keys})}, 'Incomplete catalogue grid')
    need(len({x[1] for x in keys}) == 11 and len({x[2] for x in keys}) == 7, 'N/K domain differs')
    aiter = {tuple(map(int, (row['m'], row['n'], row['k']))) for row in full if row['baseline_selected_kernel'] == 'AiterFp8BlockLinearKernel'}
    need(tuned_keys == aiter and all(row['baseline_selected_kernel'] == 'AiterFp8BlockLinearKernel' for row in tuned), 'Followup is not the complete AITER-only subset')
    aggregate = json.loads(data['full_json'])
    groups = {'overall': {'all': full}}
    for facet, key in [('original_backend', 'baseline_selected_kernel'), ('m', 'm'), ('n', 'n'), ('k', 'k')]:
        grouped = defaultdict(list)
        for row in full:
            grouped[row[key]].append(row)
        groups[facet] = grouped
    grouped = defaultdict(list)
    for row in full:
        grouped['N' + row['n'] + '_K' + row['k']].append(row)
    groups['n_k'] = grouped
    need(groups.keys() == aggregate['facets'].keys(), 'Aggregate facets differ')
    for facet, partition in groups.items():
        need(partition.keys() == aggregate['facets'][facet].keys(), 'Aggregate group coverage differs')
        for key, subset in partition.items():
            compare_tree(stats(subset), aggregate['facets'][facet][key])
    compare_tree(stats(tuned), json.loads(data['tuned_json']))
    for role, rows in [('full_summary', full), ('tuned_summary', tuned)]:
        saved = json.loads(data[role])
        # Older short summaries use the already-rounded CSV ratio column.
        rounded = [float(row['speedup']) for row in rows]
        close(saved['overall']['speedup_gmean'] if role == 'full_summary' else saved['speedup_gmean'], math.exp(statistics.mean(map(math.log, rounded))))
    for row in csv_rows(data['full_tidy']):
        expected = aggregate['facets'][row['facet']][row['group']][row['metric']]
        for field, value in expected.items():
            close(float(row[field]), value)
    classes = csv_rows(data['class_csv'])
    need(len(classes) == 385 and {(int(r['m']), int(r['n']), int(r['k'])) for r in classes} == keys, 'Class table coverage differs')
    need(all(r['native_eligible_by_prepared_case_contract'] == 'True' for r in classes), 'Prepared-state eligibility differs')
    need(Counter(r['baseline_selected_kernel'] for r in full) == {'AiterFp8BlockLinearKernel': 40, 'TritonFp8BlockLinearKernel': 345}, 'Original backend split differs')
    source = ast.parse(data['benchmark'].decode())
    function = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == '_measure_candidate_dispatch')
    assertions = [n for n in ast.walk(function) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'assert_close']
    need(len(assertions) == 3 and all({kw.arg: ast.literal_eval(kw.value) for kw in n.keywords} == {'rtol': .05, 'atol': .1} for n in assertions), 'Measured correctness assertions differ')
    timers = [json.loads(data[role]) for role in TIMERS]
    for timer in timers:
        need(timer['native_hashes']['_rocm_C.abi3.so'] == NATIVE, 'Native binary differs')
        need(timer['benchmark_sha256'] == digest(data['benchmark']), 'Benchmark source identity differs')
        need(timer['timing_protocol'] == 'synchronized_wall_perf_counter_ns', 'Timer differs')
    focused = json.loads(data['focused'])
    need(focused['tests_passed'] == 151 and focused['tests_failed'] == 0 and focused['runtime_identity']['native_sha256'] == NATIVE, 'Focused-test identity differs')
    pressure = json.loads(data['pressure'])
    need(len(pressure['rows']) == 9 and pressure['raw_samples'] == 189, 'Pressure catalogue incomplete')
    samples = 0
    for row in pressure['rows']:
        for route, values in row['raw_timing_samples'].items():
            need(len(values) == 7, 'Pressure repeats missing')
            samples += len(values)
            for value in values:
                close(value['total_us'], value['foreground_us'] + value['pressure_tail_us'])
            for metric in ('foreground_us', 'pressure_tail_us', 'total_us'):
                need(abs(row['completion_timing'][route][metric] - statistics.median(v[metric] for v in values)) <= .000051, 'Pressure median differs')
        expected_ratio = row['completion_timing']['aiter']['total_us'] / row['completion_timing']['resource']['total_us']
        need(abs(row['mixed_batch_resource_vs_aiter'] - expected_ratio) <= .000006, 'Pressure ratio differs')
    need(samples == 189, 'Pressure raw samples missing')
    return full, tuned, {'status': 'PASS_LOCAL_DATA_AND_PRIVACY_VERIFICATION', 'full_unique_rows': 385, 'AITER_only_followup_rows': 40,
          'pressure_rows': 9, 'pressure_raw_samples': 189, 'all_aggregate_facets_recomputed': True, 'native_sha256': NATIVE,
          'ratio_rounding_intervals_verified': True, 'numerical_assertion_rtol': .05, 'numerical_assertion_atol': .1,
          'original_backend_counts': dict(Counter(r['baseline_selected_kernel'] for r in full)),
          'selector_is_not_invocation_count': True, 'GPU_host_API_calls_during_packaging': 0}


def sanitize_timer(value):
    result = copy.deepcopy(value)
    result.pop('benchmark_path', None)
    result.pop('vllm_module', None)
    result['benchmark_arguments'] = [Path(x).name if x.startswith('/') else x for x in result['benchmark_arguments']]
    return result


def matrix_files(rows, label):
    result = {}
    ns, ks = sorted({int(r['n']) for r in rows}), sorted({int(r['k']) for r in rows})
    by_key = {(int(r['m']), int(r['n']), int(r['k'])): r for r in rows}
    markdown = [f'# {label}: complete per-M N×K matrices', '', 'Baseline/candidate units: microseconds per captured prepared-FP8 call. Speedup = baseline_us / candidate_us, recomputed from those absolute fields. Empty cells mean unmeasured in this separate cohort.', '']
    for m in range(1, 6):
        markdown += [f'## M={m}', '']
        for metric in ('baseline_us', 'candidate_us', 'speedup'):
            table = [['N / K', *map(str, ks)]]
            for n in ns:
                values = []
                for k in ks:
                    row = by_key.get((m, n, k))
                    values.append('' if row is None else format(float(row['baseline_us']) / float(row['candidate_us']), '.17g') if metric == 'speedup' else row[metric])
                table.append([str(n), *values])
            output = io.StringIO(newline='')
            csv.writer(output).writerows(table)
            result[f'matrices/{label}/M{m}-{metric}.csv'] = output.getvalue().encode()
            markdown += [f'### {metric}', '', '| ' + ' | '.join(table[0]) + ' |', '| ' + ' | '.join(['---'] * len(table[0])) + ' |']
            markdown += ['| ' + ' | '.join(row) + ' |' for row in table[1:]]
            markdown.append('')
    result[f'{label}-matrices.md'] = ('\n'.join(markdown) + '\n').encode()
    return result


def privacy_scan(files, private_tokens=()):
    patterns = [r'\b(?:\d{1,3}\.){3}\d{1,3}\b', r'/(?:home|mnt|opt|probe|tmp)/[A-Za-z0-9_.-]+',
                r'\blocalhost/[A-Za-z0-9_./:-]+', r'\b(?:frame|halo|mint)[-_]?\d+\b', r'\b[A-Za-z0-9_.-]+@(?:\d|[A-Za-z0-9_.-]+\.)']
    for name, content in files.items():
        text = content.decode()
        need(not any(re.search(pattern, text, re.I) for pattern in patterns), 'Public attachment contains an infrastructure identifier: ' + name)
        need(not any(token.casefold() in text.casefold() for token in private_tokens), 'Public attachment contains a private token: ' + name)


def readme(full, tuned):
    f, t = stats(full), stats(tuned)
    backend = json.loads(CURRENT_DATA['full_json'])['facets']['original_backend']
    return f'''# PR63199 redo kernel evidence at source {SOURCE[:8]}

## Purpose

Review the complete prepared-FP8 kernel catalogue and its separate repeat/pressure controls. Every measured row is attached; no subset is substituted for the full catalogue. Final matched E2E acceptance and final comparative accuracy gates remain pending.

## This PR

The candidate provides native gfx1151 skinny W8A8 blockscale GEMM for M1–5 with the original fallback above5. Source: `{SOURCE}`. Native SHA256: `{NATIVE}`. This bundle describes kernel evidence, not a universal serving speedup.

## Test Plan

The original AUTO selector is evaluated with the skinny provider disabled, and candidate AUTO uses the same prepared FP8 activation/weight and FP32 scales, BF16 output and K+256 padded weight stride. Quantization/preparation are outside timing. Each isolated row asserts `torch.testing.assert_close(candidate, original, rtol=.05, atol=.1)` before timing. The 151 focused checks separately exercise numerical/reference, dispatch/fallback, changed-input graph replay, compiler and metadata behavior; one focused test loops over385 resource selections.

The full catalogue uses16 captured calls ×8 replays ×1 round. The separate40-row AITER-only followup uses64 calls ×8 replays ×3 rounds; its exact group arguments are retained in `timer-provenance/`. Three eager warmup batches and three graph warmup replays precede the measurements. `benchmark_w8a8_blockscale_skinny.py` and `wall_timer_adapter.py` are byte-identical measured sources; the adapter changes the timer only.

The CSV column `contention=moderate` is a default configuration label. Here `mode=isolated` selects the isolated branch, with empty stressor duration/repeat fields; that column alone does not mean a stressor was enabled. Actual independent-stream pressure measurements are separate in `pressure-tail-r2.summary.json`.

## Test Results

| Cohort | Rows | Min speedup | Max speedup | Arithmetic mean | Geometric mean |
|---|---:|---:|---:|---:|---:|
| Full original AUTO vs candidate AUTO |385|{f['speedup']['minimum']:.6f}|{f['speedup']['maximum']:.6f}|{f['speedup']['arithmetic_mean']:.6f}|{f['speedup']['geometric_mean']:.6f}|
| Original AITER portion of full catalogue |40|{backend['AiterFp8BlockLinearKernel']['speedup']['minimum']:.6f}|{backend['AiterFp8BlockLinearKernel']['speedup']['maximum']:.6f}|{backend['AiterFp8BlockLinearKernel']['speedup']['arithmetic_mean']:.6f}|{backend['AiterFp8BlockLinearKernel']['speedup']['geometric_mean']:.6f}|
| Original generic Triton portion |345|{backend['TritonFp8BlockLinearKernel']['speedup']['minimum']:.6f}|{backend['TritonFp8BlockLinearKernel']['speedup']['maximum']:.6f}|{backend['TritonFp8BlockLinearKernel']['speedup']['arithmetic_mean']:.6f}|{backend['TritonFp8BlockLinearKernel']['speedup']['geometric_mean']:.6f}|
| Separate AITER-only repeat |40|{t['speedup']['minimum']:.6f}|{t['speedup']['maximum']:.6f}|{t['speedup']['arithmetic_mean']:.6f}|{t['speedup']['geometric_mean']:.6f}|

All385 and all40 rows are unskipped numerical passes at the stated per-row tolerance, not measured zero-error equivalence. The focused summary retains151 passed/0failed. Full JSONs retain min/max, P5/P95, median, arithmetic/geometric means, all absolute latencies/saved microseconds and backend/per-M/per-N/per-K/per-NK facets. The older short summary JSONs calculate ratios from the independently rounded CSV speedup field; full aggregate JSONs and matrices recompute baseline_us/candidate_us. Their small rounding differences are preserved and checked, not edited away.

The coherent pressure control preserves all9 rows and all189 raw samples, all routes and enqueue orders. At M5/N4096/K12288 under compute pressure, complete foreground-plus-background time rises from2086.0704 to2647.6088µs (pressure-first) and2104.2556 to2685.2761µs (main-first):26.92% and27.61% longer. This approximately27% mixed-work loss is retained alongside clean isolated wins. Foreground-only timing can exaggerate the loss because AITER leaves more background tail. No pressure results are pooled into the clean-catalogue aggregate.

## Environment and limitations

GPU: AMD Radeon 8060S Graphics, gfx1151,20CUs,65536B shared memory per block. Exact dependency versions, native hashes, AMDSMI preinitialization and relevant environment flags are in sanitized timer/run provenance. Private infrastructure labels are omitted.

Timing is synchronized `perf_counter_ns` wall time per captured call because GPU event timing was invalid in the measured environment. Host graph-replay launch overhead is included symmetrically. Kernel-catalogue means do not predict model throughput. The recorded selected class and source-eligible prepared state do not establish independent native GPU invocation counts; graph replay does not repeat Python dispatch logging.

## Artifacts and local reproduction

- `provider-r2-385-bounded.csv`, `provider-r2-tuned40.csv`: byte-identical canonical CSVs, including all sample arrays.
- `full-aggregates.json`, `tuned40-full-aggregates.json`, `full-aggregates.csv`: complete existing aggregate products, copied byte-identically.
- `matrices/`, `catalogue385-matrices.md`, `tuned40-matrices.md`: every per-M N×K baseline/candidate-us and recomputed-speedup matrix; blank followup cells are unmeasured.
- `pressure-tail-r2.summary.json`: only the private `vllm_module` field is removed; every numeric value, row and sample is unchanged. `pressure-samples.csv` is the complete189-sample tidy export.
- `focused151-summary.json`, `timer-provenance/`, `run-provenance.json`, `pressure-source-identities.json`: sanitized provenance, with exact byte identities retained.
- `manifest.json` hashes every source by public role alias and every output. `SHA256SUMS` additionally hashes the manifest; the checksum list conventionally excludes itself.

Verify downloaded attachments without GPU/network/dependencies: `python3 build.py --verify .`

Regenerate all30 CSV matrices and both Markdown catalogues from the attached CSVs: `python3 build.py --derive NEW_DIRECTORY`. This verifies the attached full aggregates by independently recomputing every numeric facet first; no private input index is needed for this review path. The derived directory has its own input/output hashes and checksum list.

Rebuild from canonical inputs: `python3 build.py --inputs /path/to/source-index.json --output NEW_DIRECTORY`. The external index maps source role aliases to paths and optional private scan tokens; it is never attached. The builder hashes all inputs before and after packaging, recomputes every aggregate facet and checks numerical ratios, coverage, native identity and sanitization. Public roles and their source hashes are in the manifest. Rebuilding requires the same source inputs; no private paths are embedded in this builder or the bundle.

## Notes / Follow-ups

Complete the final matched E2E and comparative accuracy gates before a final PR performance/accuracy acceptance claim. Preserve the mixed-work loss and the wall-timer/selector-count limits when citing these results. No additional run, routing change, deployment or publication is authorized by this attachment bundle.
'''.encode()


CURRENT_DATA = {}


def build(index, output):
    global CURRENT_DATA
    spec = json.loads(index.read_text())
    paths = {role: Path(path) for role, path in spec['sources'].items()}
    data = {role: path.read_bytes() for role, path in paths.items()}
    CURRENT_DATA = data
    full, tuned, validation = check_data(data)
    files = {name: data[role] for role, name in COPY.items()}
    for role, name in TIMERS.items():
        files[name] = encode(sanitize_timer(json.loads(data[role])))
    pressure = json.loads(data['pressure'])
    sanitized = copy.deepcopy(pressure)
    del sanitized['environment']['vllm_module']
    files['pressure-tail-r2.summary.json'] = encode(sanitized)
    focused = json.loads(data['focused'])
    focused['runtime_identity']['native'] = Path(focused['runtime_identity']['native']).name
    focused['runtime_identity']['torch_maps'] = [Path(path).name for path in focused['runtime_identity']['torch_maps']]
    focused['runtime_mount'] = 'whole coherent runtime; qualified package origin checked before tests'
    files['focused151-summary.json'] = encode(focused)
    run = json.loads(data['run_manifest'])
    for key in ('image', 'image_id'):
        run.pop(key, None)
    run['cohort'] = 'coherent prepared-FP8 synchronized-wall isolated kernel catalogue'
    run['benchmark_protocol'] = sanitize_timer(run['benchmark_protocol'])
    files['run-provenance.json'] = encode(run)
    headers = re.findall(r'^SHA256 ([a-f0-9]{64}) (.+)$', data['pressure_log'].decode(), re.M)
    need(headers[0][0] == NATIVE, 'Pressure control native identity differs')
    files['pressure-source-identities.json'] = encode(dict(zip(('native_binary', 'previous_selector', 'resource_selector', 'aiter_wrapper'), [item[0] for item in headers[:4]])))
    samples = []
    for i, row in enumerate(pressure['rows']):
        for route, values in row['raw_timing_samples'].items():
            for number, value in enumerate(values):
                samples.append(dict(case=i, m=row['m'], n=row['n'], k=row['k'], mode=row['mode'], enqueue_order=row['enqueue_order'], route=route, sample=number, **value))
    tidy = io.StringIO(newline='')
    writer = csv.DictWriter(tidy, fieldnames=list(samples[0]))
    writer.writeheader()
    writer.writerows(samples)
    files['pressure-samples.csv'] = tidy.getvalue().encode()
    files.update(matrix_files(full, 'catalogue385'))
    files.update(matrix_files(tuned, 'tuned40'))
    files['README.md'] = readme(full, tuned)
    files['build.py'] = Path(__file__).read_bytes()
    validation.update(privacy_scan='PASS', copied_CSV_bytes_unchanged=True, pressure_only_vllm_module_removed=True)
    files['verification.json'] = encode(validation)
    privacy_scan(files, spec.get('private_tokens', ()))
    manifest = {'source_revision': SOURCE, 'native_sha256': NATIVE, 'builder_source_sha256': digest(files['build.py']),
                'inputs': {role: {'sha256': digest(value), 'bytes': len(value)} for role, value in data.items()},
                'outputs': {name: {'sha256': digest(value), 'bytes': len(value)} for name, value in sorted(files.items())},
                'privacy': 'PASS; external private index is not attached', 'checksums_exclude_themselves': True}
    files['manifest.json'] = encode(manifest)
    files['SHA256SUMS'] = ''.join(digest(value) + '  ' + name + '\n' for name, value in sorted(files.items())).encode()
    privacy_scan(files, spec.get('private_tokens', ()))
    need(not output.exists(), 'Output exists; preserve the previous review bundle')
    output.mkdir(parents=True)
    for name, value in files.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write(value)
    need(all(path.read_bytes() == data[role] for role, path in paths.items()), 'A canonical input changed during packaging')
    verify(output)


def verify(root):
    for line in (root / 'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        need(digest((root / name).read_bytes()) == expected, 'Output checksum differs: ' + name)
    manifest = json.loads((root / 'manifest.json').read_text())
    for name, expected in manifest['outputs'].items():
        value = (root / name).read_bytes()
        need(digest(value) == expected['sha256'] and len(value) == expected['bytes'], 'Manifest output differs')
    data = {role: (root / name).read_bytes() for role, name in COPY.items()}
    data.update({role: (root / name).read_bytes() for role, name in TIMERS.items()})
    data.update(focused=(root / 'focused151-summary.json').read_bytes(), pressure=(root / 'pressure-tail-r2.summary.json').read_bytes())
    full, tuned, _ = check_data(data)
    for rows, label in ((full, 'catalogue385'), (tuned, 'tuned40')):
        for name, value in matrix_files(rows, label).items():
            need((root / name).read_bytes() == value, 'Matrix differs from complete CSV: ' + name)
    files = {str(path.relative_to(root)): path.read_bytes() for path in root.rglob('*') if path.is_file()}
    privacy_scan(files)
    print(json.dumps({'status': 'VERIFIED', 'measured_catalogue_rows': 385, 'separate_AITER_followup_rows': 40,
                      'pressure_rows': 9, 'pressure_samples': 189, 'matrix_CSV_files': 30, 'GPU_host_API_calls': 0}))


def derive(output):
    root = Path(__file__).resolve().parent
    verify(root)
    need(not output.exists(), 'Derived output exists; preserve it')
    files, inputs = {}, {}
    for name, label in [('provider-r2-385-bounded.csv', 'catalogue385'), ('provider-r2-tuned40.csv', 'tuned40')]:
        value = (root / name).read_bytes()
        inputs[name] = {'sha256': digest(value), 'bytes': len(value)}
        files.update(matrix_files(csv_rows(value), label))
    files['manifest.json'] = encode({'inputs': inputs, 'outputs': {name: {'sha256': digest(value), 'bytes': len(value)} for name, value in sorted(files.items())}})
    files['SHA256SUMS'] = ''.join(digest(value) + '  ' + name + '\n' for name, value in sorted(files.items())).encode()
    privacy_scan(files)
    output.mkdir(parents=True)
    for name, value in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as handle:
            handle.write(value)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verify', type=Path)
    parser.add_argument('--derive', type=Path)
    args = parser.parse_args()
    if args.derive:
        need(args.inputs is None and args.output is None and args.verify is None, 'Choose one operation')
        derive(args.derive)
    elif args.verify:
        need(args.inputs is None and args.output is None, 'Choose build or verify')
        verify(args.verify)
    else:
        need(args.inputs is not None and args.output is not None, 'Build requires an external index and new output directory')
        build(args.inputs, args.output)
