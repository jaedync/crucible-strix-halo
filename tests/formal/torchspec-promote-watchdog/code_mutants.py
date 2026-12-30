"""Pair every TLC mutant with one isolated edit of the real Python source."""
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
suite = SimpleNamespace(**runpy.run_path(str(HERE / 'replay.py')))

# Each row selects a trace by its fault or witness, never by the expected result.
CHANGES = {
    'manual-stop': ('noManualStop', 'watchdog', "(phase != 'failed' or state['stopped'])", "phase != 'failed'"),
    'kiln-profile': ('noWrongProfile', 'watchdog', "if kiln_state is not None and _kiln_phase(kiln_state, store.profile) != 'ready':", "if False:"),
    'readiness': ('noStarting', 'watchdog', "if phase in ('starting', 'stopping'):", "if phase == 'starting':\n        return 'ready'\n    if phase == 'stopping':"),
    'temperature': ('noTemperature', 'serving', " or type(result.get('temperature')) not in (int, float)", ''),
    'baseline': ('noLateBaseline', 'watchdog', 'if not _settled(conn, profile, baseline_since, rows[-1][4], cutoff):', 'if False:'),
    'prior-run': ('noCrossRun', 'watchdog', 'None, _baseline_since(store, previous)', 'None, 0'),
    'restart-race': ('noStartRace', 'watchdog', 'if _clean_stop(phase, state, current):', "if state['stopped'] or _clean_stop(phase, state, current):"),
    'crash': ('noCrashReceipt', 'watchdog', 'publish(store.watch, pending)', 'publish(store.watch, state)'),
    'stale-stop': ('noStartRace', 'watchdog', 'rollback_from=current.identifier, stopped=False', 'rollback_from=current.identifier'),
    'lost-reply': ('noLostReply', 'watchdog', "elif current.phase == 'active' and current.identifier != state['rollback_from'] and phase in (None, 'ready'):", 'elif False:'),
    'stopped': ('noCancel', 'watchdog', 'if _clean_stop(phase, state, current):', "if state['stopped'] and _clean_stop(phase, state, current):"),
    'gain': ('gain', 'offline', 'check_gain(old, new)', 'check_gain(old, old + MIN_GAIN)'),
    'nonce': ('nonce', 'serving', "response.get('nonce') != nonce or ", ''),
    'digest': ('digest', 'serving', "response.get('sha256') != request['sha256']", 'False'),
    'parity': ('parity', 'serving', '{(0, 1), (spec, 1)} <= seen', '{(0, 1)} <= seen'),
    'kl': ('kl', 'serving', "result['mean_kl'] != 0", "result['mean_kl'] < 0"),
    'wave': ('wave', 'serving', " or row['index'] != index", ''),
    'al': ('al', 'serving', 'sum(deltas) < len(deltas) * MIN_GAIN or ', ''),
    'confidence': ('confidence', 'serving', ' or low <= 0', ''),
    'speed': ('speed', 'serving', "active['tok_s'] * 1.01", "active['tok_s'] * 0.9"),
    'tail': ('tail', 'serving', "active['p95_step_ms'] * 1.05", "active['p95_step_ms'] * 1.1"),
    'snapshot': ('dataset', 'gate', 'if replay.snapshot() != snapshot:', 'if False:'),
    'path': ('path', 'drafts', "or doc['path'] != f\"runs/{doc['run_id']}/{NAMES[doc['family']]}\"", 'or False'),
    'sha': ('sha', 'drafts', "if digest != pointer['sha256']:", 'if False:'),
    'copy': ('copy', 'drafts', 'if sha.hexdigest() != draft.sha256:', 'if False:'),
    'short': ('short', 'watchdog', 'if count != TURNS:', 'if count > TURNS:'),
    'journal': ('noBoundary', 'watchdog', '    publish(store.watch, state)\n    try:', '    try:'),
    'old-id': ('noTimeout', 'watchdog', "current.phase == 'active' and current.identifier != old", "current.phase == 'active'"),
    'run': ('noSuperseded', 'watchdog', "run_id is not None and candidate['run_id'] != run_id", 'False'),
    'pending': ('noEngine', 'watchdog', 'return pending is None', 'return True'),
    'settle': ('noYoung', 'watchdog', 'SETTLE_SECONDS = 10', 'SETTLE_SECONDS = 0'),
    'deadline': ('noDeadline', 'watchdog', "state['settling'] >= MAX_SETTLE_SECONDS", "state['settling'] > MAX_SETTLE_SECONDS"),
    'restart': ('noRestart', 'watchdog', " or current.identifier != state['invocation']", ''),
    'boundary': ('noBoundary', 'watchdog', 'if live < Fraction(', 'if live <= Fraction('),
    'drop': ('noLow', 'watchdog', 'MAX_DROP = Fraction(15, 100)', 'MAX_DROP = Fraction(16, 100)'),
    'restore': ('noRetry', 'watchdog', "if active == candidate or state['status'] == 'rolling_back':", 'if active == candidate:'),
    'wake': ('noStopped', 'watchdog', 'if _clean_stop(phase, state, current):', "if not state['stopped'] and _clean_stop(phase, state, current):"),
    'final': ('noBoundary', 'watchdog', "if state['status'] in FINAL:", 'if False:'),
    'early': ('noEarlyRestart', 'watchdog', "if current.phase != 'active' or current.identifier != state['invocation']:", "if not 0 < count < TURNS and (current.phase != 'active' or current.identifier != state['invocation']):"),
    'unsettled': ('noPendingRestart', 'watchdog', "if current.phase != 'active' or current.identifier != state['invocation']:", "if (count != TURNS or live is not None) and (current.phase != 'active' or current.identifier != state['invocation']):"),
    'arm': ('noArmFailure', 'watchdog', "        _restore(store, state, 'activation failed')", "        if state['status'] != 'watching':\n            _restore(store, state, 'activation failed')"),
}


def cases():
    record = json.loads((HERE / 'fv.json').read_text(encoding='utf-8'))
    pairs = {c['name'].removeprefix('mutant-'): c['mirrors'] for c in record['checks']
             if c['name'].startswith('mutant-')}
    if pairs.keys() != CHANGES.keys():
        raise ValueError(f'Unpaired mutants: {pairs.keys() ^ CHANGES.keys()}')
    selected = {}
    for doc in suite.load_traces():
        key = doc['#meta'].get('witness', doc['states'][1]['s']['input'])
        selected.setdefault(key, doc)
    for name, (key, module, before, after) in CHANGES.items():
        mirror = pairs[name]
        if (not mirror.startswith(f'tools/spec_train/{module}.py:') or
                not mirror.endswith(f" {before.strip()} -> {after.strip() or '(removed)'}")):
            raise ValueError(f'Inconsistent mutation record: {name}')
        yield name, selected[key], (module, before, after)
    # temporal.py: lost-resume. Returning the journal leaves the recovery
    # transition disabled, even with a fair caller.
    yield 'lost-resume', selected['noCrashReceipt'], (
        'watchdog', "return _restore(store, state, state.get('reason', 'interrupted activation'))", 'return state')


def check(root):
    tests = list(cases())
    with suite.production() as code:
        for name, trace, _ in tests:
            suite.replay(code, trace, root / ('control-' + name))
    # An equivalent source edit must survive. Import failures and arbitrary
    # Python exceptions fail the runner rather than count as detections.
    with suite.production(('watchdog', 'TURNS = 50', 'TURNS = 25 + 25')) as code:
        suite.replay(code, next(t for name, t, _ in tests if name == 'boundary'), root / 'equivalent')
    print(f'Controls: {len(tests)} originals and one equivalent edit passed.', flush=True)
    survivors = []
    for name, trace, change in tests:
        with suite.production(change) as code:
            try:
                suite.replay(code, trace, root / name)
            except suite.Mismatch as error:
                print(f'{name}: {error}', flush=True)
            else:
                survivors.append(name)
    if survivors:
        raise SystemExit(f'Survived: {survivors}')
    print(f'Detected {len(tests)}/{len(tests)} paired code mutants.')


if __name__ == '__main__':
    with TemporaryDirectory(prefix='torchspec-mutants-') as directory:
        check(Path(directory))
