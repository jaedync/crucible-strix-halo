"""Drive production functions to each ITF cut. Only external inputs come from the trace."""
from contextlib import closing, nullcontext
import gzip
import json
from pathlib import Path
import runpy
import sqlite3
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
fixtures = SimpleNamespace(**runpy.run_path(str(HERE / 'fixtures.py')))
production = fixtures.production


class Mismatch(BaseException):
    """Only an observed disagreement counts as detection in the mutant runner."""


class Cut(BaseException):
    """Bypass except Exception in activate, like an interrupted process."""


def integer(value):
    return int(value['#bigint']) if '#bigint' in value else value


def load_traces():
    record = json.loads((HERE / 'fv.json').read_text(encoding='utf-8'))['traces']
    with gzip.open(HERE / record['out'], 'rt', encoding='utf-8') as stream:
        traces = [json.loads(line, object_hook=integer) for line in stream]
    assert [t['#meta'].get('index') for t in traces[:record['n']]] == list(range(record['n']))
    assert [t['#meta']['witness'] for t in traces[record['n']:]] == record['witnesses']
    assert all(t['#meta']['check'] == 'at-sync' and t['#meta']['seed'] == record['seed'] for t in traces)
    return traces


class Replay:
    def __init__(self, code, trace, root, conn):
        self.code = code
        self.steps = trace['states']
        self.label = trace['#meta'].get('index', trace['#meta'].get('witness'))
        self.pos = 0
        pick = self.steps[1]['mbt::nondetPicks']['f']
        self.fault = pick['value'] if pick['tag'] == 'Some' else 'ok'
        self.evidence = fixtures.Evidence(root, self.fault, code)
        self.data = fixtures.Telemetry(conn, self.fault)
        self.store = code.drafts.Drafts(fixtures.PROFILE, root)
        self.old = self.store.initialize(self.evidence.old)
        self.new = self.predecessor = self.fenced_id = None
        self.attempts = self.acks = self.elapsed = 0
        self.phase, self.identifier = 'active', '1' * 32
        self.served = 'previous'
        self.kiln = 'ready'
        self.lost = False
        self.activation = True
        self.reload_index = 0
        self.wd = code.watchdog
        self.real_restore = self.wd._restore
        self.real_reload = self.wd._reload_previous
        self.real_window = self.wd.window
        self.real_install = self.store.install

    @property
    def action(self):
        return self.steps[self.pos]['mbt::actionTaken'] if self.pos < len(self.steps) else None

    def pick(self, name, default=None):
        pick = self.steps[self.pos]['mbt::nondetPicks'][name]
        return pick['value'] if pick['tag'] == 'Some' else default

    def equal(self, field, actual, expected):
        if actual != expected:
            raise Mismatch(f'trace {self.label} step {self.pos} ({self.action}): '
                           f'{field}: got {actual!r}, expected {expected!r}')

    def watch(self):
        return self.code.drafts.read(self.store.watch) if self.store.watch.exists() else {}

    def set_kiln(self, phase):
        self.kiln = phase
        if phase == 'missing':
            return
        profile = None if phase in ('unowned', 'stopped') else fixtures.PROFILE
        if phase == 'away':
            profile = 'other'
        status = {'unowned': 'failed', 'away': 'ready'}.get(phase, phase)
        self.code.drafts.publish(self.evidence.args.kiln_state, dict(state=status, profile=profile))

    def snapshot(self, model):
        doc = self.watch()
        active = self.store.pointer()
        self.equal('active', active, self.old if model['active'] == 'previous' else self.new)
        previous = self.store.root / 'previous.json'
        self.equal('previous', self.store.pointer('previous') if previous.exists() else None,
                   self.old if model['previous'] or model['prior'] else None)
        if model['prior'] and not model['status']:
            # The model projects the predecessor onto the prior bit. It must
            # retain the prior verdict until a new preparation.
            self.equal('predecessor', doc, self.predecessor)
            doc = {}
        self.equal('kiln', self.kiln, model['kiln'])
        self.equal('fence', doc.get('rollback_from'), self.fenced_id if model['fenced'] else None)
        self.equal('status', doc.get('status', ''), model['status'])
        self.equal('turns', doc.get('turns', 0), model['turns'])
        self.equal('attempts', self.attempts, model['attempts'])
        self.equal('acks', self.acks, model['acks'])
        self.equal('invocation', doc.get('invocation'), '2' * 32 if model['id'] else None)
        if doc:
            self.equal('kiln_state', doc['kiln_state'], str(self.evidence.args.kiln_state))
            self.equal('initial', doc['initial'], '1' * 32)
            self.equal('previous record', doc['previous'], self.old)
            self.equal('candidate record', doc['candidate'], self.new)
            self.equal('baseline', doc['baseline_ratio'], [11 if model['prior'] else 13, 10])
        if model['status'] in ('accepted', 'rolled_back') or model['started']:
            self.equal('served', self.served, model['served'])
        if model['turns'] and model['status'] in ('accepted', 'rolled_back', 'rolling_back'):
            w = model['window']
            waiting = w['sample'] in ('engine', 'gateway') or w['seconds'] < 10
            value = None if waiting else (w['hits'] + w['rounds']) / w['rounds']
            self.equal('AL', doc.get('live'), value)
        if model['status'] in ('rolling_back', 'rolled_back'):
            self.equal('reason', doc['reason'], model['cause'])
            self.equal('stopped', doc.get('stopped', False), model['stopped'])
        if model['status'] == 'rolled_back':
            self.equal('restored_at', doc.get('restored_at'), self.data.now)
        if model['id']:
            self.equal('since', doc['since'], fixtures.START)
        if model['window']['age'] >= 0:
            self.equal('settling', doc['settling'], fixtures.END + (9 if self.data.kind == 'young' else 10))

    def emit(self, action, pc=None):
        self.equal('action', action, self.action)
        model = self.steps[self.pos]['s']
        if pc is not None:
            self.equal('pc', pc, model['pc'])
        if action == 'idle':
            self.equal('stutter', model, self.steps[self.pos - 1]['s'])
        else:
            self.snapshot(model)
        self.pos += 1
        if self.action == 'startAgain':
            self.start_service()
            self.emit('startAgain')
        if self.action == 'crash':
            raise Cut()
        if self.action is None:
            raise Cut()  # A witness may end inside a synchronous call.

    def install(self, draft):
        if self.fault == 'copy':
            draft.path.write_bytes(b'changed')
        self.new = self.real_install(draft)
        if self.fault == 'path':
            self.new['path'] = './' + self.new['path']
        if self.fault == 'sha':
            (self.store.root / self.new['path']).write_bytes(b'changed')
        return self.new

    def publish(self, path, doc):
        if path.name == 'previous.json':
            self.equal('ABBA', self.evidence.calls, ['parity', 'kld', 'A', 'B', 'B', 'A'])
            self.emit('screen', 'checked')
            event = 'backup'
        elif path.name == 'active.json':
            if self.action == 'failActivation':
                raise OSError('replace failed')
            event = 'swap' if doc == self.new else 'restore'
        elif self.action == 'failArm':
            raise OSError('watching rename failed')
        elif doc['status'] == 'rolling_back' and 'rollback_from' in doc and self.fenced_id is None:
            self.fenced_id = self.identifier
            event = 'fence'
        else:
            event = {'prepared': 'prepare', 'watching': 'observe', 'rolling_back': 'mark',
                     'rolled_back': 'finish', 'accepted': 'poll'}[doc['status']]
            if doc['status'] == 'watching' and 'settling' in doc:
                event = None  # First settling timestamp. Compare it when poll returns.
        self.code.drafts.publish(path, doc)
        if event:
            self.emit(event)

    def restoring(self, store, state, reason, **options):
        if self.action in ('failActivation', 'cancel', 'switchError', 'failArm', 'observe', 'poll'):
            self.equal('rollback cause', reason, self.steps[self.pos]['s']['cause'])
            self.emit(self.action, 'undo')
        self.activation = False
        return self.real_restore(store, state, reason, **options)

    def switching(self):
        if self.activation:
            if self.action in ('cancel', 'switchError'):
                self.set_kiln(self.pick('error', 'stopped'))
                if self.kiln != 'stopping':
                    self.phase, self.served = 'inactive', ''
                raise subprocess.CalledProcessError(1, 'kiln')
            if self.action == 'failActivation':
                raise OSError('reload failed')
            self.emit('request')
            return
        self.attempts += 1
        if self.action == 'park':
            raise subprocess.CalledProcessError(1, 'kiln')
        self.reload_index += 1
        self.equal('reload on A', self.store.pointer(), self.old)
        if self.action == 'exhausted' or self.reload_index < self.pick('tries', 1):
            raise OSError('busy')
        self.phase, self.identifier = 'active', ('4' if self.identifier == '3' * 32 else '3') * 32
        self.served = 'previous'
        if self.action == 'inFlight':
            self.reload_index = 0
            self.set_kiln('starting')
            self.emit('inFlight')
            raise Cut()
        self.acks += 1
        self.set_kiln('ready')
        self.lost = self.action == 'loseReply'

    def reloading(self, *args):
        before = self.acks
        try:
            stopped = self.real_reload(*args)
        except subprocess.TimeoutExpired:
            self.equal('lost confirmation', self.lost, True)
            self.lost = False
            self.reload_index = 0
            self.emit('loseReply')
            raise
        self.reload_index = 0
        if self.acks != before:
            self.emit('reload')
        return stopped

    def start_service(self):
        self.set_kiln('ready')
        self.phase, self.identifier = 'active', '8' * 32
        self.served = 'previous' if self.store.pointer() == self.old else 'candidate'

    def show(self):
        if self.lost:
            raise subprocess.TimeoutExpired('systemctl', 15)
        if self.action == 'screen':
            if self.fault == 'inactive':
                return 'inactive', ''
            if self.fault == 'badId':
                return 'active', 'malformed'
        if self.action in ('observe', 'failArm'):
            unit = self.pick('unit', 'new')
            self.elapsed = self.pick('elapsed', 600)
            self.set_kiln('stopped' if unit == 'inactive' else 'ready')
            self.phase = 'active' if unit in ('old', 'new') else unit
            self.identifier = '2' * 32 if unit == 'new' else '1' * 32
            self.served = {'new': 'candidate', 'old': 'previous'}.get(unit, '')
        if self.action == 'poll':
            if self.data.kind == 'restart':
                self.identifier = '9' * 32
            if self.data.kind == 'switchedAway':
                self.set_kiln('away')
                self.phase = 'failed'
            self.phase = {'stop': 'inactive', 'failed': 'failed'}.get(self.data.kind, self.phase)
            if self.phase in ('inactive', 'failed'):
                self.served = ''
            if self.phase == 'inactive':
                self.set_kiln('failed' if self.data.kind == 'stop' else 'stopped')
        return self.phase, self.identifier

    def command(self, cmd, **kwargs):
        self.equal('checked command', kwargs.get('check'), True)
        if cmd[0] == 'kiln':
            self.equal('switch command', cmd, ['kiln', 'switch', fixtures.PROFILE, '--reload-draft'])
            self.switching()
            return subprocess.CompletedProcess(cmd, 0)
        self.equal('show command', cmd, ['systemctl', '--user', 'show', '-p', 'ActiveState', '-p', 'InvocationID',
                                         '-p', 'Job', '-p', 'Result', fixtures.UNIT])
        phase, identifier = self.show()
        reply = f'ActiveState={phase}\nInvocationID={identifier}\nResult=success\nJob=\n'
        return subprocess.CompletedProcess(cmd, 0, stdout=reply)

    def sleep(self, delay):
        self.equal('retry delay', delay in (1, 2), True)
        if self.action == 'observe':
            self.emit('observe', 'delay')

    def defer(self, error):
        expected = ValueError if self.kiln == 'unowned' else BlockingIOError
        self.equal('pending Kiln state', type(error), expected)
        self.emit('defer', 'waiting')

    def promote(self):
        self.set_kiln({'missingState': 'missing', 'wrongProfile': 'away'}.get(self.fault, 'ready'))
        if self.fault == 'priorRun':
            rejected = self.real_install(fixtures.export(self.store.root / 'rejected', b'rejected'))
            self.predecessor = dict(status='rolled_back', previous=self.old, candidate=rejected,
                                    restored_at=60, turns=50, reason='acceptance drop')
            self.code.drafts.publish(self.store.root / 'previous.json', self.old)
            self.code.drafts.publish(self.store.watch, self.predecessor)
        lock = self.store.lock() if self.fault == 'busy' else nullcontext()
        try:
            with lock:
                self.code.gate._promote(self.store, self.evidence.args, None)
        except subprocess.CalledProcessError:
            if self.watch().get('status') == 'rolled_back':
                self.equal('cancelled', self.steps[self.pos - 1]['s']['cause'], 'activation failed')
                return
            self.equal('parked', self.action, 'park')
            self.reload_index = 0
            self.emit('park')
        except (OSError, ValueError) as error:
            if self.action == 'screen':
                if self.fault == 'copy':
                    self.equal('published payloads', len(list(self.store.root.glob('runs/*/*.safetensors'))), 1)
                self.emit('screen', 'refused')
            elif self.action == 'defer':
                self.defer(error)
            elif self.action == 'exhausted' and isinstance(error, OSError):
                self.reload_index = 0
                self.emit('exhausted')
            elif self.action == 'failArm':
                raise Mismatch('watching rename error left the candidate active') from error
            elif self.watch().get('status') != 'rolled_back' or not isinstance(error, OSError):
                raise
        finally:
            self.activation = False

    def conflict(self):
        issue = self.pick('issue')
        run_id = self.old['run_id'] if issue == 'oldRun' else None
        path = self.store.root / self.old['path']
        if issue in ('changed', 'foreign'):
            path = self.store.root / ('previous.json' if issue == 'changed' else 'active.json')
        original = path.read_bytes()
        try:
            if issue == 'damaged':
                path.write_bytes(b'corrupt')
            if issue in ('changed', 'foreign'):
                self.code.drafts.publish(path, self.new if issue == 'changed' else self.old)
            self.phase = 'failed'
            if issue == 'overlap':
                self.wd.ready(self.store)
            else:
                self.wd.poll(self.store, run_id)
        except ValueError:
            self.equal('conflict calls', self.attempts, 0)
        else:
            raise Mismatch(f'accepted conflict {issue}')
        finally:
            self.phase = 'active'
            if path.read_bytes() != original:
                path.write_bytes(original)
        self.emit('conflict', 'protected')

    def polling(self):
        before = self.action
        prior = self.watch()
        try:
            result = self.wd.poll(self.store, self.new['run_id'])
        except (OSError, ValueError) as error:
            if self.action == 'defer':
                self.defer(error)
                return
            if isinstance(error, OSError):
                self.equal('retry exhaustion', self.action, 'exhausted')
                self.reload_index = 0
                self.emit('exhausted')
                return
            if before == 'repeatPoll':
                raise Mismatch('a final poll raised instead of returning the journal') from error
            raise
        if before == 'repeatPoll':
            self.equal('cached result', result, prior)
            self.emit('repeatPoll')
        elif result['status'] == 'watching':
            self.equal('poll count', result['turns'], self.steps[self.pos]['s']['window']['count'])
            self.equal('poll live', result['live'], 1.15 if self.data.partial else None)
            self.emit('poll', 'shortPoll' if self.data.partial else 'settling')

    def drive(self):
        while self.action:
            pos = self.pos
            try:
                if self.action in ('init', 'idle', 'crash'):
                    self.emit(self.action)
                elif self.action == 'screen':
                    self.promote()
                elif self.action == 'conflict':
                    self.conflict()
                elif self.action == 'commitRows':
                    self.data.commit(self.pick('kind', 'prior' if self.fault == 'priorRun' else 'partial'))
                    self.emit('commitRows')
                elif self.action == 'restartEarly':
                    phase = self.pick('phase')
                    if phase == 'restart':
                        self.identifier = '9' * 32
                    else:
                        self.phase, self.served = phase, ''
                    self.emit('restartEarly')
                elif self.action == 'failedProbe':
                    self.set_kiln('failed')
                    self.phase, self.served = 'inactive', ''
                    self.emit('failedProbe')
                elif self.action == 'settleKiln':
                    if self.kiln == 'starting':
                        self.acks += 1
                        self.set_kiln('ready')
                    else:
                        self.set_kiln('stopped')
                        self.phase, self.served = 'inactive', ''
                    self.emit('settleKiln')
                elif self.action == 'returnToService':
                    self.start_service()
                    self.emit('returnToService')
                elif self.action == 'advance':
                    self.data.advance(self.pick('age'), self.pick('joined'))
                    self.emit('advance')
                else:
                    self.polling()
            except Cut:
                if self.action not in (None, 'crash') and self.steps[self.pos - 1]['mbt::actionTaken'] != 'inFlight':
                    raise
            if pos == self.pos:
                raise Mismatch(f'trace {self.label}: {self.action} did not advance at {pos}')

    def run(self):
        clock = SimpleNamespace(time=lambda: self.data.now, sleep=self.sleep, monotonic=lambda: self.elapsed)
        commands = SimpleNamespace(run=self.command, DEVNULL=subprocess.DEVNULL,
                                   SubprocessError=subprocess.SubprocessError)
        with patch.multiple(self.wd, time=clock, subprocess=commands, _restore=self.restoring,
                            _reload_previous=self.reloading, publish=self.publish,
                            window=lambda *args: self.data.read(self.real_window, *args)), \
                patch.object(self.store, 'install', self.install):
            self.drive()


def replay(code, trace, root):
    root.mkdir()
    with closing(sqlite3.connect(root / 'db')) as conn:
        Replay(code, trace, root, conn).run()
