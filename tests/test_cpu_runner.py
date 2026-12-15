"""The aggregate CPU gate must not pass when it cannot record a failed child."""
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def test_cpu_runner_propagates_a_failed_write(tmp_path):
    # A zero file size limit simulates an exhausted temporary volume without filling one.
    result = subprocess.run(
        ['bash', '-c', 'ulimit -c 0; ulimit -f 0; exec bash tools/run_cpu_tests.sh 1 /usr/bin/false'],
        env={**os.environ, 'TMPDIR': str(tmp_path)}, cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0, (result.stdout, result.stderr)
