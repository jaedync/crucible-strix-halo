"""Exercise the actual pre-HIP setup in each synthetic program without a GPU."""
import os
from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('source', [
    'deepseekv41/test_deepseekv41_e2e_synthetic.hip',
    'glm5next/test_glm5next_e2e_synthetic.hip',
    'flashnext_loader_raii_gpu_test.hip',
])
def test_synthetic_threaded_entry(source, tmp_path):
    body = (ROOT / 'tests' / source).read_text().split('int main(', 1)[1].split('{', 1)[1]
    setup = re.match(r'(?:\s+|//[^\n]*|CHECK\([^;]+;)+', body).group()
    program = r'''
#include "../engine/gfx1151/runtime_memory_policy.h"
#include <thread>
#define CHECK(ok) if (!(ok)) return 1
int main() {
''' + setup + r'''
  bool ok = false;
  std::thread plugin([&] { ok = crucible::SetRuntimeMemoryDefaults(); });
  plugin.join();
  return ok ? 0 : 2;
}
'''
    exe = tmp_path / 'policy'
    subprocess.run(['g++', '-std=c++20', '-pthread', '-x', 'c++', '-', '-I', str(ROOT / 'tests'), '-o', exe],
                   input=program, text=True, check=True)
    subprocess.run([exe], env={'PATH': os.environ['PATH']}, check=True)
