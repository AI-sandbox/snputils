import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent

import snputils


def test_readers_import_without_compiled_extensions(tmp_path):
    script = dedent("""
        from importlib.abc import MetaPathFinder
        import sys

        class HideNativeExtensions(MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.startswith("snputils.snp.io.") and fullname.rsplit(".", 1)[-1] in {
                    "_bcf", "_bgen", "_vcf",
                }:
                    raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
                return None

        sys.meta_path.insert(0, HideNativeExtensions())
        from snputils import BEDReader, MSPReader
        assert BEDReader.__name__ == "BEDReader"
        assert MSPReader.__name__ == "MSPReader"
    """)
    source_root = Path(snputils.__file__).resolve().parent.parent
    pythonpath = [str(source_root)]
    if os.environ.get("PYTHONPATH"):
        pythonpath.append(os.environ["PYTHONPATH"])
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(pythonpath)},
        check=True,
    )
