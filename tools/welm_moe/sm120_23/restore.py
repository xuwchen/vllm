"""Create an isolated PYTHONPATH from the experiment archive and its matching installation."""
import hashlib
import importlib.util
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


if __name__=='__main__':
    installed=Path(importlib.util.find_spec('vllm').origin).resolve().parent
    with tarfile.open(sys.argv[1],'r:gz') as archive:
        manifest=json.load(archive.extractfile('moe_files.json'))
        assert not manifest['base_only'], 'Use the matching vLLM installation'
        for name,entry in manifest['files'].items():
            path=Path(name)
            if path.is_absolute() or '..' in path.parts or not archive.getmember(name).isfile():
                raise ValueError(f'Unexpected archive member {name}')
            base=installed.parent/path
            if path.parts[0]=='vllm':
                actual=digest(base) if base.is_file() else None
                if actual!=entry['base_sha256']:
                    raise ValueError(f'Installed file differs from the measured base: {name}')
        target=Path(tempfile.mkdtemp(prefix='restored_moe.'))
        shutil.copytree(installed,target/'vllm',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        for name,entry in manifest['files'].items():
            path=target/name
            path.parent.mkdir(parents=True,exist_ok=True)
            with archive.extractfile(name) as source,path.open('wb') as dest:
                shutil.copyfileobj(source,dest)
            if digest(path)!=entry['measured_sha256']:
                raise ValueError(f'Archive content failed verification: {name}')
    print(target)
