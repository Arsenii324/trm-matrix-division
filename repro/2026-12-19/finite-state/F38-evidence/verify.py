#!/usr/bin/env python3
"""Use the existing public F38 verifier on the separately released inputs."""
import hashlib
import importlib.util
from pathlib import Path
import sys

P=Path(__file__).resolve().parent
OLD=P.parent/'F38-replay-reference.py'
body=OLD.read_bytes()
sha=hashlib.sha1(f'blob {len(body)}\0'.encode()+body,usedforsecurity=False).hexdigest()
if sha!='3ae59cb3953e10ecc833f2657544b5947071e5fa' or not __debug__:
    raise ValueError('this archive needs the original F38 verifier and normal assertions')
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location('f38_archived_verifier', OLD)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.P=P
m.main()
