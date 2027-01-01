#!/usr/bin/env python3
"""Reassemble the supplemental hand-in in a new folder; never replace the original."""
import argparse, hashlib, json, os, shutil
from pathlib import Path
CODE=Path(__file__).resolve().parents[1]
ROOT=CODE.parent
SUBDIRS=['pipeline','unity_project','scripts','tests','pruning','build-info']
EXCLUDE={'Library','Temp','Obj','Logs','Builds','Build','UserSettings','.git','__pycache__','obj','.vs','.idea'}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''): h.update(part)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=CODE/'dist'/'18-Topic8-3DGS_Unity_Improved')
    ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--use-rebuilt',action='store_true',help='Prefer the separately rebuilt Windows player in code/release, if available.')
    a=ap.parse_args()
    binary=CODE/'release/Windows_DX12' if a.use_rebuilt else ROOT/'release/Windows_DX12'
    manifest=json.loads((ROOT/'PACKAGE_MANIFEST.json').read_text('utf8'))
    plan=dict(code=SUBDIRS,release=str(binary),readme_present=(ROOT/'README.md').is_file(),output=str(a.out))
    if a.dry_run:print(json.dumps(plan));return
    if not (binary/'CG_3DGS_Unity.exe').is_file():ap.error('No Windows player at '+str(binary))
    if not plan['readme_present']:ap.error('Missing root README.md')
    out=a.out.resolve()
    if out.exists():ap.error('Use a new output directory')
    # A manifest allowlist keeps private work files, caches and generated copies out.
    items={}
    for item in manifest['files']:
        rel=Path(item['path'])
        if rel.is_absolute() or '..' in rel.parts or EXCLUDE.intersection(rel.parts):raise ValueError(rel)
        if a.use_rebuilt and rel.parts[:2]==('release','Windows_DX12'):continue
        items[rel]=ROOT/rel
    if a.use_rebuilt:
        for f in binary.rglob('*'):
            if f.is_file() and 'DoNotShip' not in str(f) and f.name!='benchmark_fps_report.csv':
                items[Path('release/Windows_DX12')/f.relative_to(binary)]=f
    out.mkdir(parents=True)
    manifest['files']=[]
    for rel,src in sorted(items.items()):
        dst=out/rel
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(src,dst)
        manifest['files'].append(dict(path=rel.as_posix(),bytes=dst.stat().st_size,sha256=sha(dst)))
    (out/'PACKAGE_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('Staged',len(items),'files in',out)
if __name__=='__main__':main()
