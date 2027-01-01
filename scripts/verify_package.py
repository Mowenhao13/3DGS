#!/usr/bin/env python3
"""Read-only checks of packaged bytes, variant mapping, shared physics and the PSNR table. Python 3.10+, standard library."""
from pathlib import Path
from hashlib import sha256
import csv, json, statistics
root=Path(__file__).resolve().parents[2]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def check(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    h=sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()
def main():
    items=read(root/'PACKAGE_MANIFEST.json')['files']
    for item in items:
        f=root/item['path']
        check(root in f.resolve().parents and f.stat().st_size==item['bytes'] and sha(f)==item['sha256'],str(f))
    print('SHA256 verified:',len(items),'files')
    scenes=root/'release/Windows_DX12/CG_3DGS_Unity_Data/StreamingAssets/Scenes'
    ids=read(scenes/'scenes_index.json')['scenes']
    check(ids==['sysu_courtyard_bench','sysu_indoor_desk','hq_courtyard','hq_desk','original_courtyard','original_desk'],'Unexpected scene order')
    common={}; hashes=read(root/'code/pruning/checksums.json')
    for i,(sid,count) in enumerate(zip(ids,[160000,120000,1040000,520000,160000,120000])):
        d=scenes/sid;m=read(d/'scene_manifest.json')
        check((m['scene_id'],m['splat_count'],m['sh_degree'])==(sid,count,1),sid+' manifest')
        ply=d/m['ply_file']
        with ply.open('rb') as f:
            header=f.read(4096).split(b'end_header\n',1)[0]+b'end_header\n'
        check(f'element vertex {count}\n'.encode() in header and header.count(b'property float ')==23 and ply.stat().st_size==len(header)+count*92,sid+' PLY')
        h=sha(ply)
        if i<4:check(hashes[ids[i%2]][m['quality_profile']]==h,sid+' selection')
        if i<2:check(h!=sha(scenes/ids[i+4]/'point_cloud.ply'),sid+' accidentally duplicated')
        key=[m[k] for k in ['default_camera_pos','default_camera_euler','default_vertical_fov','light_dir_euler','bounds_min','bounds_max','beacons']]+[sha(d/m['collider_obj_file'])]
        check(common.setdefault(i%2,key)==key,sid+' comparison geometry')
        print(i+1,sid,count,'OK')
    with (root/'demo/metrics/psnr_272.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    check(len(rows)==272,'Row count')
    for i,total in enumerate([189,83]):
        r=[x for x in rows if x['scene']==ids[i]]
        check(sorted(int(x['frame']) for x in r)==list(range(1,total+1)),'Missing or repeated frame')
        diff=[float(x['equal_db'])-float(x['original_db']) for x in r]
        check(min(diff)>0 and round(statistics.mean(diff),2)==[4.29,9.01][i],'Unexpected PSNR results')
        print(ids[i],total,'views, mean gain %.2f dB'%statistics.mean(diff))
    print('PASS')
if __name__=='__main__':main()
