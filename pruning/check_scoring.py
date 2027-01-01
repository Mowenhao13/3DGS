"""Run a four-view, two-by-two comparison: original/revised scoring x filtered/all candidates."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv, json
import numpy as np
import prune
from verify_views import (SCENES, build_raster, bind_renderer, reference_image,
                          unity_camera, render_points, psnr,sha256)

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SCENES_ROOT=ROOT/'release/Windows_DX12/CG_3DGS_Unity_Data/StreamingAssets/Scenes'

def choose(scene, raw, rank):
    # Match the hand-in script's (not the historic binary's) preselection conditions.
    cfg=prune.CONFIG[scene]
    k=cfg['equal_count']
    sim=np.asarray(cfg['similarity_affine'],dtype='f8')
    xyz=raw[:,:3].astype('f8')@sim[:3]+sim[3]
    scales=np.exp(np.clip(raw[:,16:19].astype('f8')+np.log(np.linalg.norm(sim[0])),-15,5))
    opacity=1/(1+np.exp(-np.clip(raw[:,15].astype('f8'),-40,40)))
    radius2=xyz[:,0]**2+xyz[:,2]**2
    radius,top,max_axis=(18,9.5,.85) if 'court' in scene else (7.5,3.6,.42)
    roi=(opacity>=.045)&(radius2<=radius**2)&(xyz[:,1]>=-.30)&(xyz[:,1]<=top)&(scales.max(axis=1)<=max_axis)
    score=opacity*np.maximum(scales.mean(axis=1),1e-4)**.30/(1+.025*radius2)
    old=np.argsort(-score,kind='stable')
    if roi.sum()<k:raise ValueError('Not enough valid candidates')
    return dict(old_score_roi=old[roi[old]][:k],new_score_roi=rank[roi[rank]][:k],
                old_score_all=old[:k],new_score_all=rank[:k])

def run(renderer):
    checks=json.loads((HERE/'checksums.json').read_text(encoding='utf8'))
    rows=[]
    for scene,(_,frames) in SCENES.items():
        rawpath=ROOT/'data/raw'/scene/'point_cloud.ply'
        ranks=HERE/'ranks'/f'{scene}.npy'
        if sha256(rawpath)!=checks[scene]['raw'] or sha256(ranks)!=checks[scene]['rank']:
            raise ValueError('Unexpected input model or precomputed ranking for '+scene)
        raw=prune.load_ply(rawpath)
        ids=choose(scene,raw,np.load(ranks,allow_pickle=False))
        aligned=prune.align_for_unity(scene,raw)
        original='original_courtyard' if 'court' in scene else 'original_desk'
        groups={'original':prune.load_ply(SCENES_ROOT/original/'point_cloud.ply')}
        groups.update({key:aligned[np.sort(index)] for key,index in ids.items()})
        for frame in frames:
            cam=unity_camera(prune,scene,prune.capture_camera(scene,frame))
            ref=reference_image(ROOT/'data/references'/scene/f'frame_{frame:06d}.jpg',cam)
            row={'scene':scene,'frame':frame}
            for label,data in groups.items():
                prediction,_=render_points(renderer,data,cam,-1.)
                row[label+'_db']=round(psnr(ref,prediction),5)
            print(row,flush=True)
            rows.append(row)
        del aligned,raw,groups
    out=ROOT/'verification/score_ablation.csv'
    out.parent.mkdir(exist_ok=True)
    with out.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':
    with TemporaryDirectory(prefix='cg18-scoring-',ignore_cleanup_errors=True) as tmp:
        run(bind_renderer(build_raster(HERE/'raster.cpp',Path(tmp))))
