import json,random,numpy as np,torch
from pathlib import Path
from localization import eval_dice as e, lesion_segmentation as ls
from localization.cam import load_model,predict_with_cam
from localization.combine import combine
torch.set_num_threads(2); rt=load_model()
def one(im,gt=None):
    s=ls.segment(im); h,w=s.image.shape[:2]; p=predict_with_cam(rt,s.image,(w,h)); c=combine(s.lesion,s.leaf,p['cam'],False)
    t=np.sort(p['probs'])[-2:]
    return dict(h=bool(p['healthy']),p=float(t[1]),m=float(t[1]-t[0]),any=bool(c.lesion.any()),leaf=float(s.leaf.mean()),d=e.metrics(c.lesion,gt(w,h))['dice'] if gt else None)
R={}
H=Path('localization/eval/atldsd_raw/x/ATLDSD/Healthy leaf/image'); fs=sorted(H.iterdir()); used={f.name for f in random.Random(0).sample(fs,100)}
r=[]
for f in random.Random(1).sample([f for f in fs if f.name not in used],80):
    im=ls.read_rgb(f); y,x=np.where(im.max(2)>12); r.append(one(im[y.min():y.max()+1,x.min():x.max()+1]))
R['healthy']=r
for name,folder in (('rust','atldsd_dev'),('plantseg','plantseg_val')):
    r=[]
    for ip,mp,_,cls,ex in e.dataset(Path('localization/eval')/folder):
        if ex or (name=='rust' and cls!='rust'): continue
        r.append(one(ls.read_rgb(ip),lambda w,h,mp=mp:e.load_mask(mp,(w,h))))
    R[name]=r
json.dump(R,open('localization/final/rules_dev.json','w'))
rules={'now':lambda x:x['h'] and x['p']>=.65 and x['m']>=.15,'any healthy':lambda x:x['h'],'uncertain or healthy':lambda x:x['h'] or x['p']<.65 or x['m']<.15}
for t in (.3,.4,.5): rules[f'healthy or p<{t}']=lambda x,t=t:x['h'] or x['p']<t
for k,f in rules.items():
    print(f"{k:22s} alarm {sum(x['any'] and not f(x) for x in R['healthy'])}/80",*(f"| {n} hidden {sum(map(f,R[n]))}/{len(R[n])} dice_all {np.mean([0 if f(x) else x['d'] for x in R[n]]):.3f} dice_shown {np.mean([x['d'] for x in R[n] if not f(x)] or [0]):.3f}" for n in ('rust','plantseg')))
