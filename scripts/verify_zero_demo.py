"""같은 XOR/seed/예산에서 zero와 He 초기화를 재실행."""
import sys,pathlib,json
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from examples.xor import train_xor_single
from config import DEFAULT_SEED
rows={name:train_xor_single(name,hidden=8,lr=.5,epochs=200,seed=DEFAULT_SEED) for name in ['zero','he']}
(ROOT/'reports/zero-demo-verification.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2,default=lambda v:v.tolist()))
print({k:{a:v for a,v in r.items() if a in ['final_loss','accuracy','acc','loss']} for k,r in rows.items()})
