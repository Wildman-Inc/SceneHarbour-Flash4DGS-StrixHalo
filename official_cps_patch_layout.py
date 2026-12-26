from pathlib import Path
p=Path('official_cps_eval.py');s=p.read_text(encoding='utf-8-sig')
s=s.replace('rot=L@R\n if choice','rot=L@R\n # Serialized official rquat uses the inverse right action and reversed coordinate basis.\n # Interoperability convention verified in public utils/general_utils.py (112-134), no upstream code execution.\n if choice=="official":rot=(L@R.transpose(0,2,1))[:,::-1,::-1].copy()\n if choice')
s=s.replace("for choice in ['direct','flip','T','flipT']:","for choice in ['official']:")
p.write_text(s,encoding='utf-8')
