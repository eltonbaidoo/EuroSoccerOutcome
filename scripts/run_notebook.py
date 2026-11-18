"""Execute this project's plain-Python notebook cells without optional Jupyter dependencies."""
import contextlib
import io
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'notebooks/01_data_audit.ipynb'
nb=json.loads(path.read_text())
os.chdir(ROOT)
namespace={'__name__':'__main__'}
count=0
for cell in nb['cells']:
    if cell['cell_type']!='code':continue
    count+=1
    capture=io.StringIO()
    with contextlib.redirect_stdout(capture):
        exec(compile(''.join(cell['source']),f'{path.name}:cell{count}','exec'),namespace)
    cell['execution_count']=count
    cell['outputs']=[{'output_type':'stream','name':'stdout','text':capture.getvalue().splitlines(True)}]
    print(f'Cell {count}: OK')
nb['metadata']['execution_note']='All plain-Python code cells executed in sequence by scripts/run_notebook.py; compatible with a normal Python 3 Jupyter kernel.'
path.write_text(json.dumps(nb,indent=2)+'\n')
print(f'Executed {count} cells successfully.')
