"""Offline sample identity is never an inference model input."""
from pathlib import Path
import hashlib,json
import numpy as np
UNKNOWN='UNKNOWN'
ROOT=Path(__file__).resolve().parents[2]
REQUIRED=['dataset','participant','session','session_order','day','run','context','operating_mode','feedback','task','class','class_name','sample_id','trial_id','original_sfreq','channel_names','channel_types','source_path','source_sha256','onset_sample','n_samples','metadata_evidence']
def sha256(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def stable_id(dataset,participant,session,run,onset,source_sha):
 return hashlib.sha256(json.dumps([dataset,participant,session,run,int(onset),source_sha],separators=(',',':')).encode()).hexdigest()
def validate_manifest(frame):
 missing=set(REQUIRED)-set(frame.columns)
 if missing:raise ValueError(f'Missing canonical fields: {sorted(missing)}')
 if frame.empty or frame.sample_id.duplicated().any():raise ValueError('Empty manifest or duplicate sample IDs')
 for r in frame.to_dict('records'):
  if any(r[k] is None or (isinstance(r[k],float) and not np.isfinite(r[k])) or (isinstance(r[k],str) and not r[k]) for k in REQUIRED):raise ValueError('Unknown metadata must be UNKNOWN')
  if r['original_sfreq']<=0 or r['n_samples']<=0 or r['onset_sample']<0:raise ValueError('Invalid sampling geometry')
  if len(r['channel_names'])!=len(r['channel_types']) or len(set(r['channel_names']))!=len(r['channel_names']):raise ValueError('Invalid original montage')
  if len(r['source_sha256'])!=64 or any(c not in '0123456789abcdef' for c in r['source_sha256']):raise ValueError('Source SHA is required')
  if r['task']==UNKNOWN or r['class']<0:raise ValueError('Cannot score unidentified task/class')
 return frame

def save_manifest(frame,path):
 validate_manifest(frame);Path(path).write_text(json.dumps(frame.to_dict('records'),indent=2,allow_nan=False)+'\n')
