"""Verify sealed model hashes and run representative synthetic inference; run from repository root."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
root=Path.cwd();sys.path[:0]=[str(root),str(root/'src/experiments')]
from multiseed_public_protocol import validate_frozen
validate_frozen()
p=root/'exports/pcen_multiseed_public_v3';sealed=json.loads((p/'sealed_checkpoints.json').read_text(encoding='utf-8'))
def sha(path):
 with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
for row in sealed['models']:
 folder=root/row['directory'].replace(chr(92),'/')
 for name,key in [('model.h5','model_sha256'),('model.int8.tflite','tflite_sha256'),('model.frontend.json','runtime_sha256')]:
  assert sha(folder/name)==row[key],str(folder/name)
print('All 80 sealed checkpoints and frontend hashes verified',flush=True)
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)
selected=[r for r in sealed['models'] if r['seed']==42]
for row in selected:
 folder=root/row['directory'].replace(chr(92),'/');model=tf.keras.models.load_model(folder/'model.h5',compile=False)
 shape=[1,*model.input_shape[1:]];y=model(np.zeros(shape,dtype=np.float32),training=False).numpy()
 assert y.shape==(1,8) and np.isfinite(y).all()
 interpreter=tf.lite.Interpreter(model_path=str(folder/'model.int8.tflite'),num_threads=1);interpreter.allocate_tensors()
 inp=interpreter.get_input_details()[0];out=interpreter.get_output_details()[0]
 assert inp['dtype']==np.int8 and out['dtype']==np.int8
 interpreter.set_tensor(inp['index'],np.full(inp['shape'],inp['quantization'][1],dtype=np.int8));interpreter.invoke()
 assert interpreter.get_tensor(out['index']).shape[-1]==8
 tf.keras.backend.clear_session()
 print(row['method'],'FP32/INT8 synthetic inference passed',flush=True)
print(json.dumps(dict(status='passed',sealed_models=80,representative_models_inferred=len(selected),dataset_audio_present=False)))
