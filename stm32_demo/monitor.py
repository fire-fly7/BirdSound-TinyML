import argparse, json, time
import serial
p=argparse.ArgumentParser(description="Monitor the board GIF replay")
p.add_argument("--port",default="/dev/ttyACM0")
p.add_argument("--seconds",type=int,default=100)
p.add_argument("--log",default="gif_replay_capture.jsonl")
a=p.parse_args()
s=serial.Serial(port=None,baudrate=115200,timeout=1)
s.port=a.port; s.dtr=False; s.rts=False; s.open()
end=time.monotonic()+a.seconds
finals={}
with open(a.log,"w") as f:
 while time.monotonic()<end:
  line=s.readline().decode("utf-8",errors="replace").strip()
  if not line: continue
  f.write(line+"\n");f.flush()
  try: d=json.loads(line)
  except ValueError: print(line,flush=True);continue
  state=d.get("state")
  if state=="READY": print("\n[GIF REPLAY] Example %s/7 | %s | READY"%(d["example"],d["truth"]),flush=True)
  elif state=="LISTENING": print("  %s- %ss | %-22s %s%% | BLUE"%(d["slice"]-1,d["slice"],d["slice_top1"],d["slice_confidence_pct"]),flush=True)
  else:
   finals[d["example"]]=d
   print("  FINAL: %s | %s | %s%% | %s"%(state,d["prediction"],d["card_confidence_pct"],"GREEN" if state=="CORRECT" else "RED"),flush=True)
   print("  Mean probabilities: "+str(d["mean_probabilities_pct"]),flush=True)
s.close()
print("Captured final examples:",sorted(finals),flush=True)
if len(finals)!=7: raise SystemExit("Incomplete cycle capture")
assert [finals[i]["state"] for i in range(1,8)]==["CORRECT"]*5+["MISCLASSIFIED"]*2
print("PASS: all 7 final results; 5 correct and 2 misclassified.",flush=True)
