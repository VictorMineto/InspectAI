"""Bounded paced replay of real MVTec images through the local station HTTP API."""
import argparse
import csv
import json
import queue
import random
import threading
import time
import urllib.request
from pathlib import Path
from uuid import uuid4


def submit(url,product,path):
    boundary=uuid4().hex
    data=(f"--{boundary}\r\nContent-Disposition: form-data; name=\"product\"\r\n\r\n{product}\r\n"
          f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"part.png\"\r\n"
          "Content-Type: image/png\r\n\r\n").encode()+path.read_bytes()+f"\r\n--{boundary}--\r\n".encode()
    req=urllib.request.Request(url.rstrip("/")+"/station/inspect",data=data,
                               headers={"Content-Type":f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req,timeout=120) as response:
        return json.load(response)


def replay(root,product,url,rate,count,prevalence,capacity,seed=42):
    if rate<=0 or count<1 or capacity<1 or not 0<=prevalence<=1:
        raise ValueError("Invalid replay parameters")
    good=sorted((root/product/"test/good").glob("*.png"))
    bad=sorted(p for p in (root/product/"test").glob("*/*.png") if p.parent.name!="good")
    if not good or not bad:raise ValueError("Missing real MVTec test images")
    rng=random.Random(seed)
    jobs=queue.Queue(maxsize=capacity)
    results=[]
    def worker():
        while True:
            job=jobs.get()
            try:
                if job is None:return
                index,arrival,path,defective=job
                start=time.perf_counter()
                record=dict(index=index,image=f"{path.parent.name}/{path.name}",defective=defective,
                            queue_ms=(start-arrival)*1000)
                try:
                    result=submit(url,product,path)
                    record.update(status="completed",inspection_id=result["id"],
                                  decision=result["decision"],inference_ms=result["inference_ms"])
                except Exception as exc:
                    record.update(status="error",error=str(exc))
                record["end_to_end_ms"]=(time.perf_counter()-arrival)*1000
                results.append(record)
            finally:jobs.task_done()
    thread=threading.Thread(target=worker);thread.start()
    start=time.perf_counter()
    for i in range(count):
        deadline=start+i/rate
        time.sleep(max(0,deadline-time.perf_counter()))
        defective=rng.random()<prevalence
        path=rng.choice(bad if defective else good)
        try:jobs.put_nowait((i,time.perf_counter(),path,defective))
        except queue.Full:
            results.append(dict(index=i,image=f"{path.parent.name}/{path.name}",defective=defective,status="dropped"))
    jobs.put(None);jobs.join();thread.join()
    elapsed=time.perf_counter()-start
    return sorted(results,key=lambda r:r["index"]),elapsed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--product",required=True)
    p.add_argument("--url",default="http://127.0.0.1:8000")
    p.add_argument("--rate",type=float,default=12);p.add_argument("--count",type=int,default=100)
    p.add_argument("--defect-rate",type=float,default=.05);p.add_argument("--queue",type=int,default=20)
    p.add_argument("--output",type=Path,default=Path("runs/station/replay.csv"))
    a=p.parse_args();rows,elapsed=replay(a.root,a.product,a.url,a.rate,a.count,a.defect_rate,a.queue)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with a.output.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    completed=sum(r["status"]=="completed" for r in rows)
    print(json.dumps(dict(offered=len(rows),completed=completed,dropped=sum(r["status"]=="dropped" for r in rows),
                          errors=sum(r["status"]=="error" for r in rows),elapsed_seconds=elapsed,
                          completed_per_second=completed/elapsed),indent=2))


if __name__=="__main__":main()
