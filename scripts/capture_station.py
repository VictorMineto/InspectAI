"""Capture actual browser interactions with a commissioned local InspectAI station.

Requires playwright (install chromium) and Pillow. No mock predictions.
"""
import argparse
import io
import json
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright


def capture(root,product,url,out):
    normal=sorted((root/product/"test/good").glob("*.png"))
    defects=sorted(p for p in (root/product/"test").glob("*/*.png") if p.parent.name!="good")
    if not normal or not defects:
        raise ValueError("Missing real test photographs")
    # Fixed lexicographic sample choice, not selected by model output.
    paths=[normal[0],defects[0]]
    out.mkdir(parents=True,exist_ok=True)
    records=[];frames=[]
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(headless=True)
        page=browser.new_page(viewport={"width":1280,"height":920},device_scale_factor=1)
        page.goto(url.rstrip("/")+"/station",wait_until="networkidle")
        page.locator("#product").select_option(product)
        page.wait_for_function("!document.getElementById('start').disabled")
        for path in paths:
            page.locator("#files").set_input_files(str(path))
            with page.expect_response(lambda r:r.url.endswith("/station/inspect") and r.request.method=="POST",timeout=120000) as pending:
                page.locator("#start").click()
            response=pending.value
            if not response.ok:
                raise RuntimeError(response.text())
            result=response.json()
            page.wait_for_function("id => document.getElementById('inspection').value === String(id)",arg=result["id"])
            page.wait_for_function("!document.getElementById('start').disabled")
            page.wait_for_function("document.getElementById('overlay').complete && document.getElementById('overlay').naturalWidth > 0")
            frames.append(Image.open(io.BytesIO(page.screenshot())).convert("RGB"))
            records.append({k:result[k] for k in ("id","product","model_version","method","decision","score","threshold","inference_ms","processing_ms")})
            records[-1]["source_image"]=f"{path.parent.name}/{path.name}"
            records[-1]["dataset_label"]="CONFORMING" if path.parent.name=="good" else "DEFECTIVE"
        # Demonstrate a human verdict, using the known benchmark label.
        page.locator("#operator").fill("demo")
        page.locator("#verdict").select_option(records[-1]["dataset_label"])
        page.locator("#note").fill("Benchmark annotation used for demonstration")
        with page.expect_response(lambda r:"/review" in r.url and r.request.method=="POST") as pending:
            page.locator("#review button").click()
        if not pending.value.ok:
            raise RuntimeError("Review submission failed")
        page.wait_for_function("document.getElementById('reviewmsg').textContent === 'Review recorded'")
        page.wait_for_function("document.getElementById('history').textContent.includes('DEFECTIVE')")
        page.locator("#history").scroll_into_view_if_needed()
        frames.append(Image.open(io.BytesIO(page.screenshot())).convert("RGB"))
        browser.close()
    # Actual captured screenshots, no generated interface illustration.
    frames[-1].save(out/"history.png")
    frames[1].save(out/"inspection.png")
    frames=[f.resize((960,690),Image.Resampling.LANCZOS).convert("P",palette=Image.Palette.ADAPTIVE) for f in frames]
    frames[0].save(out/"station.gif",save_all=True,append_images=frames[1:],duration=[2000,2400,2400],loop=0,optimize=True)
    (out/"observations.json").write_text(json.dumps(records,indent=2,allow_nan=False)+"\n")
    lines=["# Recorded inspection station demonstration","",
           "Actual browser screenshots of the Docker-hosted station, using the first normal and first defective test photographs by sorted path. No predictions are mocked.","",
           "![Station in operation](station.gif)","","| Image | Dataset label | Detector decision | Inference ms |","|---|---|---|---:|"]
    for row in records:
        lines.append(f"| {row['source_image']} | {row['dataset_label']} | {row['decision']} | {row['inference_ms']:.1f} |")
    lines += ["","The operator review demonstrates the review endpoint using the dataset annotation, not an independent human inspection.",
              "Photos: MVTec Software GmbH, CC BY-NC-SA 4.0. [Recorded responses](observations.json)."]
    (out/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--product",default="metal_nut")
    p.add_argument("--url",default="http://127.0.0.1:8000")
    p.add_argument("--output",type=Path,default=Path("runs/demo_capture"))
    a=p.parse_args();capture(a.root,a.product,a.url,a.output)


if __name__=="__main__":main()
