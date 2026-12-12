"""Acquire real-world sample datasets for the Computer Vision Portfolio.

Large/restricted datasets are not committed to Git. This script downloads permitted
sources into each project's ignored data/ directory and prints exact manual steps
for sources requiring registration, a licence agreement, or original capture.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "ComputerVisionPortfolio-RealDataSetup/1.0"

PROJECTS = {
    "01": ("01-document-id-scanner", "MIDV-500", "ftp://smartengines.com/midv-500/"),
    "02": ("02-lane-vehicle-edge-detector", "CULane", "https://xingangpan.github.io/projects/CULane.html"),
    "03": ("03-landmark-campus-panorama", "Author-captured overlapping campus photo sequences", "https://purl.stanford.edu/vn158kj2087"),
    "04": ("04-egyptian-currency-coin-counter", "Egyptian New Currency with Coins", "https://www.kaggle.com/datasets/samuelayman/egyptian-new-currency-with-coins"),
    "05": ("05-bubble-sheet-exam-grader", "Tamaulipas OMR answer-sheet images", "https://data.mendeley.com/datasets/djmynjwjpy"),
    "06": ("06-sports-court-perspective", "Basketball Court Lines (Roboflow Universe)", "https://universe.roboflow.com/1109923447-qq-com/basketball-court-lines"),
    "07": ("07-smart-parking-counter", "PKLot", "https://web.inf.ufpr.br/vri/databases/parking-lot-database/"),
    "08": ("08-fruit-produce-sizer", "Fruits-360", "https://github.com/fruits-360/fruits-360-100x100"),
    "09": ("09-pilgrim-id-luggage-rectifier", "MIDV-500 + Luggage50", "https://universe.roboflow.com/luggage-dg1f7/luggage50"),
    "10": ("10-hdr-desert-lighting", "Google HDR+ Burst Photography Dataset", "https://hdrplusdata.org/dataset.html"),
    "11": ("11-mini-image-signal-processor", "RAISE RAW Image Dataset", "https://loki.disi.unitn.it/RAISE/"),
    "12": ("12-ar-museum-campus-guide", "Cleveland Museum of Art Open Access (CC0)", "https://openaccess-api.clevelandart.org/"),
    "13": ("13-egyptian-crop-leaf-disease-classifier", "PlantVillage / PlantDoc", "https://huggingface.co/datasets/mohanty/PlantVillage"),
    "14": ("14-arabic-ocr-classifier", "KHATT Arabic Handwriting Database", "https://khatt.ideas2serve.net/"),
    "15": ("15-deepfake-face-swap-detector", "FaceForensics++", "https://github.com/ondyari/FaceForensics"),
    "16": ("16-cairo-junction-vehicle-counter", "UA-DETRAC", "https://detrac-db.rit.albany.edu/"),
    "17": ("17-hajj-umrah-crowd-density-estimator", "HAJJv2", "https://github.com/KAU-Smart-Crowd/HAJJv2_dataset"),
    "18": ("18-medical-imaging-screening-classifier", "PneumoniaMNIST / MedMNIST", "https://medmnist.com/"),
}

MANUAL = {
    "01": "MIDV-500 contains identity-document video clips. Review the source paper and source-image rights, then download from the official FTP page. Keep raw videos local; do not commit them. Use fictional/mock documents only in public screenshots.",
    "03": "Capture 3–6 overlapping photographs of one campus landmark from a mostly fixed camera position. Keep 30–60% overlap, avoid moving subjects, and store the sequence together under data/campus_sequence_01/. Unrelated landmark photos are not valid panorama inputs.",
    "04": "Download the Egyptian New Currency with Coins Kaggle dataset using your own Kaggle account, or photograph actual Egyptian coins yourself. Record denomination and measure each coin's diameter with a caliper/ruler; a classification image set without scale cannot validate physical sizing.",
    "05": "Download the Mendeley OMR dataset after checking its current licence and anonymization details. It contains real completed answer sheets and human labels. Also capture a small local set using the project's own template to test its specific grid calibration.",
    "06": "Download the Basketball Court Lines Roboflow Universe dataset after confirming its version licence. Supplement it with your own full-court photos if the project is to claim general court geometry; player-tracking datasets alone do not label court lines.",
    "08": "Use Fruits-360 for real fruit image/classification tests (200,201 images in the current 100x100 release; CC BY-SA 4.0). It has no physical-size ground truth. For sizing, capture each fruit beside a calibration marker from top and side views and record measured dimensions.",
    "09": "Use MIDV-500 for document rectification and Luggage50 for luggage/suitcase context. For the pilgrim-tag workflow, create fictional tags with invented names/numbers and photograph them; never use real pilgrim identity data.",
    "11": "Use the RAISE provider's download page to select a manageable RAW subset and its metadata. Preserve camera/Bayer metadata; JPEG images cannot validate a RAW ISP pipeline.",
    "13": "PlantVillage is a controlled-background baseline, not field validation. Check the original source terms before use; preserve the supplied split and leaf_id grouping. Add locally captured Egyptian field images with expert-confirmed labels before claiming Egyptian crop performance.",
    "14": "KHATT access requires an email request, institutional/research-use details, and acceptance of the KFUPM non-commercial research licence. Redistribution is prohibited. Request access from the provider; do not scrape sample handwriting from the site.",
    "15": "FaceForensics++ requires the official access request and terms acceptance. Do not download from unofficial mirrors or redistribute videos. Split by original source video before frame extraction.",
    "16": "Obtain UA-DETRAC from the official RIT/Albany download page and follow its current terms. Keep video-level splits intact. It is Chinese traffic footage, not Cairo validation; add permissioned Cairo clips for local claims.",
}

def request(url: str, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(req, timeout=timeout)


def download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"[skip] already exists: {destination}")
        return destination
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"[download] {url}")
    try:
        with request(url, timeout=120) as response, temporary.open("wb") as output:
            total = int(response.headers.get("Content-Length", "0") or 0)
            received = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                received += len(chunk)
                if total:
                    print(f"  {received / total:.0%}", end="\r", flush=True)
        temporary.replace(destination)
        print(f"\n[saved] {destination} ({destination.stat().st_size:,} bytes)")
        return destination
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def safe_extract_tar(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive, "r:*") as tar:
        for member in tar.getmembers():
            target = (destination / member.name).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Unsafe archive path: {member.name}")
        tar.extractall(destination, filter="data")


def safe_extract_zip(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            target = (destination / name).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Unsafe archive path: {name}")
        zf.extractall(destination)


def prepare_culane(project: Path, args) -> None:
    if not args.allow_large:
        print("[large dataset] CULane contains 133,235 frames. Re-run with --allow-large after reviewing the source page.")
        return
    if not args.accept_noncommercial:
        print("[terms required] CULane is licensed for non-commercial research/teaching/personal experimentation only.")
        print("Re-run with --accept-noncommercial after reviewing the official terms.")
        return
    if not shutil.which("gdown"):
        print("Install the downloader first: python -m pip install gdown")
        return
    archive = project / "data" / "culane_download.zip"
    download_url = "https://drive.google.com/uc?id=1mSLgwVTiaUMAb4AVOWwlCD5JcWdrwpvu"
    subprocess.run([sys.executable, "-m", "gdown", download_url, "-O", str(archive)], check=True)
    safe_extract_zip(archive, project / "data" / "CULane")



def prepare_egyptian_currency(project: Path, args) -> None:
    if not args.allow_large:
        print("[large dataset] Kaggle currency images may be a multi-GB download. Re-run with --allow-large.")
        return
    if not shutil.which("kaggle"):
        print("Install/configure Kaggle CLI first: python -m pip install kaggle")
        print("Then place your Kaggle API token in your user profile (not in this repository).")
        return
    destination = project / "data" / "egyptian_currency"
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "kaggle", "datasets", "download",
        "-d", "samuelayman/egyptian-new-currency-with-coins",
        "-p", str(destination), "--unzip",
    ], check=True)


def prepare_fruits360(project: Path, args) -> None:
    if not args.allow_large:
        print("[large dataset] Fruits-360 contains 200,201 images in the 100x100 release. Re-run with --allow-large.")
        return
    if not shutil.which("git"):
        print("Git is required. Install Git for Windows and retry.")
        return
    destination = project / "data" / "fruits360"
    if destination.exists():
        print(f"[skip] destination already exists: {destination}")
        return
    subprocess.run([
        "git", "clone", "--depth", "1",
        "https://github.com/fruits-360/fruits-360-100x100.git",
        str(destination),
    ], check=True)

def prepare_pklot(project: Path, args) -> None:
    if not args.allow_large:
        print("[large dataset] PKLot contains 12,417 high-resolution images. Re-run with --allow-large.")
        return
    archive = project / "data" / "PKLot.tar.gz"
    sources = [
        "https://huggingface.co/datasets/teenygrad/pklot/resolve/main/PKLot.tar.gz?download=true",
        "https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz",
    ]
    if not archive.exists() or archive.stat().st_size == 0:
        errors = []
        for source in sources:
            try:
                download(source, archive)
                break
            except Exception as exc:
                errors.append(f"{source}: {type(exc).__name__}: {exc}")
                print(f"[warning] PKLot source failed; trying the next mirror. {exc}")
        else:
            raise RuntimeError("All PKLot sources failed:\\n" + "\\n".join(errors))
    print("[extract] PKLot archive (12,417 real parking-lot images; CC BY 4.0 per provider).")
    safe_extract_tar(archive, project / "data" / "PKLot")


def prepare_hdrplus(project: Path, args) -> None:
    if not args.allow_large:
        print("[large dataset] HDR+ curated subset is approximately 37 GiB. Re-run with --allow-large.")
        print("Install Google Cloud SDK, then run: gsutil -m cp -r gs://hdrplusdata/20171106_subset <destination>")
        return
    if not shutil.which("gsutil"):
        print("Install Google Cloud SDK (gsutil) first: https://cloud.google.com/sdk/docs/install")
        return
    destination = project / "data" / "hdrplus" / "20171106_subset"
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gsutil", "-m", "cp", "-r", "gs://hdrplusdata/20171106_subset", str(destination.parent)], check=True)


def prepare_museum(project: Path, args) -> None:
    query = urllib.parse.urlencode({"q": "Egyptian", "cc0": "true", "has_image": "1", "limit": str(args.image_limit)})
    api_url = "https://openaccess-api.clevelandart.org/api/artworks/?" + query
    with request(api_url) as response:
        payload = json.load(response)
    image_dir = project / "data" / "museum_reference" / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for item in payload.get("data", []):
        if item.get("share_license_status") != "CC0":
            continue
        image_url = (item.get("images") or {}).get("web", {}).get("url")
        if not image_url:
            continue
        accession = str(item.get("accession_number") or item.get("id"))
        safe_name = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in accession)
        try:
            destination = image_dir / f"{safe_name}.jpg"
            download(image_url, destination)
            records.append({
                "id": item.get("id"),
                "accession_number": item.get("accession_number"),
                "title": item.get("title"),
                "culture": item.get("culture"),
                "image_url": image_url,
                "license": "CC0",
                "source_record": item.get("url"),
                "local_file": str(destination.relative_to(project)),
            })
        except (urllib.error.URLError, OSError) as exc:
            print(f"[warning] could not fetch {image_url}: {exc}")
    manifest = project / "data" / "museum_reference" / "metadata.json"
    manifest.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] downloaded {len(records)} CC0 museum reference images.")
    print("These are reference images; capture separate query photos of the same printed/displayed objects for AR matching.")


def prepare_hajj(project: Path, args) -> None:
    if not args.accept_noncommercial:
        print("[terms required] HAJJv2 is for research/non-commercial use. Review source terms first.")
        print("Re-run with --accept-noncommercial after accepting the provider's terms.")
        return
    if not args.allow_large:
        print("[large dataset] HAJJv2 contains video footage. Re-run with --allow-large.")
        return
    archive = project / "data" / "hajjv2" / "HAJJv2.Dataset.rar"
    download("https://github.com/KAU-Smart-Crowd/HAJJv2_dataset/releases/download/v1.0.0/HAJJv2.Dataset.rar", archive)
    print("[saved] Original video archive. Extract locally with 7-Zip/WinRAR; do not commit it.")
    print("The annotation CSVs are supplied separately by the HAJJv2-CrowdCount repository; verify their terms and match video IDs.")


def prepare_medmnist(project: Path, args) -> None:
    script = project / "prepare_medmnist.py"
    if not script.is_file():
        raise FileNotFoundError(f"Expected existing preparation script: {script}")
    output = project / "data" / "medical_images"
    command = [sys.executable, str(script), "--dataset", "pneumoniamnist", "--output", str(output)]
    if args.force:
        command.append("--force")
    subprocess.run(command, cwd=ROOT, check=True)


DOWNLOADERS = {
    "02": prepare_culane,
    "04": prepare_egyptian_currency,
    "07": prepare_pklot,
    "08": prepare_fruits360,
    "10": prepare_hdrplus,
    "12": prepare_museum,
    "17": prepare_hajj,
    "18": prepare_medmnist,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="all", help="01–18 or all")
    parser.add_argument("--list", action="store_true", help="List sources without downloading")
    parser.add_argument("--accept-noncommercial", action="store_true", help="Confirm you reviewed and accept non-commercial research terms for gated sources")
    parser.add_argument("--allow-large", action="store_true", help="Allow multi-GB dataset/video downloads")
    parser.add_argument("--image-limit", type=int, default=12, help="Number of CC0 museum images to download (default: 12)")
    parser.add_argument("--force", action="store_true", help="Pass --force to existing preparation scripts")
    args = parser.parse_args()

    if args.list:
        for key, (folder, name, url) in PROJECTS.items():
            status = "automated" if key in DOWNLOADERS else "manual/access/capture"
            print(f"{key} | {name} | {status} | {url}")
        return 0

    selected = list(PROJECTS) if args.project.lower() == "all" else [part.strip().zfill(2) for part in args.project.split(",")]
    unknown = [key for key in selected if key not in PROJECTS]
    if unknown:
        parser.error("Unknown project(s): " + ", ".join(unknown))

    for key in selected:
        folder, name, url = PROJECTS[key]
        project = ROOT / folder
        print(f"\n=== Project {key}: {name} ===")
        print(f"Source: {url}")
        project.mkdir(parents=True, exist_ok=True)
        downloader = DOWNLOADERS.get(key)
        if downloader:
            try:
                downloader(project, args)
            except Exception as exc:
                print(f"[failed] {type(exc).__name__}: {exc}")
                print("No dataset has been marked as integrated. Resolve the error and rerun this project.")
        else:
            print("[manual step required]")
            print(MANUAL.get(key, "Review the official provider page and terms before downloading."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
