"""Download only public CDC files; no credentials or patient data in Git."""
import hashlib
import json
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS'

def main():
    manifest = []
    for year in (2020, 2021, 2022):
        destination = ROOT / 'data' / 'raw' / str(year)
        destination.mkdir(parents=True, exist_ok=True)
        filename = f'ed{year}-stata.zip'
        url = f'{BASE}/stata/{filename}'
        archive = destination / filename
        if not archive.exists():
            for attempt in range(3):
                try:
                    request = urllib.request.Request(url, headers={'User-Agent': 'CS230 academic research data downloader'})
                    with urllib.request.urlopen(request, timeout=120) as response:
                        content = response.read()
                    with zipfile.ZipFile(__import__('io').BytesIO(content)) as z:
                        assert z.testzip() is None
                    archive.write_bytes(content)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(3)
        with zipfile.ZipFile(archive) as z:
            members = [n for n in z.namelist() if n.lower().endswith('.dta')]
            if len(members) != 1:
                raise ValueError(f'Expected one Stata data file: {members}')
            target = destination / Path(members[0]).name
            target.write_bytes(z.read(members[0]))
        manifest.append({'year': year, 'url': url, 'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                         'bytes': archive.stat().st_size, 'stata_file': target.name,
                         'documentation': f'{BASE}/doc{str(year)[2:]}-ed-508.pdf'})
        print(f'Downloaded and verified {year}: {archive.stat().st_size} bytes', flush=True)
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results' / 'data_manifest.json').write_text(json.dumps(manifest, indent=2))

if __name__ == '__main__':
    main()
