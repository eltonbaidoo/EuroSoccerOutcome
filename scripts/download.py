"""One cached academic download session; stdlib only, no parallel scraping."""
from pathlib import Path
from urllib.request import Request, urlopen
from datetime import datetime, timezone
import argparse
import hashlib
import io
import json
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
LEAGUES = {'E0': 'Premier League', 'D1': 'Bundesliga', 'I1': 'Serie A',
           'SP1': 'La Liga', 'F1': 'Ligue 1'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--delay', type=float, default=2.0)
    args = parser.parse_args()
    root = args.root
    manifest_path = root / 'data/raw/download_manifest.json'
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest = dict(previous)

    def fetch(url, path):
        key = str(path.relative_to(root))
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            data = path.read_bytes()
            if key in previous and sha(data) != previous[key]['sha256']:
                raise ValueError(f'Cached checksum mismatch: {path}')
        else:
            time.sleep(max(2.0, args.delay))
            # Fail on HTTP errors, including 429. Do not automatically retry.
            with urlopen(Request(url, headers={'User-Agent': 'CSC461-academic-research/1.0'}), timeout=90) as response:
                data = response.read()
            path.write_bytes(data)
        if key not in manifest:
            manifest[key] = {'url': url, 'sha256': sha(data), 'bytes': len(data),
                             'recorded_at_utc': datetime.now(timezone.utc).isoformat()}
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        return data

    for name in ['contact.php', 'data.php', 'notes.txt', 'italym.php']:
        fetch('https://football-data.co.uk/' + name, root / 'docs/source_snapshots' / name)
    for year in range(2005, 2025):
        season = f'{year % 100:02d}{(year + 1) % 100:02d}'
        url = f'https://football-data.co.uk/mmz4281/{season}/data.zip'
        data = fetch(url, root / 'data/raw/archives' / f'{season}.zip')
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for code in LEAGUES:
                members = [n for n in z.namelist() if Path(n).name.lower() == f'{code}.csv'.lower() and not n.startswith('__MACOSX/')]
                if len(members) != 1:
                    raise ValueError(f'{url}: expected one {code}.csv, got {members}')
                content = z.read(members[0])
                path = root / 'data/raw/csv' / season / f'{code}.csv'
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists() and path.read_bytes() != content:
                    raise ValueError(f'Existing extracted file differs: {path}')
                path.write_bytes(content)
                manifest[str(path.relative_to(root))] = {
                    'url': f'https://football-data.co.uk/mmz4281/{season}/{code}.csv',
                    'archive_url': url, 'archive_member': members[0], 'sha256': sha(content),
                    'bytes': len(content), 'season_start': year, 'league': code,
                    'recorded_at_utc': manifest[str((root / 'data/raw/archives' / f'{season}.zip').relative_to(root))]['recorded_at_utc']}
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        print(f'{year}/{year+1}: five CSVs cached ({len(data):,} archive bytes)', flush=True)


if __name__ == '__main__':
    main()
