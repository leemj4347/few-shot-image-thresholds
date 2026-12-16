from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import hashlib
import json
import re
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
REPOSITORY = 'leemj4347/few-shot-image-thresholds'


def request(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'few-shot-image-thresholds'}), timeout=120)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scores-only', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    with request(f'https://api.github.com/repos/{REPOSITORY}/releases/tags/training-inputs') as stream:
        release = json.load(stream)
    assets = sorted((a for a in release['assets'] if re.fullmatch(r'(scores|models)-[a-z0-9-]+\.zip',a['name'])), key=lambda a:a['name'])
    if args.scores_only:
        assets = [a for a in assets if a['name'].startswith('scores-')]
    if not assets:
        raise FileNotFoundError('Training input archives not found')
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as temporary:
        for asset in assets:
            path = Path(temporary) / asset['name']
            digest = hashlib.sha256()
            with request(asset['browser_download_url']) as stream, path.open('wb') as dest:
                for block in iter(lambda:stream.read(1024*1024),b''):
                    digest.update(block)
                    dest.write(block)
            if asset.get('digest') != 'sha256:' + digest.hexdigest():
                raise ValueError('Download checksum mismatch: ' + asset['name'])
            with zipfile.ZipFile(path) as archive:
                for item in archive.infolist():
                    target = (output / item.filename).resolve()
                    if not target.is_relative_to(output):
                        raise ValueError('Invalid archive path')
                    if not item.is_dir():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(item) as source, target.open('wb') as dest:
                            for block in iter(lambda:source.read(1024*1024),b''):
                                dest.write(block)
    dependency = json.loads((ROOT / 'configs/dependencies.json').read_text())['fisch']
    for record in dependency['files']:
        url = f'https://raw.githubusercontent.com/ajfisch/few-shot-cp/{dependency["commit"]}/{record["file"]}'
        with request(url) as stream:
            raw = stream.read()
        if hashlib.sha256(raw).hexdigest() != record['sha256'].lower():
            raw = raw.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        if hashlib.sha256(raw).hexdigest() != record['sha256'].lower():
            raise ValueError('Author source checksum mismatch')
        path = ROOT / 'external/fisch' / record['file']
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    (ROOT / 'external/fisch/source_hashes.json').write_text(json.dumps(dependency['files'],indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
