from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import hashlib
import json
import re
import urllib.request
import zipfile


def main():
    parser = argparse.ArgumentParser(description='Download the published registry and query manifests.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    api = 'https://api.github.com/repos/leemj4347/few-shot-image-thresholds/releases/tags/registry-sets'
    headers = {'User-Agent': 'few-shot-image-thresholds'}
    with urllib.request.urlopen(urllib.request.Request(api, headers=headers), timeout=60) as stream:
        release = json.load(stream)
    assets = sorted((a for a in release['assets'] if re.fullmatch(r'registry-(?:sets|members-\d{2})\.zip', a['name'])), key=lambda a: a['name'])
    if not any(a['name'] == 'registry-sets.zip' for a in assets):
        raise FileNotFoundError('Registry manifest archive not found')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as temp:
        for asset in assets:
            archive = Path(temp) / asset['name']
            digest = hashlib.sha256()
            request = urllib.request.Request(asset['browser_download_url'], headers=headers)
            with urllib.request.urlopen(request, timeout=120) as stream, archive.open('wb') as dest:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    dest.write(block)
                    digest.update(block)
            if asset.get('digest') and asset['digest'] != 'sha256:' + digest.hexdigest():
                raise ValueError('Download checksum mismatch')
            with zipfile.ZipFile(archive) as zipped:
                for item in zipped.infolist():
                    relative = Path(item.filename).relative_to('registry-sets')
                    target = (output / relative).resolve()
                    if output not in target.parents:
                        raise ValueError('Invalid archive path')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zipped.open(item) as source, target.open('wb') as dest:
                        for block in iter(lambda: source.read(1024 * 1024), b''):
                            dest.write(block)
    schema = json.loads((output / 'schema.json').read_text(encoding='utf-8'))
    if not set(schema['member_archives']).issubset({a['name'] for a in assets}):
        raise FileNotFoundError('A registry member archive is missing')


if __name__ == '__main__':
    main()
