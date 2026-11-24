"""Download unsupervised language assets, not supervised POS/parsing models."""
import argparse
from pathlib import Path

from pretrained_common import CONFIG, LANGUAGES, digest, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resources', type=Path, required=True)
    parser.add_argument('--languages', nargs='+', choices=LANGUAGES, default=LANGUAGES)
    args = parser.parse_args()
    root = args.resources.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download, list_repo_files
    from stanza.resources.common import (request_file, expand_model_url,
                                         DEFAULT_RESOURCES_VERSION, download_resources_json)
    from pretrained_common import read
    if DEFAULT_RESOURCES_VERSION != CONFIG['stanza_resources_version']:
        raise ValueError('Unexpected Stanza resource release')
    download_resources_json(str(root), resources_version=CONFIG['stanza_resources_version'])
    metadata = read(root / 'resources.json')
    url = expand_model_url(metadata, 'default')
    for language in args.languages:
        spec = CONFIG['language_resources'][language]
        code = spec['code']
        assets = dict(language=language, code=code, stanza_resources_version=DEFAULT_RESOURCES_VERSION)
        pairs = [('pretrain', spec['pretrain'])]
        if spec['charlm']:
            pairs.extend((direction + '_charlm', spec['charlm']) for direction in ('forward', 'backward'))
        for processor, package in pairs:
            path = root / code / processor / (package + '.pt')
            path.parent.mkdir(parents=True, exist_ok=True)
            request_file(url.format(resources_version=DEFAULT_RESOURCES_VERSION, lang=code,
                                    filename=processor + '/' + package + '.pt'),
                         str(path), md5=metadata[code][processor][package]['md5'])
            assets[processor] = dict(path=str(path), package=package, sha256=digest(path))
        for component in ('pos', 'parser'):
            model = spec[component + '_transformer']
            revision = spec[component + '_transformer_revision']
            names = list_repo_files(model, revision=revision)
            weights = 'model*.safetensors*' if any(n.endswith('.safetensors') for n in names) else 'pytorch_model*.bin*'
            snapshot = Path(snapshot_download(model, revision=revision, allow_patterns=[weights, 'config.json',
                'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                'vocab.txt', 'vocab.json', 'merges.txt', 'sentencepiece.bpe.model',
                'sentencepiece.model', 'spiece.model', 'added_tokens.json']))
            assets[component + '_transformer'] = dict(model=model, path=str(snapshot), revision=snapshot.name)
        write(root / (language + '.json'), assets)
        print('Ready pretrained resources: ' + language, flush=True)


if __name__ == '__main__':
    main()
