"""Resolve each corpus's fixed pretrained representation profile."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILES = ROOT / 'configs/representations.json'


def load_profile(file, dataset):
    profile = json.loads(file.read_text())[dataset]
    if not profile.get('bert_model') or not profile.get('pretrain'):
        raise ValueError(f'Pretrained BERT and word vectors are required for {dataset}')
    if bool(profile.get('charlm_forward_file')) != bool(profile.get('charlm_backward_file')):
        raise ValueError(f'Provide both character-model files for {dataset}')
    return profile


def resource_files(profile, resources_dir, download=False):
    language = profile['lang']
    defaults = {'pretrain': resources_dir / language / 'pretrain' / (profile['pretrain'] + '.pt')}
    if profile.get('charlm'):
        for direction in ('forward', 'backward'):
            defaults[direction + '_charlm'] = resources_dir / language / (direction + '_charlm') / (profile['charlm'] + '.pt')
    for name, option in (('pretrain', 'pretrain_file'), ('forward_charlm', 'charlm_forward_file'),
                         ('backward_charlm', 'charlm_backward_file')):
        if profile.get(option):
            file = Path(profile[option]).expanduser()
            defaults[name] = file.resolve() if file.is_absolute() else (ROOT / file).resolve()
    if not download:
        return defaults
    from stanza.utils.training.common import find_charlm_file, find_wordvec_pretrain
    result = {}
    for name, file in defaults.items():
        custom = 'pretrain_file' if name == 'pretrain' else 'charlm_' + name.split('_')[0] + '_file'
        if file.is_file():
            result[name] = file
        elif profile.get(custom):
            raise FileNotFoundError(file)
        elif name == 'pretrain':
            result[name] = Path(find_wordvec_pretrain(language, {language: profile['pretrain']},
                                                     model_dir=str(resources_dir)))
        else:
            result[name] = Path(find_charlm_file(name.split('_')[0], language, profile['charlm'],
                                               model_dir=str(resources_dir)))
    return result


def resource_arguments(files):
    options = {'pretrain': '--wordvec_pretrain_file', 'forward_charlm': '--charlm_forward_file',
               'backward_charlm': '--charlm_backward_file'}
    arguments = []
    for name, file in files.items():
        arguments.extend((options[name], str(file)))
    return arguments
