"""Read saved Fast-RUA turns, keeping the submitted JPEGs and their observation IDs."""
import ast
import base64
from functools import lru_cache
import json
from pathlib import Path
import re
from uuid import uuid4

PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / 'runs'
CAMERAS = ('over_shoulder', 'wrist')


def run_path(name):
    if not isinstance(name, str) or not re.fullmatch(r'[\w-]{1,160}', name):
        raise ValueError('实验编号无效')
    folder = RUNS / name
    if folder.is_symlink() or not folder.is_dir():
        raise FileNotFoundError(name)
    return folder


def save(path, value):
    temp = path.with_name('.' + uuid4().hex)
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load(path, default=None):
    try:
        return json.loads(path.read_bytes())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def process_identity(pid):
    # A PID alone may be reused after a crash or reboot.
    try:
        fields = Path(f'/proc/{int(pid)}/stat').read_text().rsplit(')', 1)[1].split()
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        return None if fields[0] == 'Z' else f'{boot}/{fields[19]}'
    except (FileNotFoundError, ProcessLookupError, IndexError, ValueError, TypeError):
        return None


def summary(folder):
    session = load(folder/'session.json', {})
    result = load(folder/'result.json', {})
    status = result.get('status') or session.get('status','unknown')
    if status == 'running' and session.get('supervisor_identity'):
        if process_identity(session.get('supervisor_pid')) != session['supervisor_identity']:
            status = 'interrupted'
    return dict(id=folder.name, task=result.get('task') or session.get('task', ''),
                mode=result.get('mode') or session.get('mode', 'check'),
                status=status)


def list_runs():
    folders = (p for p in RUNS.iterdir() if p.is_dir() and not p.is_symlink()
               and ((p/'events.jsonl').exists() or (p/'session.json').exists()))
    return [summary(p) for p in sorted(folders, reverse=True)]


@lru_cache(maxsize=12)
def _inputs(path, version):
    request = json.loads(path.read_bytes())
    images = []
    for msg in request['messages']:
        if not isinstance(msg['content'], list):
            continue
        label = ''
        for item in msg['content']:
            if item['type'] == 'text':
                label = item['text']
            elif item['type'] == 'image_url':
                images.append((label, item['image_url']['url']))
    return images


def inputs(path):
    # Bound the archive cache by turns. Image payloads are loaded only on turn selection.
    return _inputs(path, path.stat().st_mtime_ns)


def input_image(folder, turn, index):
    images = inputs(folder/f'turn-{turn:02d}-request.json')
    if not 0 <= index < len(images):
        raise ValueError('图像编号无效')
    data = images[index][1]
    if not data.startswith('data:image/jpeg;base64,'):
        raise ValueError('无法识别图片格式')
    return base64.b64decode(data.split(',', 1)[1], validate=True)


def event_groups(folder):
    groups = {}
    path = folder/'events.jsonl'
    if path.exists():
        turn = 0
        for line in path.read_bytes().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # The CLI may be appending the current line.
            if event.get('kind') == 'model_turn':
                turn = event['turn']
            groups.setdefault(turn, []).append(event)
    return groups


def legacy_observations(groups, turn):
    # Legacy runners attach their initial pair and then each successful look() in order.
    ids = [1, 1]
    for n in range(1, turn):
        for event in groups.get(n, []):
            if event.get('kind') == 'robot_result' and event.get('name') == 'look':
                try:
                    value = ast.literal_eval(event['result'])
                    ids.extend([int(value['observation'])] * int(value['pictures_attached']))
                except (SyntaxError, ValueError, TypeError, KeyError):
                    return []
    return ids[-16:]


def detail(folder, number):
    groups = event_groups(folder)
    turns = sorted(int(p.name.split('-')[1]) for p in folder.glob('turn-*-request.json'))
    chosen = number or (turns[-1] if turns else 0)
    record = summary(folder)
    result = load(folder/'result.json', {})
    session = load(folder/'session.json', {})
    record.update(turns=turns, selected=chosen, result=result, session=session,
                  review=load(folder/'review.json', {}), images=[], events=[], reply=None,
                  actions=result.get('completed_motion_calls',
                      sum(e.get('kind') in ('gripper_complete','motion_complete') for g in groups.values() for e in g)))
    if chosen in turns:
        prefix = f'turn-{chosen:02d}-'
        submitted = inputs(folder/(prefix+'request.json'))
        obs = load(folder/(prefix+'inputs.json'))
        if obs is None:
            obs = legacy_observations(groups, chosen)
        if len(obs) != len(submitted):
            obs = [None] * len(submitted)
        record['images'] = [dict(index=i, label=label, camera=label.split(' ')[0], observation=obs[i])
                            for i, (label, _) in enumerate(submitted)]
        record['reply'] = load(folder/(prefix+'response.json'))
    record['events'] = groups.get(chosen, [])
    transcript = folder/'console.log'
    if transcript.is_file():
        with transcript.open('rb') as stream:
            stream.seek(max(0, transcript.stat().st_size - 12000))
            record['console'] = stream.read().decode(errors='replace')
    return record
