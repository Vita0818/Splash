"""Offline file catalog for the Ternion/Splash 1.7.3 portable engine.

`ready` means the catalog found a candidate and all required local files,
not that the native engine has validated the checkpoint or memory.
This module never imports engine code, writes installation state, launches a
process or contacts the Hub. Keep the static layout signatures in sync with
runtime/model/ModelDescriptor.mm and install/{families,gguf,local,upstream}.py.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct

# Family signatures: (text model type, width, loaded layers, padded vocabulary).
_FAMILIES = {
    ('qwen3_5_text', 5120, 64, 248320): ('Qwen3.8-27B', 'Qwen3.8-27B', 248070),
    ('qwen3_5_moe_text', 2048, 40, 248320): ('Qwen3.6-35B-A3B', 'Qwen3.6-35B-A3B', 248077),
    ('qwen3_5_moe_text', 3072, 48, 248320): ('Qwen3.5-122B-A10B', 'Ornith-1.5-122B', 248077),
    ('qwen4_exp_text', 2560, 48, 248320): ('Qwen3.8-Flash-Next', 'Qwen3.8-Flash-Next', 248077),
    ('flint', 2048, 49, 150144): ('Flint', 'Flint', range(150019, 150144)),
    ('inkling2_loop_text', 2304, 48, 201024): ('Inkling-2-Mini', 'Inkling-2-Mini', 200056),
}
_ARCH = {'qwen35': 'qwen3_5_text', 'qwen35moe': 'qwen3_5_moe_text',
         'qwen4exp': 'qwen4_exp_text', 'flint': 'flint',
         'inkling2': 'inkling2_loop_text', 'inkling2_loop': 'inkling2_loop_text'}
_SPLIT = re.compile(r'(.+)-(\d{5})-of-(\d{5})\.gguf\Z')
_COMMIT = re.compile(r'[0-9a-f]{40}\Z')
_TOWER = ('vision_tower.', 'model.visual.', 'model.vision_tower.')
_SF_DATALESS = 0x40000000  # Darwin's flag for a file whose data is not local.
_SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f',
           7: '?', 10: 'Q', 11: 'q', 12: 'd'}
_FLOAT = {0, 1, 30}
# Projector precision preference follows the local installer's model families.
_PROJECTOR_PRECISIONS = (30, 0, 1, 8)  # BF16, F32, F16, Q8_0
# ggml block width and bytes, also used to reject header-only copies.
_STORAGE = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20),
            6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84),
            11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
            16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50),
            20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136),
            29: (256, 56), 30: (1, 2), 39: (32, 17), 40: (64, 36)}


def _dict(value):
    return value if isinstance(value, dict) else {}


def _json_stream(stream, limit):
    data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError('JSON exceeds size limit')
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError('expected a JSON object')
    return value


def _json(path):
    with _open_local(path) as stream:
        return _json_stream(stream, 32 * 1024 * 1024)


def _open_local(path):
    if getattr(path.stat(), 'st_flags', 0) & _SF_DATALESS:
        raise ValueError('file is not available locally')
    return path.open('rb')


def _gguf(path):
    """Read bounded GGUF v3 metadata and tensor descriptors, no payload."""
    with _open_local(path) as stream:
        size = os.fstat(stream.fileno()).st_size
        end = min(size, 128 * 1024 * 1024)

        def take(n, keep=True):
            if n > end - stream.tell():
                raise ValueError('truncated or oversized GGUF header')
            if not keep:
                stream.seek(n, os.SEEK_CUR)
                return None
            data = stream.read(n)
            if len(data) != n:
                raise ValueError('truncated GGUF header')
            return data

        def num(fmt):
            return struct.unpack('<' + fmt, take(struct.calcsize('<' + fmt)))[0]

        def text(keep=True):
            data = take(num('Q'), keep)
            return data.decode('utf-8') if keep else None

        if take(4) != b'GGUF' or num('I') != 3:
            raise ValueError('expected little-endian GGUF v3')
        tensor_count, fields = num('Q'), num('Q')
        if tensor_count > 16384 or fields > 16384:
            raise ValueError('too many GGUF metadata fields')
        meta, seen = {}, set()
        for _ in range(fields):
            key, kind = text(), num('I')
            if key in seen:
                raise ValueError('duplicate GGUF metadata key')
            seen.add(key)
            if kind == 9:
                element, count = num('I'), num('Q')
                if count > 1_000_000:
                    raise ValueError('oversized GGUF array')
                if element == 8:
                    for _ in range(count):
                        text(False)
                elif element in _SCALAR:
                    take(count * struct.calcsize('<' + _SCALAR[element]), False)
                else:
                    raise ValueError('unsupported GGUF array type')
                if key == 'tokenizer.ggml.tokens' and element == 8:
                    meta[key] = count
            elif kind == 8:
                meta[key] = text()
            elif kind in _SCALAR:
                meta[key] = num(_SCALAR[kind])
            else:
                raise ValueError('unsupported GGUF metadata type')
        tensors, names = [], set()
        for _ in range(tensor_count):
            name, rank = text(), num('I')
            if not 1 <= rank <= 4 or name in names:
                raise ValueError('invalid GGUF tensor descriptor')
            names.add(name)
            shape = tuple(num('Q') for _ in range(rank))
            kind, offset = num('I'), num('Q')
            if not all(shape):
                raise ValueError('invalid GGUF tensor extent')
            tensors.append((name, kind, shape, offset))
        alignment = meta.get('general.alignment', 32)
        if type(alignment) is not int or not 1 <= alignment <= 1 << 20 or alignment & (alignment - 1):
            raise ValueError('invalid GGUF alignment')
        data = (stream.tell() + alignment - 1) // alignment * alignment
        complete = bool(tensors)
        for _, kind, shape, offset in tensors:
            block, length = _STORAGE.get(kind, (0, 0))
            span = (math.prod(shape) * length + block - 1) // block if block else 1
            if offset % alignment or data + offset + span > size:
                complete = False
                break
    return meta, tensors, complete


def _checkpoint(path):
    """Resolve the installer's root-only safetensors index/single-file names."""
    index = path / 'model.safetensors.index.json'
    if index.is_file():
        mapping = _json(index).get('weight_map')
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError('invalid safetensors index')
        if any(not isinstance(n, str) or '/' in n or '\\' in n or not n.endswith('.safetensors')
               for n in mapping.values()):
            raise ValueError('unsupported safetensors shard path')
        shards = set(mapping.values())
    else:
        mapping, shards = {}, {'model.safetensors'}
    indexed = {name: [] for name in shards}
    for key, name in mapping.items():
        indexed[name].append(key)
    for name in sorted(shards):
        file = path / name
        if not file.is_file():
            raise ValueError(f'missing checkpoint file {name}')
        with _open_local(file) as stream:
            n = int.from_bytes(stream.read(8), 'little')
            if not 2 <= n <= 100_000_000 or n >= os.fstat(stream.fileno()).st_size - 8:
                raise ValueError(f'invalid or truncated safetensors file {name}')
            header = json.loads(stream.read(n))
            if not isinstance(header, dict) or not (header.keys() - {'__metadata__'}):
                raise ValueError(f'empty safetensors checkpoint {name}')
            available = os.fstat(stream.fileno()).st_size - 8 - n
            for key, entry in header.items():
                if key == '__metadata__':
                    continue
                bounds = _dict(entry).get('data_offsets')
                if not (isinstance(bounds, list) and len(bounds) == 2 and
                        all(type(x) is int for x in bounds) and 0 <= bounds[0] <= bounds[1] <= available):
                    raise ValueError(f'invalid or truncated safetensors payload {name}')
                if not mapping:
                    continue
                if key in mapping and mapping[key] != name:
                    raise ValueError(f'safetensors shard index disagrees with {name}')
            if mapping and any(key not in header for key in indexed[name]):
                raise ValueError(f'safetensors shard index disagrees with {name}')
            if not mapping:
                return set(header) - {'__metadata__'}
    return set(mapping)


def _mlx_quantization(config):
    quant = config.get('quantization')
    if isinstance(quant, dict):
        def supported(entry, module=False):
            mode = entry.get('mode', 'affine')
            bits_default = 8 if mode == 'mxfp8' else 4
            group_default = 64 if mode == 'affine' else 16 if mode == 'nvfp4' else 32
            bits = entry.get('bits', bits_default if module else None)
            group = entry.get('group_size', group_default if module else None)
            if type(bits) is not int or type(group) is not int:
                return False
            if mode == 'affine':
                return bits in (2, 3, 4, 5, 6, 8) and group in (32, 64, 128)
            return mode in ('mxfp4', 'mxfp8', 'nvfp4') and (bits, group) == (bits_default, group_default)

        return supported(quant) and all(supported(entry, True) for entry in quant.values()
                                        if isinstance(entry, dict))
    return _dict(config.get('quantization_config')).get('quant_method') in ('modelopt', 'compressed-tensors')


def _inkling_applications(weight_layers, start, end, passes):
    if (all(type(n) is int for n in (weight_layers, start, end, passes)) and
            weight_layers == 24 and 0 <= start < end <= weight_layers and passes >= 1):
        return weight_layers + (end - start) * (passes - 1)
    return None


def _mlx_signature(text):
    kind, width, layers, vocab = (text.get(k) for k in
                                  ('model_type', 'hidden_size', 'num_hidden_layers', 'vocab_size'))
    if kind == 'inkling2_loop_text':
        loop = _dict(text.get('loop_config'))
        layers = _inkling_applications(layers, loop.get('core_start'), loop.get('core_end'), loop.get('num_passes'))
    return kind, width, layers, vocab


def _gguf_signature(meta, arch):
    layers = meta.get(arch + '.block_count')
    mtp = meta.get(arch + '.nextn_predict_layers', 0)
    loaded = layers - mtp if type(layers) is int and type(mtp) is int and 0 <= mtp < layers else None
    vocab = meta.get('tokenizer.ggml.tokens')
    if arch in ('inkling2', 'inkling2_loop'):
        keys = (('loop.core_start', 'loop.core_end', 'num_loops') if arch == 'inkling2'
                else ('loop.start', 'loop.end', 'loop.count'))
        start, end, passes = (meta.get(arch + '.' + key) for key in keys)
        if arch == 'inkling2' and all(type(n) is int for n in (loaded, start, end, passes)):
            loaded -= (end - start) * (passes - 1)
        loaded = _inkling_applications(loaded, start, end, passes)
        if vocab != 200058 or meta.get(arch + '.vocab_size_unpadded') != vocab:
            loaded = None
        vocab = meta.get(arch + '.vocab_size')
    return _ARCH[arch], meta.get(arch + '.embedding_length'), loaded, vocab


def _family(signature):
    # Malformed config values must not cause an unhashable lookup.
    if isinstance(signature[0], str) and all(type(n) is int for n in signature[1:]):
        return _FAMILIES.get(signature)
    return None


def _draft_matches(config, signature, family):
    _, width, layers, vocab = signature
    name, _, mask = family
    flash = _dict(config.get('dflash_config'))
    token = flash.get('mask_token_id')
    ids = flash.get('target_layer_ids')
    rope = _dict(config.get('rope_parameters'))
    final = name == 'Inkling-2-Mini'
    return (
        config.get('architectures') == ['DFlash2DraftModel']
        and config.get('hidden_size') == width and config.get('vocab_size') == vocab
        and config.get('num_target_layers', layers) == layers
        and type(token) is int and (token in mask if isinstance(mask, range) else token == mask)
        and isinstance(ids, list) and 1 <= len(ids) <= 8
        and all(type(i) is int and 0 <= i < layers + int(final) for i in ids)
        and ids == sorted(set(ids))
        and flash.get('capture_final_norm', ids[-1] == layers) is (ids[-1] == layers)
        and flash.get('target_hidden_reduction', 'stream_mean' if name == 'Qwen3.8-Flash-Next' else 'none')
        == ('stream_mean' if name == 'Qwen3.8-Flash-Next' else 'none')
        and (not final or flash.get('final_logit_softcapping') == 30
             and flash.get('selector_softcap_mode') == 'after_correction')
        and all(config.get(k) == v for k, v in {
            'num_attention_heads': 32, 'num_key_value_heads': 8, 'head_dim': 128,
            'sliding_window': 2048, 'rms_norm_eps': 1e-6, 'hidden_act': 'silu'}.items())
        and all(config.get(k) is False for k in ('is_causal', 'attention_bias', 'tie_word_embeddings'))
        and all(flash.get(k) == v for k, v in {'conv_group_size': 16, 'conv_kernel_size': 2,
                                             'selector_rank': 256, 'selector_top_k': 16}.items())
        and type(flash.get('block_size')) is int and flash['block_size'] >= 8
        and rope.get('rope_type') == 'default'
    )


def _cache_roots(engine):
    cache = os.environ.get('HF_HUB_CACHE') or os.environ.get('HUGGINGFACE_HUB_CACHE')
    home = os.environ.get('HF_HOME') or str(Path(os.environ.get('XDG_CACHE_HOME') or '~/.cache') / 'huggingface')
    roots = [Path(cache or str(Path(home) / 'hub')).expanduser()]
    if engine is not None:
        roots.extend((engine / 'hub', engine / 'huggingface' / 'hub'))
    return roots


def _cached_drafts(roots):
    for cache in roots:
        for _, publisher, _ in _FAMILIES.values():
            repo = cache / f'models--incoai--{publisher}-DFlash2'
            ref = repo / 'refs' / 'main'
            try:
                with _open_local(ref) as stream:
                    commit = stream.read(128).decode('utf-8').strip()
                if _COMMIT.fullmatch(commit):
                    yield repo / 'snapshots' / commit
            except (OSError, ValueError):
                continue


def _walk(root, onerror):
    """Walk real directories; allow directory links without looping or duplicate walks."""
    seen = set()
    for directory, dirs, files in os.walk(root, onerror=onerror, followlinks=True):
        path = Path(directory)
        try:
            stat = path.stat()
        except OSError as exc:
            onerror(exc)
            dirs.clear()
            continue
        identity = stat.st_dev, stat.st_ino
        if identity in seen:
            dirs.clear()
            continue
        seen.add(identity)
        # Include hidden cache trees but not hidden worktrees or Hub blob stores.
        dirs[:] = sorted((d for d in dirs if d == '.cache' or not d.startswith('.')),
                         key=lambda d: ((path / d).is_symlink(), d.casefold(), d))
        if path.name.startswith('models--'):
            dirs[:] = [d for d in dirs if d == 'snapshots']
        yield path, sorted(files)


def _absolute(path):
    return Path(os.path.abspath(Path(path).expanduser()))


def _id(path, kind):
    stem = path.stem if kind == 'gguf' else path.name
    slug = re.sub('[^a-z0-9]+', '-', stem.lower()).strip('-')[:65].rstrip('-') or 'model'
    digest = hashlib.sha256(os.fsencode(path)).hexdigest()[:16]
    return f'local/{slug}-{digest}'


def _distance(a, b):
    common = Path(os.path.commonpath((a, b)))
    return len(a.parts) + len(b.parts) - 2 * len(common.parts)


def _projector_info(meta, tensors):
    if meta.get('clip.vision.projector_type') == 'inkling2v':
        kind = 'inkling2v'
    elif meta.get('clip.projector_type') == 'qwen3vl_merger':
        kind = 'qwen3vl_merger'
    else:
        return None
    width = meta.get('clip.vision.projection_dim')
    types = {dtype for _, dtype, _, _ in tensors}
    supported = _PROJECTOR_PRECISIONS if kind == 'inkling2v' else _PROJECTOR_PRECISIONS[:-1]
    if type(width) is not int or width <= 0 or not types or not types.issubset(supported):
        return None
    precision = next(dtype for dtype in (8, 1, 30, 0) if dtype in types)
    return kind, width, _PROJECTOR_PRECISIONS.index(precision)


def _closest_projector(target, family, width, projectors):
    kind = 'inkling2v' if family == 'Inkling-2-Mini' else 'qwen3vl_merger'
    compatible = ((path, precision) for path, (tag, output, precision) in projectors.items()
                  if tag == kind and output == width)
    best = min(compatible, key=lambda item: (_distance(target.parent, item[0].parent), item[1], str(item[0])),
               default=None)
    return str(best[0]) if best else None


def scan(root, engine_root):
    """Return the local models and matching draft paths needed to start them."""
    notes, rows, drafts, targets = [], [], {}, []
    projectors = {}
    root = _absolute(root)
    engine = _absolute(engine_root) if engine_root is not None else None
    if engine is not None and engine.is_file():
        engine = engine.parent
    if engine is not None and engine.name == 'engine' and (engine.parent / 'install/local.py').is_file():
        engine = engine.parent
    if engine is not None and not (engine / 'install/local.py').is_file():
        if (engine / 'build/portable/install/local.py').is_file():
            engine /= 'build/portable'
        else:
            notes.append(f'Portable installer not found at {engine}; using the Ternion/Splash 1.7.3 layout rules.')
    if not root.is_dir():
        return {'models': [], 'notes': [*notes, f'Model folder is unavailable: {root}']}

    def draft_at(path, config=None):
        if path not in drafts:
            config = _json(path / 'config.json') if config is None else config
            if config.get('architectures') == ['DFlash2DraftModel']:
                _checkpoint(path)
                drafts[path] = config

    def error(path, exc):
        notes.append(f'{path}: {exc}')

    for folder, files in _walk(root, lambda exc: notes.append(str(exc))):
        file_set = set(files)
        if 'config.json' in file_set and ('model.safetensors.index.json' in file_set or
                                         any(n.endswith('.safetensors') for n in files)):
            try:
                config = _json(folder / 'config.json')
                if config.get('architectures') == ['DFlash2DraftModel']:
                    draft_at(folder, config)
                else:
                    text = config if config.get('model_type') == 'flint' else _dict(config.get('text_config'))
                    sig = _mlx_signature(text)
                    if (family := _family(sig)) is not None:
                        issue = ''
                        try:
                            missing = [n for n in ('tokenizer.json', 'tokenizer_config.json')
                                       if not (folder / n).is_file() or (folder / n).stat().st_size == 0]
                            if missing:
                                raise ValueError('missing or empty ' + ', '.join(missing))
                            if not _mlx_quantization(config):
                                raise ValueError('no supported checkpoint quantization declared')
                            tensors = _checkpoint(folder)
                            if not any(not key.startswith(_TOWER) for key in tensors):
                                raise ValueError('checkpoint has no text tensors')
                        except (OSError, ValueError, RecursionError) as exc:
                            issue = str(exc)
                        targets.append((folder, folder.name, 'mlx', sig, family, issue))
                    else:
                        error(folder, 'unsupported MLX model layout')
            except (OSError, ValueError, RecursionError) as exc:
                error(folder, exc)

        groups = {}
        for name in files:
            if name.endswith('.gguf'):
                split = _SPLIT.fullmatch(name)
                key = (split[1], int(split[3])) if split else (name[:-5], None)
                groups.setdefault(key, []).append(name)
        for (stem, count), names in groups.items():
            path = folder / names[0]
            try:
                if not path.is_file():
                    raise ValueError('GGUF file is unavailable')
                meta, tensors, complete = _gguf(path)
                arch = meta.get('general.architecture')
                if arch == 'clip':
                    if count is None and complete and meta.get('split.count', 1) == 1:
                        if (projector := _projector_info(meta, tensors)) is not None:
                            projectors[path] = projector
                    continue
                if arch not in _ARCH:
                    error(path, f'unsupported GGUF architecture {arch!r}')
                    continue
                sig = _gguf_signature(meta, arch)
                family = _family(sig)
                if family is None:
                    error(path, 'unsupported GGUF model layout')
                    continue
                issue = ''
                try:
                    parts = [(meta, tensors, complete)]
                    if count is not None:
                        if not 1 <= count <= 16384 or len(names) != count or any(
                            n != f'{stem}-{i:05d}-of-{count:05d}.gguf' for i, n in enumerate(names, 1)
                        ):
                            raise ValueError(f'incomplete split GGUF ({len(names)}/{count} parts)')
                        parts.extend(_gguf(folder / name) for name in names[1:])
                        total = sum(len(ts) for _, ts, _ in parts)
                        if any(m.get('split.no') != i or m.get('split.count') != count or
                               m.get('split.tensors.count') != total for i, (m, _, _) in enumerate(parts)):
                            raise ValueError('split GGUF metadata disagrees with the shard set')
                    elif meta.get('split.count', 1) != 1:
                        raise ValueError('split GGUF requires canonical shard filenames')
                    if not all(whole for _, _, whole in parts):
                        raise ValueError('GGUF tensor payload is missing or truncated')
                    fp = nonfp = 0
                    for _, table, _ in parts:
                        for _, kind, shape, _ in table:
                            if kind in _FLOAT:
                                fp += math.prod(shape)
                            else:
                                nonfp += math.prod(shape)
                    if fp > nonfp or not nonfp:
                        raise ValueError('Ternion requires a quantized GGUF target')
                    profile = ('flint' if arch == 'flint' else
                               'inkling2' if arch.startswith('inkling2') else 'qwen35')
                    if meta.get('tokenizer.ggml.model') != 'gpt2' or meta.get('tokenizer.ggml.pre') != profile:
                        raise ValueError(f'unsupported GGUF tokenizer (expected gpt2/{profile})')
                except (OSError, ValueError) as exc:
                    issue = str(exc)
                targets.append((path, stem, 'gguf', sig, family, issue))
            except (OSError, ValueError) as exc:
                error(path, exc)

    cached = set(_cached_drafts([*_cache_roots(engine), root, root / 'hub', root / 'huggingface' / 'hub']))
    for path in sorted(cached):
        try:
            draft_at(path)
        except (OSError, ValueError, RecursionError) as exc:
            error(path, exc)

    for path, name, kind, sig, family, issue in targets:
        label, publisher, _ = family
        matching = sorted((p for p, c in drafts.items() if _draft_matches(c, sig, family)),
                          key=lambda p: (p in cached, _distance(path, p), str(p)))
        reasons = [issue] if issue else []
        if not matching:
            reasons.append(f'No compatible local DFlash2 draft (incoai/{publisher}-DFlash2).')
        mmproj = None
        if kind == 'gguf' and label != 'Flint':
            mmproj = _closest_projector(path, label, sig[1], projectors)
            if not mmproj:
                reasons.append('No compatible local GGUF vision projector. Starts in text-only mode.')
        row = dict(id=_id(path, kind), name=name, family=label, path=str(path), kind=kind,
                   draft=str(matching[0]) if matching else None, mmproj=mmproj,
                   ready=not issue and bool(matching), note=' '.join(reasons))
        rows.append(row)
    if not rows:
        notes.append('No supported Ternion models found in this folder.')
    return {'models': sorted(rows, key=lambda row: (row['name'].casefold(), row['path'])),
            'notes': list(dict.fromkeys(notes))}
