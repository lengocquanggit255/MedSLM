"""[POLO] Embedding pre-computation for local datasets (adint / pharmkg) with the ORIGINAL
text encoder (gte-large-en-v1.5, src/model/text_encoders/gte_large_en.py).

Difference from emb.py: emb.py stores one (q, entity, relation) embedding dict per sample, which
for PPR subgraphs of ~2000 entities is tens of GB.  Here every UNIQUE text is embedded once and
saved in a single fp16 table (data_files/<ds>/emb/gte-large-en-v1.5/global.pth); the retriever
dataset (src/dataset/retriever.py, patched) gathers the per-sample embeddings on access.

    python emb_local.py -d adint     (needs data from adapters/prepare_data.py)
"""
import json
import os

import torch
from tqdm import tqdm

from src.config.emb import load_yaml
from src.dataset.emb import EmbInferDataset


class LazyJsonl:
    """Line-indexed jsonl: len()/[i] like a list, but only one question (10k triples as strings!) is
    decoded at a time instead of holding the whole split in RAM."""
    def __init__(self, path):
        self.path, self.offsets, pos = path, [], 0
        with open(path, 'rb') as f:
            for line in f:
                if line.strip():
                    self.offsets.append(pos)
                pos += len(line)
        self.f = open(path, 'rb')

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, i):
        self.f.seek(self.offsets[i])
        return json.loads(self.f.readline())


def read_jsonl(path):
    return LazyJsonl(path)


@torch.no_grad()
def _embed(enc, texts):
    """Same computation as GTELargeEN.embed (CLS token, L2-normalised) with fp16 weights and the
    normalisation done in fp32."""
    batch = enc.tokenizer(texts, max_length=8192, padding=True, truncation=True,
                          return_tensors='pt').to(enc.device)
    out = enc.model(**batch).last_hidden_state[:, 0]
    return torch.nn.functional.normalize(out.float(), p=2, dim=1).cpu()


class _PlainGTE:
    """Same model/weights as GTELargeEN but without xformers (unpad_inputs / memory-efficient attention
    off) - used on machines where xformers does not match the installed torch."""
    def __init__(self, device):
        from transformers import AutoModel, AutoTokenizer
        path = 'Alibaba-NLP/gte-large-en-v1.5'
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path, trust_remote_code=True, unpad_inputs=False,
                                                use_memory_efficient_attention=False).to(device)


def make_encoders():
    try:
        import xformers  # noqa: F401
        from src.model.text_encoders import GTELargeEN as Enc
    except Exception:
        print('xformers unavailable -> plain attention (same model)')
        Enc = _PlainGTE
    n = max(torch.cuda.device_count(), 1)
    encs = []
    for i in range(n):  # one copy of the ORIGINAL encoder per visible GPU (Kaggle: 2 x T4)
        e = Enc(torch.device(f'cuda:{i}'))
        e.model.half().eval()
        encs.append(e)
    print(f'{n} GPU(s) used for embedding')
    return encs


def embed_unique(encs, texts, desc, batch=256):
    """Embeds unique texts, length-sorted (little padding), batches round-robin over all GPUs."""
    from concurrent.futures import ThreadPoolExecutor
    out = torch.zeros(len(texts), 1024, dtype=torch.float16)
    if not texts:
        return out
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    chunks = [order[i:i + batch] for i in range(0, len(order), batch)]

    def work(g):
        with torch.cuda.device(encs[g].device):  # CUDA current device is thread-local
            for c in tqdm(chunks[g::len(encs)], desc=f'{desc}@gpu{g}', position=g):
                out[c] = _embed(encs[g], [texts[i] for i in c]).half()
    with ThreadPoolExecutor(len(encs)) as ex:
        list(ex.map(work, range(len(encs))))
    return out


def main(args):
    config = load_yaml(f'configs/emb/gte-large-en-v1.5/{args.dataset}.yaml')
    torch.set_num_threads(config['env']['num_threads'])
    raw_dir = f'data_files/{args.dataset}/raw'
    save_dir = f'data_files/{args.dataset}/processed'
    os.makedirs(save_dir, exist_ok=True)
    with open(config['entity_identifier_file']) as f:
        entity_identifiers = set(l.strip() for l in f)

    sets = {
        'train': EmbInferDataset(read_jsonl(f'{raw_dir}/train.jsonl'), entity_identifiers,
                                 f'{save_dir}/train.pkl'),
        'val': EmbInferDataset(read_jsonl(f'{raw_dir}/validation.jsonl'), entity_identifiers,
                               f'{save_dir}/val.pkl'),
        'test': EmbInferDataset(read_jsonl(f'{raw_dir}/test.jsonl'), entity_identifiers,
                                f'{save_dir}/test.pkl', skip_no_topic=False, skip_no_ans=False),
    }
    ents, rels, qs = {}, {}, {}
    for ds in sets.values():
        for s in ds.processed_dict_list:
            for t in s['text_entity_list']:
                ents.setdefault(t, len(ents))
            for t in s['relation_list']:
                rels.setdefault(t, len(rels))
            qs[s['id']] = s['question']

    encoder = make_encoders()
    q_ids = list(qs)
    table = {
        'entity_index': ents, 'relation_index': rels, 'q_index': {i: j for j, i in enumerate(q_ids)},
        'entity_emb': embed_unique(encoder, list(ents), 'entities', batch=512),
        'relation_emb': embed_unique(encoder, list(rels), 'relations'),
        'q_emb': embed_unique(encoder, [qs[i] for i in q_ids], 'questions', batch=128),
    }
    out = f'data_files/{args.dataset}/emb/gte-large-en-v1.5'
    os.makedirs(out, exist_ok=True)
    torch.save(table, f'{out}/global.pth')
    print(f'saved {len(ents)} entities, {len(rels)} relations, {len(qs)} questions -> {out}/global.pth')


if __name__ == '__main__':
    from argparse import ArgumentParser
    p = ArgumentParser()
    p.add_argument('-d', '--dataset', required=True, choices=['adint', 'pharmkg'])
    main(p.parse_args())
