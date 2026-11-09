"""Run only in movebench2; imports the frozen experiment, never the current sandbox."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--train-dataset', type=Path, required=True)
    parser.add_argument('--evaluation-dataset', type=Path, required=True)
    parser.add_argument('--validation-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    source = args.source.resolve()
    hashes = json.loads((source.parent / 'source-hashes.json').read_text())
    for name, digest in hashes.items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'frozen source changed: {name}')
    sys.path.insert(0, str(source))
    from steppy.data import collate_step_sequences, load_evaluation_dataset, load_training_dataset
    from steppy.metrics import grid_energy_scores
    from steppy.taxonomy import TaxonomyVocabulary
    from steppy.training import build_model, forward_batch, timescale_args
    from validate import fixed_validation_subset
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = dict(checkpoint['config'])
    config.update(train_dataset=str(args.train_dataset.resolve()), evaluation_dataset=str(args.evaluation_dataset.resolve()))
    config['taxonomy_csv'] = str(source / 'taxonomy_mappings.csv')
    taxonomy = TaxonomyVocabulary.from_dict(checkpoint['taxonomy'])
    base = SimpleNamespace(**config)
    model = build_model(SimpleNamespace(output_hw=(101, 101)), taxonomy, base, torch.device(args.device))
    model.load_state_dict(checkpoint['ema_model'], strict=True)
    model.eval()
    fixture = {'reference_checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
               'source_hashes':hashes, 'device':args.device, 'evaluations':[], 'training':{}}
    manifest = json.loads(args.validation_manifest.read_text())
    for horizon in ('1h', '12h', '1d', '7d'):
        for split in ('test_temporal', 'test_individual'):
            dataset = load_evaluation_dataset(timescale_args(base, horizon), taxonomy, split)
            samples = manifest['timescales'][horizon][split]['samples']
            subset = fixed_validation_subset(dataset, samples)
            lengths = []
            for index in subset.indices:
                source_idx, row = dataset._source_and_row(index)
                s = dataset.sources[source_idx]
                lengths.append(min(512, row - int(s.individual_starts[row]) + 1))
            shortest = min(range(len(samples)), key=lambda i:lengths[i])
            longest = max(range(len(samples)), key=lambda i:lengths[i])
            different = next(i for i,s in enumerate(samples) if s['study_id'] != samples[longest]['study_id'] and i != shortest)
            selected = list(dict.fromkeys((shortest, longest, different)))
            batch = collate_step_sequences([subset[i] for i in selected])
            with torch.inference_mode():
                result = forward_batch(model, batch, torch.device(args.device), use_amp=args.device == 'cuda', loss_last_n=1)
                logits = result['loss_logits']
                probs = logits.double().softmax(-1).reshape(-1, 101, 101)
                energy = grid_energy_scores(probs, batch['target_xy_m'].to(args.device), batch['scale_features'].exp().squeeze(-1).to(args.device))
                nll = -logits.double().log_softmax(-1).gather(1, batch['target_loc_rowmajor'].to(args.device)).squeeze(1)
            fixture['evaluations'].append({'horizon':horizon, 'split':split, 'samples':[samples[i] for i in selected],
                                           'batch':batch, 'logits':logits.cpu(), 'energy':energy.cpu(), 'nll':nll.cpu()})
            print(horizon, split, [lengths[i] for i in selected], flush=True)
    if args.device == 'cpu':
        training = load_training_dataset(base, taxonomy)
        for step in (0, 1, 20000):
            fixture['training'][step] = training[step]
            print('training sample',step,flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(fixture, args.output)


if __name__ == '__main__':
    main()
