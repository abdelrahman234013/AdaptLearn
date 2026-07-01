"""
Load a saved FoLiBi (replace) checkpoint for inference.

Usage:
    python load_folibi_model.py --checkpoint saved_models/statics_akt_cid_folibireplace_fold3_auc0.8312.pt

After running run_statics_comparison.py, check the printed "BEST SAVED MODEL" section
for the exact checkpoint filename to use here.
"""

import torch
import json
import argparse
import numpy as np
import akt as akt_module
from akt import AKT
from utils import load_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_folibi_for_inference(checkpoint_path):
    """
    Load a saved FoLiBi (replace) model ready for inference.
    Returns: (model, config)
    """
    # Load config saved alongside the checkpoint
    config_path = checkpoint_path.replace('.pt', '_config.json')
    with open(config_path, 'r') as f:
        config = json.load(f)

    print(f"Loading model from: {checkpoint_path}")
    print(f"Config: {json.dumps(config, indent=2)}")

    # Set FoLiBi flags BEFORE constructing the model
    akt_module.USE_FOLIBI = bool(config['use_folibi'])
    akt_module.FOLIBI_MODE = config['folibi_mode']
    print(f"\nFoLiBi active : {akt_module.USE_FOLIBI}")
    print(f"FoLiBi mode   : {akt_module.FOLIBI_MODE}")

    # Reconstruct model with saved config
    model = AKT(
        n_question  = config['n_question'],
        n_pid       = config['n_pid'],
        d_model     = config['d_model'],
        n_blocks    = config['n_block'],
        kq_same     = config['kq_same'],
        dropout     = config['dropout'],
        model_type  = config['model'].split('_')[0],   # 'akt'
        final_fc_dim= config['final_fc_dim'],
        n_heads     = config['n_head'],
        d_ff        = config['d_ff'],
        l2          = config['l2'],
    ).to(device)

    # Load weights
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"\nModel loaded successfully on {device}")
    print(f"Trained fold  : {config['fold']}")
    print(f"Best epoch    : {config['best_epoch']}")
    print(f"Test AUC      : {config['test_auc']:.4f}")

    return model, config


def predict(model, q_data, qa_data, n_question, seqlen=200, batch_size=24):
    """
    Run inference on new data.

    Args:
        model     : loaded AKT model (from load_folibi_for_inference)
        q_data    : np.array shape (N, seqlen) — question IDs (1-indexed)
        qa_data   : np.array shape (N, seqlen) — question+answer encoding
        n_question: number of questions in the dataset (1223 for Statics2011)
        seqlen    : sequence length (200)
        batch_size: inference batch size

    Returns:
        preds : np.array of sigmoid probabilities, shape (N * seqlen,)
                filtered to non-padding positions
    """
    import math
    model.eval()
    q_data  = q_data.T   # (seqlen, N)
    qa_data = qa_data.T  # (seqlen, N)
    N = q_data.shape[1]
    num_batches = int(math.ceil(N / batch_size))

    all_preds = []
    with torch.no_grad():
        for idx in range(num_batches):
            q_b  = np.transpose(q_data[:,  idx*batch_size:(idx+1)*batch_size])
            qa_b = np.transpose(qa_data[:, idx*batch_size:(idx+1)*batch_size])

            input_q  = torch.from_numpy(q_b).long().to(device)
            input_qa = torch.from_numpy(qa_b).long().to(device)

            # Build target mask from qa_data (padding = 0)
            target = (qa_b - 1) / n_question
            target_1 = np.floor(target)
            target_t = torch.from_numpy(target_1).float().to(device)

            _, pred, _ = model(input_q, input_qa, target_t)
            pred_np = pred.cpu().numpy()

            target_flat = target_1.reshape(-1)
            nopad = np.flatnonzero(target_flat >= -0.9).tolist()
            all_preds.append(pred_np[nopad])

    return np.concatenate(all_preds, axis=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Load FoLiBi model for inference')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to the .pt checkpoint file in saved_models/')
    args = parser.parse_args()

    model, config = load_folibi_for_inference(args.checkpoint)

    print("\n" + "="*60)
    print("Model is ready for inference.")
    print("Import load_folibi_for_inference() into your own script,")
    print("or use the predict() function above.")
    print("="*60)
