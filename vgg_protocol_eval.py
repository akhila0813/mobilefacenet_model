import os
import torch
import numpy as np
import cv2
import random
from torch.utils.data import DataLoader
from insightface.app import FaceAnalysis
from vgg_dataset import VGGFace2Dataset
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
from tqdm import tqdm
from collections import defaultdict

def collate_raw_batch(batch):
    return batch

class ManagerProtocolEvaluator:
    def __init__(self, model_name='buffalo_s', device='cpu'):
        print(f"Initializing MobileFaceNet (pack: {model_name}) on {device.upper()}...")
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if device == 'cuda' else ['CPUExecutionProvider']
        self.app = FaceAnalysis(name=model_name, providers=providers)
        self.app.prepare(ctx_id=0 if device == 'cuda' else -1)
        self.rec_model = self.app.models['recognition']
        print("Model loaded successfully.")

    def extract_embeddings(self, dataloader):
        print(f"Extracting embeddings for subset (1000 images)...")
        all_embeddings = []
        all_labels = []
        
        pbar = tqdm(dataloader, desc="Extracting Assets")
        for batch in pbar:
            for img, identity, rel_path in batch:
                try:
                    faces = self.app.get(img)
                    if len(faces) > 0:
                        feat = faces[0].embedding
                    else:
                        face_size = (112, 112)
                        resized = cv2.resize(img, face_size)
                        blob = cv2.dnn.blobFromImage(resized, 1.0/128.0, face_size, (127.5, 127.5, 127.5), swapRB=True)
                        input_name = self.rec_model.session.get_inputs()[0].name
                        feat = self.rec_model.session.run(None, {input_name: blob})[0][0]
                        feat = feat / (np.linalg.norm(feat) + 1e-6)
                        
                    all_embeddings.append(feat)
                    all_labels.append(identity)
                except Exception as e:
                    continue

        return np.vstack(all_embeddings), np.array(all_labels)

    def run_manager_protocol(self, embeddings, labels):
        print(f"\n--- Manager's Protocol (1 vs 999) ---")
        
        # 1. Normalize
        embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-6)
        
        # 2. Similarity Matrix (1000 x 1000)
        sim_matrix = np.dot(embeddings, embeddings.T)
        
        # 3. Leave-One-Out Logic
        # Mask the diagonal (don't compare image with itself)
        np.fill_diagonal(sim_matrix, -1.0)
        
        results = []
        hit_count = 0
        
        for i in range(len(embeddings)):
            probe_label = labels[i]
            scores = sim_matrix[i]
            
            # Sort indices by similarity
            sorted_indices = np.argsort(scores)[::-1]
            
            # Top 1 is our prediction
            best_match_idx = sorted_indices[0]
            best_match_label = labels[best_match_idx]
            best_match_sim = scores[best_match_idx]
            
            # Find the highest similarity for a DIFFERENT person (Rejected Match)
            # This is the "hardest" negative for this probe
            rejected_match_idx = -1
            rejected_match_sim = -1.0
            
            for idx in sorted_indices:
                if labels[idx] != probe_label:
                    rejected_match_idx = idx
                    rejected_match_sim = scores[idx]
                    break
            
            is_correct = (best_match_label == probe_label)
            gap = best_match_sim - rejected_match_sim
            
            results.append({
                'is_correct': is_correct,
                'probe_id': probe_label,
                'match_id': best_match_label,
                'best_sim': best_match_sim,
                'rejected_sim': rejected_match_sim,
                'gap': gap
            })
            
            if is_correct: hit_count += 1
            
        rank1_acc = hit_count / len(embeddings)
        avg_gap = np.mean([r['gap'] for r in results])
        
        print(f"Rank-1 Accuracy: {rank1_acc*100:.2f}%")
        print(f"Average Match/Reject Gap: {avg_gap:.4f}")
        
        # 4. Confusion Matrix (Binary: Match Correct vs Match Wrong)
        # Using a threshold of 0.5 as a baseline for the matrix
        threshold = 0.5 
        
        tp = 0 # Correct Identity & Sim >= Threshold
        fp = 0 # Wrong Identity & Sim >= Threshold
        tn = 0 # Wrong Identity & Sim < Threshold
        fn = 0 # Correct Identity & Sim < Threshold
        
        for res in results:
            if res['is_correct']:
                if res['best_sim'] >= threshold: tp += 1
                else: fn += 1
            else:
                if res['best_sim'] >= threshold: fp += 1
                else: tn += 1
                
        cm = np.array([[tn, fp], [fn, tp]])
        print(f"Confusion Matrix (Baseline Threshold={threshold}):\n{cm}")
        
        return {
            'rank1': rank1_acc,
            'avg_gap': avg_gap,
            'confusion_matrix': cm.tolist(),
            'threshold': threshold,
            'samples': results[:10] # Return direct samples for the report
        }

if __name__ == "__main__":
    SUBSET_ROOT = r"c:\Users\akhil\.gemini\antigravity\playground\retrograde-triangulum\vgg_subset"
    SUBSET_LIST = r"c:\Users\akhil\.gemini\antigravity\playground\retrograde-triangulum\subset_list.txt"
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    dataset = VGGFace2Dataset(SUBSET_ROOT, SUBSET_LIST)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0, collate_fn=collate_raw_batch)
    
    evaluator = ManagerProtocolEvaluator(device=DEVICE)
    embs, lbs = evaluator.extract_embeddings(dataloader)
    
    if len(embs) > 0:
        report = evaluator.run_manager_protocol(embs, lbs)
        
        with open('manager_protocol_report.txt', 'w') as f:
            f.write("MobileFaceNet - Manager Protocol Report\n")
            f.write("=======================================\n")
            f.write(f"Dataset: 100 Identities x 10 Images (1000 Total)\n")
            f.write(f"Protocol: Leave-One-Out (1 vs 999)\n")
            f.write(f"Rank-1 Accuracy: {report['rank1']*100:.2f}%\n")
            f.write(f"Average Top-1/Top-2 Gap: {report['avg_gap']:.4f}\n")
            f.write(f"Confusion Matrix (Thresh={report['threshold']}):\n")
            f.write(f"{np.array(report['confusion_matrix'])}\n")
            f.write(f"\n[TN FP]\n[FN TP]\n")
        print("\nReport saved to manager_protocol_report.txt")
    else:
        print("Failed to extract embeddings.")
