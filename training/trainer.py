import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models import STN_Network
from losses import RobustAlignmentLoss, compute_metrics_robust, compute_individual_iou
from data import PaddingCollater
from utils import (
    plot_training_history_with_lr,
    visualize_batch
)

def train_stn(dataset, num_epochs, train_subset, val_subset, test_subset,
                           beta, alpha, theta,gamma, delta, output_dir='outputs'):
    
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'models'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'logs'), exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = STN_Network(input_channels=2).to(device)
    criterion = RobustAlignmentLoss()

    initial_lr = 1e-4
    min_lr = 1e-6

    optimizer = torch.optim.Adam(model.parameters(), lr=initial_lr)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.8,
        patience=5,
        min_lr=min_lr,
        threshold=0.001,
        threshold_mode='rel',
        cooldown=0,
        eps=1e-8
    )

    patience_early_stop = 15
    early_stop_counter = 0
    best_iou = 0

    collate_fn = PaddingCollater()
    train_loader = DataLoader(train_subset, batch_size=8, shuffle=True,
                            collate_fn=collate_fn, num_workers=2)
    val_loader = DataLoader(val_subset, batch_size=8, shuffle=False,
                          collate_fn=collate_fn, num_workers=2)
    test_loader = DataLoader(test_subset, batch_size=8, shuffle=False,
                           collate_fn=collate_fn, num_workers=2)

    history = {
        'train_loss': [],
        'val_iou': [],
        'val_mse': [],
        'learning_rates': []
    }

    stage1_end = num_epochs
    for epoch in range(stage1_end):
        model.train()
        train_losses = []

        for batch_idx, (fixed, moving, true_theta) in enumerate(train_loader):
            fixed = fixed.to(device)
            moving = moving.to(device)
            true_theta = true_theta.to(device)
            optimizer.zero_grad()
            aligned, pred_theta = model(fixed, moving)

            if epoch % 10 == 0 and batch_idx == 0:
                print(f"Log theta:\n{pred_theta[0]}")
                viz_path = os.path.join(output_dir, 'plots', f'debug_epoch{epoch}.png')
                visualize_batch(fixed.detach(), moving.detach(), aligned.detach(), 
                              epoch, viz_path)

            loss = criterion(aligned, fixed, pred_theta, epoch, stage1_end,
                                       true_theta, beta, alpha, theta, gamma, delta, stage=1)

            if torch.isnan(loss).any():
                return model

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_ious = []
        val_mses = []
        total_samples = 0

        with torch.no_grad():
            for val_idx, (fixed, moving, _) in enumerate(val_loader):
                fixed = fixed.to(device)
                moving = moving.to(device)
                aligned, _ = model(fixed, moving)
                individual_ious = compute_individual_iou(aligned, fixed)
                
                for sample_idx_in_batch, iou in enumerate(individual_ious):
                    total_samples += 1
                    val_ious.append(iou)

                mse = torch.nn.functional.mse_loss(aligned, fixed)
                val_mses.extend([mse.item()] * fixed.shape[0])

        avg_val_iou = np.mean(val_ious)
        avg_val_mse = np.mean(val_mses)
        avg_train_loss = np.mean(train_losses)
        scheduler.step(avg_val_iou)
        current_lr_after = optimizer.param_groups[0]['lr']

        history['train_loss'].append(avg_train_loss)
        history['val_iou'].append(avg_val_iou)
        history['val_mse'].append(avg_val_mse)
        history['learning_rates'].append(current_lr_after)

        improved = False
        if avg_val_iou > best_iou:
            best_iou = avg_val_iou
            model_path = os.path.join(output_dir, 'models', 'best_model.pth')
            torch.save(model.state_dict(), model_path)
            early_stop_counter = 0
            improved = True
            print(f"Log: Nuevo mejor modelo guardado (IoU: {best_iou:.4f})")
        else:
            early_stop_counter += 1

        if early_stop_counter >= patience_early_stop:
            print(f"\nEARLY STOPPING activated in epoch {epoch+1}")
            print(f" {patience_early_stop} consecutive epoch")
            break

    print(f"\nBest IoU: {best_iou:.4f}")

    # ========== EVALUATION IN TEST SET ==========
    print("\n" + "="*60)
    
    if best_iou > 0:
        model_path = os.path.join(output_dir, 'models', 'best_model.pth')
        model.load_state_dict(torch.load(model_path))
        print("Best trained model loaded\n")

    model.eval()
    test_ious = []
    test_mses = []
    test_dices = []

    with torch.no_grad():
        for batch_idx, (fixed, moving, _) in enumerate(test_loader):
            fixed = fixed.to(device)
            moving = moving.to(device)
            aligned, _ = model(fixed, moving)
            individual_ious = compute_individual_iou(aligned, fixed)
            test_ious.extend(individual_ious)
            mse = F.mse_loss(aligned, fixed)
            test_mses.extend([mse.item()] * fixed.shape[0])
            for i in range(fixed.shape[0]):
                metrics = compute_metrics_robust(aligned[i:i+1], fixed[i:i+1])
                test_dices.append(metrics['dice'])

    avg_test_iou = np.mean(test_ious)
    std_test_iou = np.std(test_ious)
    avg_test_mse = np.mean(test_mses)
    std_test_mse = np.std(test_mses)
    avg_test_dice = np.mean(test_dices)

    history['test_iou'] = avg_test_iou
    history['test_iou_std'] = std_test_iou
    history['test_mse'] = avg_test_mse
    history['test_mse_std'] = std_test_mse
    history['test_dice'] = avg_test_dice
    history['total_epochs'] = epoch + 1
    history['early_stopped'] = (epoch + 1) < num_epochs
    history['best_val_iou'] = best_iou

    history_path = os.path.join(output_dir, 'logs', 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    plot_path = os.path.join(output_dir, 'plots', 'training_history.png')
    plot_training_history_with_lr(history, avg_test_iou, avg_test_mse, plot_path)
    print("="*60)

    return (model, train_loader, val_loader, test_loader, device,
            avg_train_loss, avg_val_mse, avg_val_iou,
            avg_test_iou, avg_test_mse, avg_test_dice)